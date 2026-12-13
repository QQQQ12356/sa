"""Backward-compatible collection state, revision history and judged-question reuse."""
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3

from search_comp.data.collected import SOURCE
from search_comp.data.openseeker import question_key
from .runtime import digest
from .collection_history import FailureHistory, attempt_number, encoded, fingerprint, judgment, trajectory_fingerprint


def retrieval_identity(identity):
    """Infer legacy BM25 defaults and compare the actual ranker provenance."""
    index = identity.get('index', {})
    backend = identity.get('retriever', index.get('retriever', 'bm25'))
    provenance = index.get('vector_index') if backend in {'qwen3-embedding-8b', 'dpr-nq'} else index.get('ranking')
    return dict(retriever=backend, provenance=provenance)


@contextmanager
def collection_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / 'collection.lock'
    # Keep the inode stable: unlinking an advisory lock can allow two owners.
    # The OS releases the lock even after SIGKILL/TerminateProcess.
    with lock.open('a+b') as stream:
        if stream.seek(0, os.SEEK_END) == 0:
            stream.write(b'\0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            acquire = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(stream, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as error:
            raise FileExistsError(f'collection already locked: {directory}') from error
        try:
            yield
        finally:
            stream.seek(0)
            release()


class CollectionStore:
    def __init__(self, filename, identity, *, connection=None):
        self.db = connection if connection is not None else sqlite3.connect(filename)
        self.changed_fields = []
        self.mode = identity.get('mode')
        self.source = identity.get('source', SOURCE)
        self.backup_path = None
        try:
            tables = {name for name, in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if connection is None and 'questions' in tables and 'collection_outcomes' not in tables:
                backup = Path(str(filename) + '.before-failure-history-v1.bak')
                if not backup.exists():
                    temporary = Path(str(backup) + '.tmp')
                    with closing(sqlite3.connect(temporary)) as destination:
                        self.db.backup(destination)
                    temporary.replace(backup)
                self.backup_path = str(backup)
            self.db.execute('CREATE TABLE IF NOT EXISTS identity (value TEXT NOT NULL)')
            self.db.execute('''CREATE TABLE IF NOT EXISTS questions
                (key TEXT PRIMARY KEY, question TEXT NOT NULL, status TEXT NOT NULL,
                 result TEXT, attempts INTEGER NOT NULL DEFAULT 0, verdict INTEGER)''')
            previous = self.db.execute('SELECT value FROM identity').fetchone()
            if previous:
                old = json.loads(previous[0])
                required = ('source', 'mode', 'system')
                conflicts = [key for key in required if old.get(key) != identity.get(key)]
                if old.get('teacher_protocol', 'text') != identity.get('teacher_protocol', 'text'):
                    conflicts.append('teacher_protocol')
                if old.get('native_teacher') != identity.get('native_teacher'):
                    conflicts.append('native_teacher')
                if retrieval_identity(old) != retrieval_identity(identity):
                    conflicts.append('retrieval')
                for key in ('questions_sha256', 'corpus_sha256'):
                    before = old.get('benchmark_manifest', {}).get(key)
                    after = identity.get('benchmark_manifest', {}).get(key)
                    if before != after:
                        conflicts.append('benchmark_manifest.' + key)
                if conflicts:
                    raise ValueError('collection identity incompatible: ' + ', '.join(conflicts)
                                     + '; restore these settings or use a new PROFILE')
                self.changed_fields = [key for key in sorted(old.keys() | identity.keys())
                                       if old.get(key) != identity.get(key)]
            selection = identity.get('question_selection')
            # The persistent pool retains every past question and attempt. Only
            # this connection's active selection controls scheduling and targets.
            self.selection_condition = '1'
            if selection is not None:
                self.db.execute('CREATE TEMP TABLE active_questions (key TEXT PRIMARY KEY)')
                self.db.executemany('INSERT OR IGNORE INTO active_questions VALUES (?)',
                                    ((key,) for key in selection['question_keys']))
                self.selection_condition = 'key IN (SELECT key FROM active_questions)'
            # Schema migration keeps completed rows and question hashes in place.
            columns = {row[1] for row in self.db.execute('PRAGMA table_info(questions)')}
            if 'verdict' not in columns:
                self.db.execute('ALTER TABLE questions ADD COLUMN verdict INTEGER')
            self.db.execute('CREATE TABLE IF NOT EXISTS identity_history (revision TEXT PRIMARY KEY, value TEXT NOT NULL)')
            self.db.execute('''CREATE TABLE IF NOT EXISTS question_attempts
                (key TEXT NOT NULL, attempt INTEGER NOT NULL, result TEXT NOT NULL,
                 PRIMARY KEY(key, attempt))''')
            if previous:
                self.db.execute('INSERT OR IGNORE INTO identity_history VALUES (?,?)',
                                (fingerprint(old), encoded(old)))
            self.revision = fingerprint(identity)
            self.db.execute('INSERT OR IGNORE INTO identity_history VALUES (?,?)', (self.revision, encoded(identity)))
            self.db.execute('DELETE FROM identity')
            self.db.execute('INSERT INTO identity VALUES (?)', (encoded(identity),))
            self.db.execute('''INSERT OR IGNORE INTO question_attempts
                SELECT key,attempts,result FROM questions WHERE result IS NOT NULL
                AND status IN ('completed','failed')''')
            # Only reached while holding the exclusive collection lock.
            self.db.execute("UPDATE questions SET status='interrupted' WHERE status='running'")
            for key, raw in self.db.execute("SELECT key,result FROM questions WHERE status='completed' AND verdict IS NULL").fetchall():
                row = json.loads(raw)
                if row.get('correctness') in ('Correct', 'Incorrect') and type(row.get('judge_score')) is int:
                    label = row['judge_score']
                    if label in (0, 1) and row['correctness'] == ('Correct' if label else 'Incorrect'):
                        self.db.execute('UPDATE questions SET verdict=? WHERE key=?', (label, key))
            self.failure_history = FailureHistory(self.db)
            self.failure_history.backfill()
            self.db.commit()
        except BaseException:
            self.db.rollback()
            self.db.close()
            raise

    def history(self):
        return [dict(revision=revision, identity=json.loads(value)) for revision, value
                in self.db.execute('SELECT revision,value FROM identity_history ORDER BY rowid')]

    def add(self, rows):
        self.db.executemany('INSERT OR IGNORE INTO questions(key,question,status) VALUES (?,?,?)',
            ((question_key(r['query']), json.dumps(r, ensure_ascii=False), 'pending') for r in rows))
        self.db.commit()

    def count(self, *, all_questions=False):
        # An unjudged complete trajectory is reused until the local judge rejects it.
        scope = '1' if all_questions else self.selection_condition
        return self.db.execute("SELECT count(*) FROM questions WHERE status='completed' "
                               f'AND COALESCE(verdict,1)=1 AND {scope}').fetchone()[0]

    def invalidate_browser_rows(self):
        """Retain old attempts, but let invalid native archives be collected again."""
        if self.mode != 'qwen-native':
            return 0
        from search_comp.data.qwen_native import from_api
        from search_comp.data.collected import validate_browser_evidence

        changed = 0
        for key, raw in self.db.execute("SELECT key,result FROM questions WHERE status='completed'").fetchall():
            row = json.loads(raw)
            try:
                validate_browser_evidence(from_api(row))
            except (ValueError, KeyError, TypeError, AttributeError):
                failed = dict(row, status='failed', error='native_archive_requires_recollection')
                self.db.execute('UPDATE questions SET status=?,result=?,verdict=NULL WHERE key=?',
                                ('failed', json.dumps(failed, ensure_ascii=False), key))
                changed += 1
        self.db.commit()
        return changed

    def judgment_counts(self):
        counts = dict(self.db.execute("SELECT COALESCE(verdict,-1),count(*) FROM questions "
                                     f"WHERE status='completed' AND {self.selection_condition} GROUP BY verdict"))
        return dict(correct=counts.get(1, 0), incorrect=counts.get(0, 0), unjudged=counts.get(-1, 0))

    def candidates(self, retry_failed, candidate_order='failure-count'):
        return [(row['key'], row['raw']) for row in self.candidate_details(retry_failed, candidate_order)]

    def candidate_details(self, retry_failed, candidate_order='failure-count'):
        if candidate_order not in {'original', 'failure-count'}:
            raise ValueError('CANDIDATE_ORDER must be original or failure-count')
        condition = "status IN ('pending','interrupted')"
        if retry_failed:
            condition += " OR status='failed' OR (status='completed' AND verdict=0)"
        rows = []
        for key, raw, status, attempts, position in self.db.execute(
                f'SELECT key,question,status,attempts,rowid FROM questions WHERE ({condition}) '
                f'AND {self.selection_condition} ORDER BY rowid').fetchall():
            rows.append(dict(key=key, raw=raw, status=status, attempts=attempts, original_order=position,
                             **self.failure_history.counts(key)))
        if candidate_order == 'failure-count':
            rows.sort(key=lambda row: (row['failure_count'], row['original_order']))
        return rows

    def claim(self, key):
        cursor = self.db.execute(f"""UPDATE questions SET status='running', attempts=attempts+1, verdict=NULL
            WHERE key=? AND {self.selection_condition}
            AND NOT(status='completed' AND COALESCE(verdict,1)=1)""", (key,))
        self.db.commit()
        return bool(cursor.rowcount)

    def finish(self, key, result, directory=None):
        current = self.db.execute('SELECT status,verdict,attempts FROM questions WHERE key=?', (key,)).fetchone()
        if current and current[0] == 'completed' and current[1] == 1:
            return  # Never replace a confirmed-correct trajectory.
        result = dict(result, collection_revision=self.revision)
        if current and current[2] > 0:
            result['collection_attempt'] = current[2]
        result['error_history'] = self.failure_history.snapshot(key, result.get('collection_attempt'))
        raw = json.dumps(result, ensure_ascii=False)
        self.db.execute('UPDATE questions SET status=?,result=?,verdict=NULL WHERE key=?', (result['status'], raw, key))
        if current:
            self.db.execute('INSERT OR REPLACE INTO question_attempts VALUES (?,?,?)', (key, current[2], raw))
            self.failure_history.record(key, current[2], result, 'collection')
        self.db.commit()

        # Commit first so startup export can repair a missing/partial JSONL tail.
        # Only the coordinator calls finish, while holding collection_lock.
        if directory is not None:
            name = 'trajectories' if result['status'] == 'completed' else 'failures'
            with (directory / (name + '.jsonl')).open('a', encoding='utf-8') as stream:
                stream.write(self.export_record(raw, name) + '\n')
                stream.flush()
                os.fsync(stream.fileno())

    @staticmethod
    def export_record(raw, name):
        if name == 'trajectories':
            row = json.loads(raw)
            if row.get('call_protocol') == 'qwen-native':
                from search_comp.data.qwen_native import from_api
                return json.dumps(from_api(row), ensure_ascii=False)
        return raw

    def sync_judgments(self, directory):
        """Match each judgment to the actual attempt, not just a reused question ID."""
        changed = 0
        current = {key: (trajectory_fingerprint(json.loads(raw)), verdict, attempt_number(json.loads(raw)))
                   for key, raw, verdict in self.db.execute(
            "SELECT key,result,verdict FROM questions WHERE status='completed' AND result IS NOT NULL")}
        known = {key for key, in self.db.execute('SELECT key FROM questions')}
        for manifest_path in sorted((directory / 'judgments').glob('*/manifest.json')):
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if (manifest.get('source') != self.source
                    or manifest.get('collection_identity', {}).get('mode') != self.mode):
                continue
            folder = manifest_path.parent
            filename = folder / 'scored.jsonl'
            checksum = manifest.get('scored_sha256')
            if not filename.is_file():
                filename = folder / 'verified.jsonl'
                checksum = manifest.get('verified_sha256')
            if not filename.is_file():
                continue
            if checksum and digest(filename) != checksum:
                raise ValueError(f'judgment file changed: {filename}')
            with filename.open(encoding='utf-8') as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    label = judgment(row)
                    if (row.get('source') != self.source or row.get('status') != 'completed'
                            or label is None):
                        continue
                    key = question_key(row['question'])
                    if key not in known:
                        continue
                    self.failure_history.observe_judgment(key, row, str(filename.relative_to(directory)))
                    item = current.get(key)
                    if (item is None or item[1] == 1
                            or item[0] != trajectory_fingerprint(row)
                            or item[2] != attempt_number(row)):
                        continue
                    if item[1] != label:
                        self.db.execute('UPDATE questions SET verdict=?,result=? WHERE key=?',
                                        (label, json.dumps(row, ensure_ascii=False), key))
                        current[key] = (item[0], label, item[2])
                        changed += 1
        self.db.commit()
        return changed

    def export(self, directory):
        for name, condition in (('trajectories', "status='completed'"), ('failures', "status='failed'")):
            temporary = directory / (name + '.jsonl.tmp')
            with temporary.open('w', encoding='utf-8') as stream:
                for (result,) in self.db.execute(f'SELECT result FROM questions WHERE {condition} ORDER BY rowid'):
                    stream.write(self.export_record(result, name) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(directory / (name + '.jsonl'))

    def close(self):
        self.db.close()
