"""Idempotent accounting of rollout failures and judgments across restarts."""
import hashlib
import json


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def fingerprint(value):
    return hashlib.sha256(encoded(value).encode('utf-8')).hexdigest()


def trajectory_fingerprint(row):
    from search_comp.data.official_native import API_HISTORY_VERSION
    native = row.get('call_protocol') == 'qwen-native' or row.get('api_history_version') == API_HISTORY_VERSION
    fields = ('question', 'answer', 'api_messages', 'prediction') if native and row.get('api_messages') else (
        'question', 'answer', 'messages', 'prediction')
    return fingerprint({key: row.get(key) for key in fields})


def judgment(row):
    label = row.get('judge_score')
    if (type(label) is int and label in (0, 1)
            and row.get('correctness') == ('Correct' if label else 'Incorrect')):
        return label
    return None


def attempt_number(row):
    value = row.get('collection_attempt')
    return value if type(value) is int and value > 0 else None


class FailureHistory:
    """One outcome per attempt; legacy identical trajectories count only once.

    Old archives lack attempt IDs in judge exports. Their trajectory hash is a
    conservative identity: repeated grading never looks like another rollout.
    New exports carry collection_attempt, distinguishing even identical answers.
    """

    def __init__(self, db):
        self.db = db
        db.execute('''CREATE TABLE IF NOT EXISTS collection_outcomes
            (key TEXT NOT NULL, token TEXT NOT NULL, trajectory_sha256 TEXT,
             failed INTEGER NOT NULL DEFAULT 0, verdict INTEGER, legacy INTEGER NOT NULL,
             source TEXT NOT NULL, PRIMARY KEY(key, token))''')
        db.execute('''CREATE VIEW IF NOT EXISTS collection_failure_counts AS
            SELECT key, SUM(failed) AS collection_fail_count,
                   SUM(CASE WHEN verdict=0 THEN 1 ELSE 0 END) AS incorrect_count,
                   SUM(failed + CASE WHEN verdict=0 THEN 1 ELSE 0 END) AS failure_count
            FROM collection_outcomes GROUP BY key''')

    def record(self, key, attempt, row, source):
        status = row.get('status')
        if status not in {'completed', 'failed'}:
            return
        # Revalidating an old archive is not a new failed rollout.
        if row.get('error') == 'native_archive_requires_recollection':
            return
        number = attempt_number(row)
        sha = trajectory_fingerprint(row) if status == 'completed' else None
        token = f'attempt:{number or attempt}' if number or status == 'failed' else f'legacy:{sha}'
        self._merge(key, token, sha, int(status == 'failed'), judgment(row), number is None, source)

    def _merge(self, key, token, sha, failed, verdict, legacy, source):
        self.db.execute('''INSERT INTO collection_outcomes VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(key,token) DO UPDATE SET
                failed=MAX(collection_outcomes.failed, excluded.failed),
                verdict=CASE WHEN collection_outcomes.verdict=1 OR excluded.verdict=1 THEN 1
                             ELSE COALESCE(excluded.verdict, collection_outcomes.verdict) END,
                source=CASE WHEN (collection_outcomes.verdict=0 AND excluded.verdict=1)
                    OR (collection_outcomes.verdict IS NULL AND excluded.verdict IS NOT NULL)
                    THEN excluded.source ELSE collection_outcomes.source END''',
                        (key, token, sha, failed, verdict, int(legacy), source))

    def observe_judgment(self, key, row, source):
        label = judgment(row)
        if label is None:
            return
        sha = trajectory_fingerprint(row)
        number = attempt_number(row)
        token = f'attempt:{number}' if number else f'legacy:{sha}'
        stored = self.db.execute('SELECT trajectory_sha256 FROM collection_outcomes WHERE key=? AND token=?',
                                 (key, token)).fetchone()
        if number and (stored is None or stored[0] != sha):
            return  # A tagged verdict must match the archived attempt exactly.
        if not number and stored is None and self.db.execute(
                'SELECT 1 FROM collection_outcomes WHERE key=? AND trajectory_sha256=? AND legacy=0',
                (key, sha)).fetchone():
            return  # An untagged old verdict cannot label a new, identical rollout.
        self._merge(key, token, sha, 0, label, number is None, source)

    def backfill(self):
        for key, attempt, raw in self.db.execute('SELECT key,attempt,result FROM question_attempts').fetchall():
            self.record(key, attempt, json.loads(raw), 'question_attempts')
        for key, attempt, raw, verdict in self.db.execute(
                "SELECT key,attempts,result,verdict FROM questions WHERE status IN ('completed','failed') "
                'AND result IS NOT NULL').fetchall():
            row = json.loads(raw)
            if verdict in (0, 1) and row.get('status') == 'completed':
                row = dict(row, judge_score=verdict, correctness='Correct' if verdict else 'Incorrect')
            self.record(key, attempt, row, 'questions')

    def counts(self, key):
        row = self.db.execute('SELECT incorrect_count,collection_fail_count,failure_count '
                              'FROM collection_failure_counts WHERE key=?', (key,)).fetchone()
        return dict(zip(('incorrect_count', 'collection_fail_count', 'failure_count'), row or (0, 0, 0)))

    def snapshot(self, key, attempt):
        """Freeze only outcomes preceding this attempt; incomplete legacy history is unknown."""
        outcomes = self.db.execute(
            'SELECT token,failed,verdict,legacy FROM collection_outcomes WHERE key=?', (key,)).fetchall()
        prior = []
        for token, failed, verdict, legacy in outcomes:
            if not legacy and token.startswith('attempt:') and attempt is not None:
                number = int(token.split(':')[1])
                if number < attempt:
                    prior.append(dict(attempt=number, failed=bool(failed), verdict=verdict))
        prior.sort(key=lambda row: row['attempt'])
        complete = (attempt is not None and [r['attempt'] for r in prior] == list(range(1, attempt))
                    and all(r['failed'] or r['verdict'] in (0, 1) for r in prior))
        incorrect = sum(r['verdict'] == 0 for r in prior)
        failed = sum(r['failed'] for r in prior)
        return dict(version='attempt-history-v1', before_attempt=attempt, complete=complete,
                    counts=dict(incorrect_count=incorrect, collection_fail_count=failed,
                                failure_count=incorrect + failed),
                    outcomes=prior, outcomes_sha256=fingerprint(prior))

    def summary(self):
        total, legacy = self.db.execute('SELECT count(*),COALESCE(SUM(legacy),0) FROM collection_outcomes').fetchone()
        counts = self.db.execute('''SELECT COALESCE(SUM(incorrect_count),0),
            COALESCE(SUM(collection_fail_count),0),COALESCE(SUM(failure_count),0)
            FROM collection_failure_counts''').fetchone()
        missing = self.db.execute('''SELECT COALESCE(SUM(MAX(0, q.attempts -
            (SELECT count(*) FROM question_attempts a WHERE a.key=q.key))),0) FROM questions q''').fetchone()[0]
        return dict(schema_version=1, recorded_outcomes=total, legacy_outcomes=legacy,
                    legacy_counts_are_lower_bounds=bool(legacy), claims_without_archived_result=missing,
                    **dict(zip(('incorrect_count', 'collection_fail_count', 'failure_count'), counts)))
