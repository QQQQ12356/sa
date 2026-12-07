"""Failure-aware scheduling and offline previews of an existing collection."""
from collections import Counter
from contextlib import closing
import heapq
from itertools import count
import json
import sqlite3

from search_comp.data.collected import SOURCES
from .collection_store import CollectionStore, collection_lock
from .runtime import job, path, read_json, stamp, write_json


class CandidateQueue:
    """Same priority across restarts and retries; FIFO within each failure count."""

    def __init__(self, store, retry_failed, candidate_order):
        self.store = store
        self.order = candidate_order
        self.sequence = count()
        self.heap = []
        for key, raw in store.candidates(retry_failed, candidate_order):
            self.push(key, raw)

    def __bool__(self):
        return bool(self.heap)

    def push(self, key, raw):
        priority = self.store.failure_history.counts(key)['failure_count'] if self.order == 'failure-count' else 0
        heapq.heappush(self.heap, (priority, next(self.sequence), key, raw))

    def pop(self):
        _, _, key, raw = heapq.heappop(self.heap)
        return key, raw


def _snapshot(rows):
    states = Counter()
    reusable = reusable_total = selected_total = 0
    for status, verdict, selected in rows:
        name = ('correct' if verdict == 1 else 'incorrect' if verdict == 0 else 'unjudged') if status == 'completed' else status
        states[name] += 1
        selected_total += bool(selected)
        if status == 'completed' and verdict != 0:
            reusable_total += 1
            reusable += bool(selected)
    return dict(total=sum(states.values()), selected=selected_total, states=dict(states),
                reusable=reusable, reusable_total=reusable_total)


def collection_snapshot(store):
    return _snapshot(store.db.execute('SELECT status,verdict,'
                     f'CASE WHEN {store.selection_condition} THEN 1 ELSE 0 END FROM questions'))


def write_queue_report(store, output, *, retry_failed, candidate_order, target_count=None, before=None):
    """Write all candidate ranks and all archived questions, without scheduling."""
    output.mkdir(parents=True, exist_ok=True)
    candidates = store.candidate_details(retry_failed, candidate_order)
    ranks = {row['key']: rank for rank, row in enumerate(candidates, 1)}
    histogram = Counter(row['failure_count'] for row in candidates)
    with (output / 'candidates.jsonl').open('w', encoding='utf-8') as stream:
        for row in candidates:
            question = json.loads(row['raw'])
            item = {key: value for key, value in row.items() if key != 'raw'}
            item.update(rank=ranks[row['key']], id=question.get('id'), question=question['query'])
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')
    with (output / 'questions.jsonl').open('w', encoding='utf-8') as stream:
        for key, raw, status, verdict, attempts, selected in store.db.execute(
                'SELECT key,question,status,verdict,attempts,'
                f'CASE WHEN {store.selection_condition} THEN 1 ELSE 0 END FROM questions ORDER BY rowid'):
            question = json.loads(raw)
            reason = ('candidate' if key in ranks else 'outside_selection' if not selected else
                      'correct' if status == 'completed' and verdict == 1 else
                      'unjudged' if status == 'completed' and verdict is None else 'retry_disabled')
            item = dict(key=key, id=question.get('id'), question=question['query'], status=status,
                        verdict=verdict, attempts=attempts, selected=bool(selected), rank=ranks.get(key),
                        reason=reason, **store.failure_history.counts(key))
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')
    snapshot = collection_snapshot(store)
    report = dict(candidate_order=candidate_order, retry_failed=retry_failed,
                  target_count=target_count, target_reached=target_count is not None and store.count() >= target_count,
                  remaining_to_target=max(0, target_count - store.count()) if target_count is not None else None,
                  candidate_count=len(candidates), failure_count_histogram=dict(sorted(histogram.items())),
                  before=before, after=snapshot, history=store.failure_history.summary(), backup=store.backup_path,
                  candidate_file='candidates.jsonl', question_file='questions.jsonl')
    write_json(output / 'queue_summary.json', report)
    return report


def preview_collection(*, collection_dir, candidate_order='failure-count', retry_failed=True,
                       apply_migration=False, target_count=0):
    """Default: migrate a memory copy. Apply: back up and migrate the source DB.

    Neither path loads a model, tokenizer or index, exports trajectories, nor
    calls a teacher/judge. Selection is the last archived collection selection.
    """
    if candidate_order not in {'original', 'failure-count'}:
        raise ValueError('CANDIDATE_ORDER must be original or failure-count')
    if type(target_count) is not int or target_count < 0:
        raise ValueError('TARGET_COUNT must be nonnegative; 0 uses the archived target')
    directory = path(collection_dir)
    filename = directory / 'state.sqlite'
    if not filename.is_file():
        raise FileNotFoundError(filename)
    output = directory / 'reports' / stamp('queue')
    settings = dict(collection_dir=str(directory), candidate_order=candidate_order, retry_failed=retry_failed,
                    apply_migration=apply_migration, target_count=target_count)
    with job(output, 'preview_collection_queue', settings), collection_lock(directory):
        memory = sqlite3.connect(':memory:')
        try:
            with closing(sqlite3.connect(filename.as_uri() + '?mode=ro', uri=True)) as source:
                source.backup(memory)
            identity = json.loads(memory.execute('SELECT value FROM identity').fetchone()[0])
            if identity.get('source') not in SOURCES:
                raise ValueError('not a collected trajectory dataset')
            if not target_count and (directory / 'summary.json').is_file():
                target_count = read_json(directory / 'summary.json').get('target', 0)
            # Audit before migration/synchronization, including legacy schemas.
            columns = {row[1] for row in memory.execute('PRAGMA table_info(questions)')}
            verdict = 'verdict' if 'verdict' in columns else 'NULL'
            selection = identity.get('question_selection')
            selected = set(selection['question_keys']) if selection is not None else None
            before = _snapshot((status, label, selected is None or key in selected) for key, status, label
                               in memory.execute(f'SELECT key,status,{verdict} FROM questions'))
            store = CollectionStore(filename, identity) if apply_migration else CollectionStore(
                ':memory:', identity, connection=memory)
            try:
                invalidated = store.invalidate_browser_rows()
                synced = store.sync_judgments(directory)
                report = write_queue_report(store, output, retry_failed=retry_failed, candidate_order=candidate_order,
                                            target_count=target_count or None, before=before)
                report.update(applied=apply_migration, invalidated_native=invalidated, synced_judgments=synced)
                write_json(output / 'queue_summary.json', report)
            finally:
                store.close()
            print(f'[collection queue] applied={apply_migration} candidates={report["candidate_count"]} '
                  f'reusable={report["after"]["reusable"]} report={output}', flush=True)
        finally:
            memory.close()
    return output
