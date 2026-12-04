"""Persistent failure priorities, conservative migration and offline previews."""
import json
from pathlib import Path
import sqlite3

import pytest

from search_comp.data.collected import SOURCE
from search_comp.data.openseeker import question_key
from search_comp.experiments.collection_queue import CandidateQueue, preview_collection
from search_comp.experiments.collection_store import CollectionStore
from search_comp.experiments.runtime import digest, write_json
from search_comp.experiments.shell_config import launcher_defaults


IDENTITY = dict(source=SOURCE, mode='official', system='fixed')


def question(index):
    return dict(id=str(index), query=f'Question {index}?', answer='Paris')


def complete(index, prediction='Paris'):
    return dict(source=SOURCE, status='completed', question=question(index)['query'], answer='Paris',
                prediction=prediction, messages=[dict(role='assistant', content=prediction)])


def attempt(store, index, status='completed', prediction='Paris'):
    key = question_key(question(index)['query'])
    assert store.claim(key)
    store.finish(key, complete(index, prediction) if status == 'completed' else dict(status=status))
    return json.loads(store.db.execute('SELECT result FROM questions WHERE key=?', (key,)).fetchone()[0])


def grade(directory, name, rows, labels):
    folder = directory / 'judgments' / name
    folder.mkdir(parents=True)
    filename = folder / 'scored.jsonl'
    filename.write_text(''.join(json.dumps(dict(row, judge_score=label,
                        correctness='Correct' if label == 1 else 'Incorrect' if label == 0 else None)) + '\n'
                        for row, label in zip(rows, labels)), encoding='utf-8')
    write_json(folder / 'manifest.json', dict(source=SOURCE, collection_identity=IDENTITY,
                                             scored_sha256=digest(filename)))


def ids(candidates):
    return [json.loads(raw)['id'] for _, raw in candidates]


def test_new_identical_rollouts_count_separately_but_regrading_and_restarts_do_not(tmp_path):
    filename = tmp_path / 'state.sqlite'
    store = CollectionStore(filename, IDENTITY)
    store.add([question(0), question(1)])
    first = attempt(store, 0)
    grade(tmp_path, 'first', [first], [0])
    assert store.sync_judgments(tmp_path) == 1
    grade(tmp_path, 'duplicate', [first], [0])
    assert store.sync_judgments(tmp_path) == 0
    key = question_key(question(0)['query'])
    assert store.failure_history.counts(key)['incorrect_count'] == 1
    second = attempt(store, 0)  # Identical text, a different collection_attempt.
    assert first['collection_attempt'] != second['collection_attempt']
    assert store.sync_judgments(tmp_path) == 0
    assert store.count() == 1  # New rollout remains unjudged and reusable.
    grade(tmp_path, 'second', [second], [0])
    store.sync_judgments(tmp_path)
    assert store.failure_history.counts(key)['incorrect_count'] == 2
    assert ids(store.candidates(True)) == ['1', '0']
    store.close()
    store = CollectionStore(filename, IDENTITY)
    try:
        store.sync_judgments(tmp_path)
        assert store.failure_history.counts(key)['incorrect_count'] == 2
    finally:
        store.close()


def test_positive_grade_wins_and_unknown_grade_does_not_count(tmp_path):
    store = CollectionStore(tmp_path / 'state.sqlite', IDENTITY)
    try:
        store.add([question(0), question(1)])
        rows = [attempt(store, i) for i in range(2)]
        grade(tmp_path, 'a_wrong', rows, [0, None])
        store.sync_judgments(tmp_path)
        grade(tmp_path, 'b_correct', [rows[0]], [1])
        grade(tmp_path, 'c_wrong_again', [rows[0]], [0])
        store.sync_judgments(tmp_path)
        assert store.count() == 2
        assert store.failure_history.summary()['failure_count'] == 0
        assert not store.candidates(True)
    finally:
        store.close()


@pytest.mark.parametrize('order,expected', [('failure-count', ['1', '0', '2']), ('original', ['0', '1', '2'])])
def test_retries_reenter_using_updated_priority_and_fifo_ties(tmp_path, order, expected):
    store = CollectionStore(tmp_path / 'state.sqlite', IDENTITY)
    try:
        store.add([question(i) for i in range(3)])
        for _ in range(3):
            attempt(store, 2, 'failed')
        queue = CandidateQueue(store, True, order)
        key, raw = queue.pop()
        assert json.loads(raw)['id'] == '0'
        attempt(store, 0, 'failed')
        queue.push(key, raw)
        actual = []
        while queue:
            actual.append(json.loads(queue.pop()[1])['id'])
        assert actual == (expected if order == 'failure-count' else ['1', '2', '0'])
        assert ids(store.candidates(True, order)) == expected
        assert ids(store.candidates(False, order)) == ['1']
    finally:
        store.close()


def legacy_database(directory, count=2):
    filename = directory / 'state.sqlite'
    with sqlite3.connect(filename) as db:
        db.execute('CREATE TABLE identity(value TEXT NOT NULL)')
        db.execute('INSERT INTO identity VALUES (?)', (json.dumps(IDENTITY),))
        db.execute('''CREATE TABLE questions(key TEXT PRIMARY KEY, question TEXT NOT NULL,
            status TEXT NOT NULL, result TEXT, attempts INTEGER NOT NULL, verdict INTEGER)''')
        db.execute('''CREATE TABLE question_attempts(key TEXT, attempt INTEGER, result TEXT,
            PRIMARY KEY(key,attempt))''')
        for i in range(count):
            row = dict(complete(i), judge_score=1, correctness='Correct')
            db.execute('INSERT INTO questions VALUES (?,?,?,?,?,?)',
                       (question_key(question(i)['query']), json.dumps(question(i)), 'completed', json.dumps(row), 1, 1))
    return filename


def test_legacy_judgments_recover_old_attempts_and_deduplicate_identical_archives(tmp_path):
    filename = legacy_database(tmp_path)
    key = question_key(question(0)['query'])
    old = complete(0, 'Wrong old answer')
    latest = complete(0, 'Wrong new answer')
    with sqlite3.connect(filename) as db:
        db.execute('UPDATE questions SET result=?,verdict=0,attempts=4 WHERE key=?',
                   (json.dumps(dict(latest, judge_score=0, correctness='Incorrect')), key))
        for number, row in [(1, old), (2, old), (3, dict(status='failed')), (4, latest)]:
            db.execute('INSERT INTO question_attempts VALUES (?,?,?)', (key, number, json.dumps(row)))
    grade(tmp_path, 'old', [old, latest], [0, 0])
    grade(tmp_path, 'same_old_again', [old], [0])
    store = CollectionStore(filename, IDENTITY)
    try:
        store.sync_judgments(tmp_path)
        assert store.failure_history.counts(key) == dict(incorrect_count=2, collection_fail_count=1, failure_count=3)
        assert store.failure_history.summary()['legacy_counts_are_lower_bounds']
        assert Path(store.backup_path).is_file()
        store.sync_judgments(tmp_path)
        assert store.failure_history.counts(key)['failure_count'] == 3
        replacement = attempt(store, 0, prediction='Wrong old answer')
        assert store.sync_judgments(tmp_path) == 0  # Old identical text cannot grade this new attempt.
        grade(tmp_path, 'replacement', [replacement], [0])
        store.sync_judgments(tmp_path)
        assert store.failure_history.counts(key)['failure_count'] == 4
    finally:
        store.close()


def test_preview_preserves_496_completed_rows_and_apply_backs_up_old_database(tmp_path):
    filename = legacy_database(tmp_path, count=496)
    original = digest(filename)
    trajectories = tmp_path / 'trajectories.jsonl'
    trajectories.write_text('preserve original bytes\n', encoding='utf-8')
    report_dir = preview_collection(collection_dir=tmp_path, target_count=500)
    assert digest(filename) == original
    report = json.loads((report_dir / 'queue_summary.json').read_text())
    assert not report['applied']
    assert report['after']['reusable'] == 496
    assert report['remaining_to_target'] == 4
    assert report['candidate_count'] == 0
    assert report['history']['failure_count'] == 0
    assert len((report_dir / 'questions.jsonl').read_text().splitlines()) == 496
    with sqlite3.connect(filename) as db:
        before = db.execute('SELECT * FROM questions ORDER BY rowid').fetchall()
    applied_dir = preview_collection(collection_dir=tmp_path, apply_migration=True)
    applied = json.loads((applied_dir / 'queue_summary.json').read_text())
    assert applied['applied']
    with sqlite3.connect(applied['backup']) as backup:
        assert backup.execute('SELECT * FROM questions ORDER BY rowid').fetchall() == before
        assert not backup.execute("SELECT 1 FROM sqlite_master WHERE name='collection_outcomes'").fetchone()
    with sqlite3.connect(filename) as db:
        assert db.execute('SELECT * FROM questions ORDER BY rowid').fetchall() == before
    assert trajectories.read_text() == 'preserve original bytes\n'


def test_interruption_and_archive_invalidation_are_not_rollout_failures(tmp_path):
    filename = tmp_path / 'state.sqlite'
    store = CollectionStore(filename, IDENTITY)
    store.add([question(0), question(1)])
    attempt(store, 0, 'failed')
    key = question_key(question(0)['query'])
    assert store.claim(key)  # Interrupted claim still contains the previous result.
    store.finish(question_key(question(1)['query']), dict(status='failed', error='native_archive_requires_recollection'))
    store.close()
    store = CollectionStore(filename, IDENTITY)
    try:
        assert store.failure_history.summary()['failure_count'] == 1
        assert store.failure_history.summary()['claims_without_archived_result'] == 1
        assert store.db.execute('SELECT count(*) FROM question_attempts WHERE key=?', (key,)).fetchone()[0] == 1
    finally:
        store.close()


def test_preview_honors_selection_and_retry_filter_and_validates_checksums(tmp_path):
    selection = dict(question_keys=[question_key(question(0)['query'])])
    store = CollectionStore(tmp_path / 'state.sqlite', dict(IDENTITY, question_selection=selection))
    store.add([question(0), question(1)])
    row = attempt(store, 0)
    store.close()
    grade(tmp_path, 'rejected', [row], [0])
    output = preview_collection(collection_dir=tmp_path)
    report = json.loads((output / 'queue_summary.json').read_text())
    assert report['candidate_count'] == 1
    candidate = json.loads((output / 'candidates.jsonl').read_text())
    assert candidate['incorrect_count'] == 1 and candidate['id'] == '0'
    output = preview_collection(collection_dir=tmp_path, retry_failed=False)
    assert not (output / 'candidates.jsonl').read_text()
    with (tmp_path / 'judgments/rejected/scored.jsonl').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='judgment file changed'):
        preview_collection(collection_dir=tmp_path)


def test_preview_launcher_defaults_and_invalid_policy(tmp_path):
    import runpy
    from search_comp.experiments.runtime import ROOT
    adapter = ROOT / 'scripts/tools/py/87_collection_queue.py'
    schema = runpy.run_path(str(adapter), run_name='inspect_parameters')['SCHEMA']
    defaults = launcher_defaults(ROOT / 'scripts/tools/sh/87_collection_queue.sh', schema)
    assert defaults['APPLY_MIGRATION'] is False
    assert defaults['CANDIDATE_ORDER'] == 'failure-count'
    with pytest.raises(ValueError, match='CANDIDATE_ORDER'):
        preview_collection(collection_dir=tmp_path, candidate_order='random')
