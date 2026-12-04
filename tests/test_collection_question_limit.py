"""A question pool cap is independent of completion targets and retry attempts."""
import json
import os
from pathlib import Path
import shutil
import shlex
import sqlite3
import subprocess
import sys
from collections import Counter
from unittest.mock import Mock

import pytest

from search_comp.experiments import trajectory_collection as tc
from search_comp.experiments.collection_store import CollectionStore
from search_comp.data.openseeker import question_key
from search_comp.experiments.runtime import ROOT
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.experiments.trajectory_entry import OFFICIAL_COLLECT_SCHEMA


def questions(count):
    return [dict(id=str(i), query=f'Question {i}?', answer='answer') for i in range(count)]


def test_selects_first_200_unique_questions_from_830_without_mutation():
    rows = questions(830)
    rows.insert(1, dict(id='duplicate', query=' QUESTION  0? ', answer='answer'))
    selected, available, selection = tc.select_questions(rows, 200)
    assert available == 830
    assert [row['id'] for row in selected] == [str(i) for i in range(200)]
    assert len(selection['question_keys']) == 200
    assert len(rows) == 831
    assert tc.select_questions(rows, 0)[0] == questions(830)
    assert len(tc.select_questions(rows, 1000)[0]) == 830


@pytest.mark.parametrize('value', [-1, True, 1.5, '200', None])
def test_invalid_caps_are_rejected(value):
    with pytest.raises(ValueError, match='MAX_QUESTIONS'):
        tc.select_questions([], value)


@pytest.fixture
def collection(tmp_path, monkeypatch):
    from search_comp.workflows import offline_benchmark as backend

    values = launcher_defaults(ROOT / 'scripts/data/sh/37_collect_browsecomp_plus_official_read.sh',
                               OFFICIAL_COLLECT_SCHEMA)
    options = {key.lower(): value for key, value in values.items()}
    options.update(mode='official-read', profile='limited', benchmark_dir=str(tmp_path),
                   tokenizer_path=str(tmp_path), snippet_tokenizer_path=str(tmp_path),
                   target_count=2, max_questions=3, workers=2, question_retries=1)
    monkeypatch.setattr(tc, 'ROOT', tmp_path)
    monkeypatch.setattr(tc, 'configure', lambda environment: None)
    monkeypatch.setattr(backend, 'prepared_questions', lambda *a: (questions(830), {}))
    monkeypatch.setattr(backend, 'agent_prompt', lambda args: ('system', 'test'))
    monkeypatch.setattr(backend, 'verify_index', lambda *a: {})
    monkeypatch.setattr(backend, 'load_snippet_tokenizer', lambda *a: None)
    monkeypatch.setattr(backend, 'open_documents', lambda *a, **k: None)
    monkeypatch.setattr(backend, 'open_retrieval', lambda *a, **k: None)
    monkeypatch.setattr(backend, 'make_local_tools', lambda *a, **k: None)
    teacher = Mock(options={})
    factory = Mock(return_value=teacher)
    monkeypatch.setattr(tc, 'TeacherClient', factory)
    attempted = []

    def fail(row, *args, **kwargs):
        attempted.append(row['id'])
        return dict(id=row['id'], status='failed', error='test_failure')

    monkeypatch.setattr(tc, 'collect_one', fail)
    directory = tmp_path / 'artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/official-read/limited'
    return options, attempted, factory, directory


def test_failures_retries_and_resume_never_expand_the_question_pool(collection):
    options, attempted, _, directory = collection
    with pytest.raises(ValueError, match='target not reached'):
        tc.collect(**options)
    assert Counter(attempted) == {'0': 2, '1': 2, '2': 2}
    with sqlite3.connect(directory / 'state.sqlite') as db:
        assert db.execute('SELECT count(*) FROM questions').fetchone()[0] == 3
    summary = json.loads((directory / 'summary.json').read_text())
    assert summary['available_questions'] == 830
    assert summary['selected_question_count'] == 3
    assert summary['max_questions'] == 3
    assert summary['attempts_this_run'] == 6
    with pytest.raises(ValueError, match='target not reached'):
        tc.collect(**dict(options, retry_failed=False))
    assert len(attempted) == 6
    with pytest.raises(ValueError, match='target not reached'):
        tc.collect(**dict(options, max_questions=4, retry_failed=False))
    assert attempted[6:] == ['3']


@pytest.mark.parametrize('retries', [1, 2])
def test_failed_questions_rotate_to_the_back_of_the_queue(collection, retries):
    options, attempted, _, _ = collection
    with pytest.raises(ValueError, match='target not reached'):
        tc.collect(**dict(options, workers=1, question_retries=retries))
    assert attempted == ['0', '1', '2'] * (1 + retries)


def test_rotation_skips_successful_questions_on_later_attempts(collection, monkeypatch):
    options, attempted, _, directory = collection
    attempts = Counter()

    def complete_after_retry(row, *args, **kwargs):
        key = row['id']
        attempted.append(key)
        attempts[key] += 1
        status = 'failed' if key == '0' and attempts[key] == 1 else 'completed'
        return dict(id=key, status=status)

    monkeypatch.setattr(tc, 'collect_one', complete_after_retry)
    tc.collect(**dict(options, workers=1, target_count=3, question_retries=2))
    assert attempted == ['0', '1', '2', '0']
    summary = json.loads((directory / 'summary.json').read_text())
    assert summary['completed'] == 3
    assert summary['retries_this_run'] == 1


def test_target_must_fit_the_pool_before_teacher_creation(collection):
    options, attempted, factory, _ = collection
    with pytest.raises(ValueError, match='TARGET_COUNT exceeds'):
        tc.collect(**dict(options, target_count=4))
    factory.assert_not_called()
    assert attempted == []


def test_legacy_unlimited_store_can_become_limited_without_losing_questions(tmp_path):
    filename = tmp_path / 'state.sqlite'
    identity = dict(mode='official-read', system='same')
    CollectionStore(filename, identity).close()
    CollectionStore(filename, dict(identity, question_selection=None)).close()
    _, _, selection = tc.select_questions(questions(830), 200)
    store = CollectionStore(filename, identity)
    store.add(questions(830))
    store.close()
    store = CollectionStore(filename, dict(identity, question_selection=selection))
    try:
        assert len(store.candidates(False)) == 200
        assert store.db.execute('SELECT count(*) FROM questions').fetchone()[0] == 830
        assert 'question_selection' in store.changed_fields
        assert len(store.history()) == 3
    finally:
        store.close()


@pytest.mark.parametrize('retries', [0, 1])
def test_100_distinct_questions_is_a_hard_cap_even_if_every_attempt_fails(collection, retries):
    options, attempted, _, directory = collection
    with pytest.raises(ValueError, match='target not reached'):
        tc.collect(**dict(options, max_questions=100, target_count=100, workers=8, question_retries=retries))
    assert set(attempted) == {str(i) for i in range(100)}
    assert len(attempted) == 100 * (1 + retries)
    summary = json.loads((directory / 'summary.json').read_text())
    assert summary['unique_questions_this_run'] == 100
    assert summary['selected_question_count'] == 100
    progress = json.loads((directory / 'progress.json').read_text())
    assert progress['unique_questions_this_run'] == 100
    with sqlite3.connect(directory / 'state.sqlite') as db:
        assert db.execute('SELECT count(*) FROM questions').fetchone()[0] == 100


def test_surplus_database_questions_are_retained_but_cannot_be_claimed(tmp_path):
    _, _, selection = tc.select_questions(questions(830), 100)
    identity = dict(mode='official-read', system='same', question_selection=selection)
    filename = tmp_path / 'state.sqlite'
    store = CollectionStore(filename, identity)
    store.add(questions(101))
    store.close()
    store = CollectionStore(filename, identity)
    try:
        assert len(store.candidates(True)) == 100
        assert not store.claim(question_key('Question 100?'))
        assert store.db.execute('SELECT count(*) FROM questions').fetchone()[0] == 101
    finally:
        store.close()


@pytest.mark.parametrize('initial_limit', [0, 4])
def test_scope_changes_preserve_completed_results_attempts_and_history(tmp_path, initial_limit):
    filename = tmp_path / 'state.sqlite'
    _, _, selection = tc.select_questions(questions(5), initial_limit)
    identity = dict(mode='official-read', system='same', question_selection=selection)
    store = CollectionStore(filename, identity)
    store.add(questions(5))
    # Correct and unjudged rows are reusable; rejected rows remain retryable.
    for i in (0, 2, 3):
        key = question_key(f'Question {i}?')
        assert store.claim(key)
        store.finish(key, dict(id=str(i), status='completed'))
    store.db.execute('UPDATE questions SET verdict=1 WHERE key=?', (question_key('Question 0?'),))
    store.db.execute('UPDATE questions SET verdict=0 WHERE key=?', (question_key('Question 2?'),))
    store.db.commit()
    original = store.db.execute('SELECT * FROM questions ORDER BY rowid').fetchall()
    attempts = store.db.execute('SELECT * FROM question_attempts ORDER BY key,attempt').fetchall()
    store.close()

    for limit, count, all_count, candidates, retry_candidates in [
        (2, 1, 2, ['1'], ['1']),
        (4, 2, 2, ['1'], ['1', '2']),
        (0, 2, 2, ['1', '4'], ['1', '4', '2']),
    ]:
        _, _, selection = tc.select_questions(questions(5), limit)
        store = CollectionStore(filename, dict(identity, question_selection=selection))
        try:
            store.add(questions(5))  # INSERT OR IGNORE must not reset old results.
            assert store.count() == count
            assert store.count(all_questions=True) == all_count
            assert [json.loads(raw)['id'] for _, raw in store.candidates(False)] == candidates
            assert [json.loads(raw)['id'] for _, raw in store.candidates(True)] == retry_candidates
            assert store.judgment_counts() == dict(correct=1, incorrect=int(limit != 2), unjudged=int(limit != 2))
            assert not store.claim(question_key('Question 0?'))
            assert not store.claim(question_key('Question 3?'))
            assert store.db.execute('SELECT * FROM questions ORDER BY rowid').fetchall() == original
            assert store.db.execute('SELECT * FROM question_attempts ORDER BY key,attempt').fetchall() == attempts
            store.export(tmp_path)
            assert [json.loads(line)['id'] for line in (tmp_path / 'trajectories.jsonl').read_text().splitlines()] == ['0', '2', '3']
        finally:
            store.close()


def test_collector_expands_and_shrinks_without_recollecting_completed_questions(collection, monkeypatch):
    options, attempted, _, directory = collection

    def complete(row, *args, **kwargs):
        attempted.append(row['id'])
        return dict(id=row['id'], status='completed')

    monkeypatch.setattr(tc, 'collect_one', complete)
    options.update(workers=1, max_questions=2, target_count=2)
    tc.collect(**options)
    assert attempted == ['0', '1']
    tc.collect(**dict(options, max_questions=4, target_count=4))
    assert attempted == ['0', '1', '2', '3']
    tc.collect(**options)  # Range shrinks to two, retaining four archived rows.
    assert attempted == ['0', '1', '2', '3']
    summary = json.loads((directory / 'summary.json').read_text())
    assert summary['completed'] == 2
    assert summary['completed_total'] == 4
    assert summary['attempts_this_run'] == 0
    assert len((directory / 'trajectories.jsonl').read_text().splitlines()) == 4
    tc.collect(**dict(options, max_questions=0, target_count=5))
    assert attempted == ['0', '1', '2', '3', '4']
    with sqlite3.connect(directory / 'state.sqlite') as db:
        assert db.execute('SELECT attempts FROM questions ORDER BY rowid LIMIT 5').fetchall() == [(1,)] * 5
        assert db.execute('SELECT count(*) FROM identity_history').fetchone()[0] == 3


def test_outside_completions_do_not_satisfy_a_smaller_pool_target(collection, monkeypatch):
    options, attempted, _, directory = collection

    def complete(row, *args, **kwargs):
        attempted.append(row['id'])
        return dict(id=row['id'], status='completed')

    def fail_inside(row, *args, **kwargs):
        if int(row['id']) < 2:
            attempted.append(row['id'])
            return dict(id=row['id'], status='failed', error='test_failure')
        return complete(row)

    # First collect only outside the next run's range, after two failures.
    monkeypatch.setattr(tc, 'collect_one', fail_inside)
    tc.collect(**dict(options, max_questions=0, target_count=2, workers=1, question_retries=0))
    assert attempted == ['0', '1', '2', '3']
    monkeypatch.setattr(tc, 'collect_one', complete)
    tc.collect(**dict(options, max_questions=2, target_count=2, workers=1))
    assert attempted == ['0', '1', '2', '3', '0', '1']
    summary = json.loads((directory / 'summary.json').read_text())
    assert summary['completed'] == 2
    assert summary['completed_total'] == 4
    assert summary['attempts_this_run'] == 2
    assert len((directory / 'trajectories.jsonl').read_text().splitlines()) == 4


def test_resume_prioritizes_new_questions_before_old_failures_and_reuses_completed(collection, monkeypatch):
    options, attempted, _, directory = collection

    def rollout(row, *args, **kwargs):
        attempted.append(row['id'])
        return dict(id=row['id'], status='failed' if row['id'] == '0' else 'completed')

    monkeypatch.setattr(tc, 'collect_one', rollout)
    options.update(workers=1, max_questions=3, target_count=1, question_retries=0)
    tc.collect(**options)
    assert attempted == ['0', '1']
    tc.collect(**dict(options, target_count=2))
    assert attempted == ['0', '1', '2']
    latest = sorted((directory / 'jobs').iterdir())[-1]
    candidates = [json.loads(line) for line in (latest / 'candidates.jsonl').read_text().splitlines()]
    assert [(row['id'], row['failure_count']) for row in candidates] == [('2', 0), ('0', 1)]
    summary = json.loads((directory / 'summary.json').read_text())
    assert summary['completed'] == 2
    assert summary['failure_history']['collection_fail_count'] == 1


@pytest.mark.parametrize('name', ['34_collect_browsecomp_plus_original',
                                 '35_collect_browsecomp_plus_original_read',
                                 '36_collect_browsecomp_plus_official',
                                 '37_collect_browsecomp_plus_official_read',
                                 '38_collect_browsecomp_plus_openseeker',
                                 '41_collect_browsecomp_plus_browser'])
@pytest.mark.parametrize('limit,expected', [(None, 0), ('100', 100)])
def test_bash_export_reaches_python_settings_without_overwriting_the_limit(name, limit, expected):
    git = shutil.which('git')
    bash = str(Path(git).parent.parent / 'bin/bash.exe') if os.name == 'nt' and git else shutil.which('bash')
    if not bash or not Path(bash).is_file():
        pytest.skip('Bash is required to verify environment forwarding')
    launcher = ROOT / 'scripts/data/sh' / (name + '.sh')
    export = next(line for line in launcher.read_text(encoding='utf-8').splitlines()
                  if line.startswith('export SA_MAX_QUESTIONS='))
    environment = {key: os.environ[key] for key in ('PATH', 'SystemRoot', 'WINDIR', 'TEMP', 'TMP')
                   if key in os.environ}
    environment.update(SA_ENTRY='data/' + name, MSYS_NO_PATHCONV='1')
    if limit is not None:
        environment['SA_MAX_QUESTIONS'] = limit
    code = ('import sys; from search_comp.experiments.shell_config import load_settings; '
            'print(load_settings(sys.argv[1], {"MAX_QUESTIONS": '
            '{"env": "SA_MAX_QUESTIONS", "type": "int"}})["MAX_QUESTIONS"])')
    command = export + '\nexec ' + shlex.join([Path(sys.executable).as_posix(), '-c', code,
                                              str(ROOT / 'scripts/data/py' / (name + '.py'))])
    result = subprocess.run([bash, '-c', command],
                            env=environment, cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) == expected
