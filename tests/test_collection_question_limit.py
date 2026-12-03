"""A question pool cap is independent of completion targets and retry attempts."""
import json
import sqlite3
from collections import Counter
from unittest.mock import Mock

import pytest

from search_comp.experiments import trajectory_collection as tc
from search_comp.experiments.collection_store import CollectionStore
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
    with pytest.raises(ValueError, match='question_selection'):
        tc.collect(**dict(options, max_questions=4))
    assert len(attempted) == 6


def test_target_must_fit_the_pool_before_teacher_creation(collection):
    options, attempted, factory, _ = collection
    with pytest.raises(ValueError, match='TARGET_COUNT exceeds'):
        tc.collect(**dict(options, target_count=4))
    factory.assert_not_called()
    assert attempted == []


def test_legacy_unlimited_store_can_resume_but_cannot_silently_become_limited(tmp_path):
    filename = tmp_path / 'state.sqlite'
    identity = dict(mode='official-read', system='same')
    CollectionStore(filename, identity).close()
    CollectionStore(filename, dict(identity, question_selection=None)).close()
    _, _, selection = tc.select_questions(questions(830), 200)
    with pytest.raises(ValueError, match='question_selection'):
        CollectionStore(filename, dict(identity, question_selection=selection))
