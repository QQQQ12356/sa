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


def test_surplus_database_questions_cannot_bypass_the_declared_selection(tmp_path):
    _, _, selection = tc.select_questions(questions(830), 100)
    identity = dict(mode='official-read', system='same', question_selection=selection)
    filename = tmp_path / 'state.sqlite'
    store = CollectionStore(filename, identity)
    store.add(questions(101))
    store.close()
    with pytest.raises(ValueError, match='outside MAX_QUESTIONS'):
        CollectionStore(filename, identity)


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
