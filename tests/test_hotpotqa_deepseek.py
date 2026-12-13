"""Real local BM25, train coverage, native teacher, judging and resume isolation."""
import copy
import json
import runpy
from types import SimpleNamespace

import pytest

from search_comp.data.collected import HOTPOT_SOURCE, SOURCE, normalize_collected, validate_hotpot_evidence
from search_comp.data.openseeker import question_key
from search_comp.experiments import hotpotqa_deepseek as hp
from search_comp.experiments import trajectory_collection as tc
from search_comp.experiments.collection_store import CollectionStore
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.offline.assets import install_official
from search_comp.offline.data import prepare, records
from search_comp.offline.index import build_index


class Tokenizer:
    name_or_path = 'student'
    backend_tokenizer = SimpleNamespace(to_str=lambda: 'fixture-tokenizer')

    def __len__(self):
        return 256

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return ''.join(map(chr, tokens))


def dump(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def environment(tmp_path, monkeypatch):
    root = tmp_path / 'benchmark'
    install_official(root, 'hotpotqa')
    dev = tmp_path / 'dev.json'
    dump(dev, [dict(_id='dev', question='Held out question?', answer='No',
                    supporting_facts=[['France', 0]])])
    wiki = tmp_path / 'wiki.jsonl'
    dump(wiki, dict(id='130', title='France', text=['Paris is the capital of France.']))
    prepare('hotpotqa', root, dev, wiki)
    build_index(root, title_weight=2.)
    data = tmp_path / 'train.json'
    row = dict(_id='train', question='What is the capital of France?', answer='Paris',
               supporting_facts=[['France', 0]], context=[['France', ['Paris is the capital of France.']]])
    missing = dict(row, _id='missing', question='Another question?',
                   context=[['France', ['Evidence absent from this snapshot.']]])
    protected = dict(row, _id='dev', question='Held out question?')
    dump(data, [row, missing, protected])
    monkeypatch.setattr(hp, 'ROOT', tmp_path)
    monkeypatch.setattr(tc, 'ROOT', tmp_path)
    monkeypatch.setattr(hp, 'configure', lambda _: None)
    monkeypatch.setattr(tc, 'configure', lambda _: None)
    questions = hp.prepare_questions(phase='prepare', profile='train', benchmark_dir=root,
        data=data, revision=None, coverage_policy='complete', protected_questions=[], environment={})
    return root, questions


def test_preparation_reuses_corpus_audits_coverage_and_excludes_dev(environment):
    root, directory = environment
    manifest = json.loads((directory / 'manifest.json').read_text())
    assert manifest['split'] == 'train'
    assert manifest['title_weight'] == 2.
    assert manifest['coverage'] == dict(complete=1, unconfirmed=1, selected=1)
    assert manifest['rejected'] == dict(protected_question=1)
    rows, _ = hp.load_questions(directory, json.loads((root / 'prepared/manifest.json').read_text()))
    assert rows[0]['gold_docids'] == ['130']
    assert not (directory / 'corpus.jsonl').exists()
    (directory / 'questions.jsonl').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='identity changed'):
        hp.load_questions(directory, manifest)


def parameters(name):
    # Use the repository path even when artifact ownership is patched in tests.
    from search_comp.experiments.runtime import ROOT
    script = ROOT / 'scripts/data/py' / (name + '.py')
    schema = runpy.run_path(str(script), run_name='inspect')['SCHEMA']
    launcher = script.parent.parent / 'sh' / (name + '.sh')
    assert b'\r' not in launcher.read_bytes()
    return {key.lower(): value for key, value in launcher_defaults(launcher, schema).items()}


@pytest.mark.parametrize('allow_visit', [False, True])
def test_native_collection_judging_and_resume_keep_hotpot_identity(environment, tmp_path, monkeypatch, allow_visit):
    root, questions = environment
    from search_comp.workflows import offline_benchmark as backend
    monkeypatch.setattr(backend, 'load_snippet_tokenizer', lambda _: Tokenizer())
    snapshots = []

    def response(name=None, arguments=None, content=None):
        message = dict(content=content, reasoning_content='Verify with evidence.')
        if name:
            message['tool_calls'] = [dict(id=name, type='function',
                function=dict(name=name, arguments=json.dumps(arguments)))]
        return dict(choices=[dict(message=message, finish_reason='tool_calls' if name else 'stop')],
                    usage=dict(completion_tokens=10))

    steps = [response('search', dict(query='France capital'))]
    if allow_visit:
        steps.append(response('get_document', dict(docid='130')))
    steps.append(response(content='Explanation: It is Paris [130].\nExact Answer: Paris\nConfidence: 99%'))
    responses = iter(steps)

    def teacher(messages, budget):
        snapshots.append(copy.deepcopy(messages))
        return next(responses)
    teacher.options = dict(model='fixture')
    monkeypatch.setattr(tc, 'TeacherClient', lambda *args, **kwargs: teacher)
    options = parameters('43_collect_hotpotqa_deepseek')
    options.update(allow_visit=allow_visit, benchmark_dir=str(root), questions_dir=str(questions), profile='fixture',
                   snippet_tokenizer_path=str(tmp_path), target_count=1, workers=1)
    directory = hp.collect(**options)
    row = next(records(directory / 'trajectories.jsonl'))
    assert row['source'] == HOTPOT_SOURCE
    assert row['upstream_split'] == 'train'
    mode = 'official-read' if allow_visit else 'official'
    assert directory.parent.name == row['system_prompt_mode'] == mode
    assert row['tool_call_counts'] == (dict(search=1, get_document=1) if allow_visit else dict(search=1))
    if allow_visit:
        with pytest.raises(ValueError, match='document_read'):
            validate_hotpot_evidence(dict(row, system_prompt_mode='official'))
    assert 'Paris' not in json.dumps(snapshots[0])
    assert 'supporting_facts' not in json.dumps(snapshots)
    assert row['evidence_diagnostics']['read_gold_documents'] == int(allow_visit)
    assert hp.collect(**options) == directory
    assert len(snapshots) == len(steps)  # Completed questions do not call the teacher again.

    from search_comp.evaluation import judging
    def client(messages, endpoint=0):
        return 'A'
    client.urls = ['http://127.0.0.1:8010/v1']
    monkeypatch.setattr(judging, 'ChatJudge', lambda *args: client)
    monkeypatch.setattr(judging, 'calibration', lambda *args: None)
    output = tc.judge_collection(collection_dir=str(directory), run_name='fixture', urls=client.urls[0],
        model='fixture', workers=1, attempts=1, max_tokens=32, timeout=1,
        enable_thinking=False, environment={})
    judged = next(records(output / 'verified.jsonl'))
    assert normalize_collected(judged, source=HOTPOT_SOURCE)['source'] == HOTPOT_SOURCE
    from search_comp.workflows import prepare_openseeker as preparation
    monkeypatch.setattr(preparation, 'TOKENIZERS', {'student': Tokenizer()}, raising=False)
    measured, facts, error = preparation.measure((HOTPOT_SOURCE, 0, judged))
    assert error is None, error
    assert measured['lengths']['student']['assistant'] > 0
    assert facts['calls'] == len(steps) - 1
    from search_comp.experiments.training import TRAINING_SOURCES
    assert TRAINING_SOURCES[HOTPOT_SOURCE] == {HOTPOT_SOURCE}
    # Exercise the actual source checks, grouped SFT export and training config;
    # execute tokenizer tasks inline so this CPU fixture needs no model download.
    from search_comp.experiments import data as dataset_jobs
    def initialize(models, offline, mode='normalized', recovery_policy='exclude'):
        monkeypatch.setattr(preparation, 'TOKENIZERS', {'student': Tokenizer()}, raising=False)
        monkeypatch.setattr(preparation, 'SYSTEM_PROMPT_MODE', mode, raising=False)
        monkeypatch.setattr(preparation, 'RECOVERY_POLICY', recovery_policy, raising=False)
    class Pool:
        def __init__(self, workers, *, initializer, initargs):
            initializer(*initargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def map(self, function, items, **kwargs):
            return map(function, items)
    monkeypatch.setattr(preparation, 'initialize', initialize)
    monkeypatch.setattr(preparation, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(dataset_jobs, 'configure', lambda _: None)
    monkeypatch.setattr(dataset_jobs, 'ROOT', tmp_path)
    dataset_jobs.prepare_dataset(dataset_name=HOTPOT_SOURCE, source=HOTPOT_SOURCE, snapshot_dir=None,
        inputs=[str(output / 'verified.jsonl')], profile='fixture', models=['student'], max_length=16384,
        min_length=1, correctness='Correct', observations='any', workers=1, seed=42,
        val_fraction=0., test_fraction=0., offline=True, environment={})
    prepared = tmp_path / 'artifacts/datasets' / HOTPOT_SOURCE / 'prepared/fixture'
    assert next(records(prepared / 'train.jsonl'))['source'] == HOTPOT_SOURCE
    from search_comp.experiments.training import resolve_training
    cfg, manifest, _ = resolve_training('plain', HOTPOT_SOURCE, prepared, 'student', 'qwen35',
                                       dict(max_length=16384), {})
    assert cfg['train_data_path'] == str(prepared / 'train.jsonl')
    assert manifest['prompt_modes'] == {mode: 1}
    identity = json.loads((directory / 'collection.json').read_text())
    with pytest.raises(ValueError, match='source'):
        CollectionStore(directory / 'state.sqlite', dict(identity, source=SOURCE))
    store = CollectionStore(directory / 'state.sqlite', identity)
    try:
        store.sync_judgments(directory)
        assert store.judgment_counts()['correct'] == 1
    finally:
        store.close()
    bad = copy.deepcopy(judged)
    bad['final_response'] = bad['final_response'].replace('[130]', '[999]')
    with pytest.raises(ValueError, match='citation'):
        validate_hotpot_evidence(bad)


@pytest.mark.parametrize('name', ['42_prepare_hotpotqa_deepseek', '43_collect_hotpotqa_deepseek',
                                '44_judge_hotpotqa_deepseek', '45_prepare_hotpotqa_deepseek_sft'])
def test_independent_launcher_parameters(name):
    assert parameters(name)
