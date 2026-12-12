"""MuSiQue corpus, selection, transfer and native collection without model/API use."""
import copy
import json
import runpy
import shutil
import sys
from types import SimpleNamespace

import pytest

from search_comp.data.collected import MUSIQUE_SOURCE, HOTPOT_SOURCE, normalize_collected, validate_training_evidence
from search_comp.experiments import musique_deepseek as mq
from search_comp.experiments import trajectory_collection as tc
from search_comp.experiments.runtime import ROOT
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.offline import musique as assets
from search_comp.offline.assets import digest, dump
from search_comp.offline.data import records
from search_comp.offline.index import build_index
from test_hotpotqa_deepseek import Tokenizer


def raw_question(qid='3hop1__a_b_c', text='Where was the founder born?', hops=3):
    paragraphs = [dict(idx=i, title=f'Page {i}', paragraph_text=f'Unique evidence number {i}.',
                       is_supporting=True) for i in range(hops)]
    paragraphs.append(dict(idx=hops, title='Distractor', paragraph_text='Unrelated information.', is_supporting=False))
    return dict(id=qid, question=text, answer='Paris', answer_aliases=['City of Paris'], answerable=True,
        paragraphs=paragraphs, question_decomposition=[dict(id=i, question=f'Part {i}?', answer='hidden',
            paragraph_support_idx=i) for i in range(hops)])


def jsonl(filename, rows):
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


@pytest.fixture
def environment(tmp_path, monkeypatch):
    root = tmp_path / 'benchmark'
    train = [raw_question(), raw_question('4hop2__d_e_f_g', 'A four hop question?', 4),
             raw_question('2hop__h_i', 'A two hop question?', 2),
             raw_question('3hop1__j_k_l', 'Held out question?')]
    dev = raw_question('3hop1__dev', 'Held out question?')
    # Official test has no answer, decomposition, answerable or support labels.
    test = dict(id='2hop__test', question='Hidden test question?',
                paragraphs=[dict(idx=0, title='Test page', paragraph_text='A test-only candidate.')])
    for split, rows in [('train', train), ('dev', [dev]), ('test', [test])]:
        jsonl(root / 'raw' / assets.FILES[split], rows)
    dump(root / 'raw/source.json', dict(repo=assets.REPO, revision='commit'))
    for role, splits in [('data', ['train']), ('corpus', ['train', 'dev', 'test'])]:
        dump(root / f'raw/{role}.manifest.json', dict(repo=assets.REPO, revision='commit', role=role,
            files={assets.FILES[s]: digest(root / 'raw' / assets.FILES[s]) for s in splits}))
    assets.prepare_environment(root)
    build_index(root, title_weight=2.)
    monkeypatch.setattr(mq, 'ROOT', tmp_path)
    monkeypatch.setattr(tc, 'ROOT', tmp_path)
    monkeypatch.setattr(mq, 'configure', lambda _: None)
    monkeypatch.setattr(tc, 'configure', lambda _: None)
    return root


def selection(root, **changes):
    options = dict(profile='train', benchmark_dir=root, hops=[3, 4], coverage_policy='complete',
                   protected_questions=[], selection='shuffle', seed=42, limit=0, environment={})
    return mq.prepare_questions(**dict(options, **changes))


def test_verify_existing_pool_does_not_rebuild(environment, tmp_path, monkeypatch):
    from search_comp.experiments import runtime
    from search_comp.data import musique_associations as associations
    root = tmp_path / 'cli/artifacts/benchmarks/musique/existing'
    shutil.copytree(environment, root)
    monkeypatch.setattr(runtime, 'ROOT', tmp_path / 'cli')
    monkeypatch.setattr(runtime, 'configure', lambda _: None)
    def forbidden(*args, **kwargs):
        pytest.fail('verify must not download or rebuild')
    for name in ('download', 'prepare_environment', 'build_index', 'download_index'):
        monkeypatch.setattr(assets, name, forbidden)
    monkeypatch.setattr(associations, 'load_exclusions', lambda *args, **kwargs: {})
    tracked = [f for f in root.rglob('*') if f.is_file()]
    before = {f: (digest(f), f.stat().st_mtime_ns) for f in tracked}
    assets.prepare_assets(version='existing', phase='verify', revision=None, title_weight=2.,
                          index_repo=None, index_revision=None, environment={})
    assert {f: (digest(f), f.stat().st_mtime_ns) for f in tracked} == before


def parameters(name):
    script = ROOT / f'scripts/data/py/{name}.py'
    schema = runpy.run_path(str(script), run_name='inspect')['SCHEMA']
    launcher = ROOT / f'scripts/data/sh/{name}.sh'
    assert b'\r' not in launcher.read_bytes()
    return {key.lower(): value for key, value in launcher_defaults(launcher, schema).items()}


def test_pool_contains_distractors_and_unlabeled_test_and_selection_excludes_heldout(environment):
    root = environment
    heldout, manifest = assets.prepared_environment(root)
    assert {r['split'] for r in heldout} == {'dev', 'test'}
    assert 'answer' not in next(r for r in heldout if r['split'] == 'test')
    corpus = list(records(root / 'prepared/corpus.jsonl'))
    assert any(d['title'] == 'Distractor' for d in corpus)
    assert any(d['title'] == 'Test page' for d in corpus)
    assert not any('is_supporting' in d or 'answer' in d for d in corpus)
    assert len({d['id'] for d in corpus}) == len(corpus)
    directory = selection(root)
    rows, selected = mq.load_questions(directory, manifest)
    assert {r['hops'] for r in rows} == {3, 4}
    assert all(r['coverage_complete'] for r in rows)
    assert selected['rejected'] == dict(hops=1, protected_question=1)
    assert selected['title_weight'] == 2.
    again = selection(root, profile='same_selection')
    assert (again / 'questions.jsonl').read_bytes() == (directory / 'questions.jsonl').read_bytes()
    with pytest.raises(FileExistsError):
        selection(root)
    (directory / 'questions.jsonl').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='identity changed'):
        mq.load_questions(directory, manifest)


def test_coverage_and_raw_tampering_fail(environment, tmp_path):
    root = environment
    # Keep a valid but incomplete index to exercise support coverage selection.
    corpus = list(records(root / 'prepared/corpus.jsonl'))
    corpus = [d for d in corpus if d['title'] != 'Page 3']
    jsonl(root / 'prepared/corpus.jsonl', corpus)
    manifest = json.loads((root / 'prepared/manifest.json').read_text())
    manifest.update(documents=len(corpus), corpus_sha256=digest(root / 'prepared/corpus.jsonl'))
    dump(root / 'prepared/manifest.json', manifest)
    (root / 'index.sqlite').unlink()
    (root / 'index.manifest.json').unlink()
    build_index(root)
    directory = selection(root)
    assert len(list(records(directory / 'questions.jsonl'))) == 1
    all_dir = selection(root, profile='all', coverage_policy='all')
    assert any(not r['coverage_complete'] for r in records(all_dir / 'questions.jsonl'))
    with (root / 'raw' / assets.FILES['train']).open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='raw files changed'):
        selection(root, profile='tampered')


def test_downloads_pin_commit_and_transfer_index_checks_corpus(environment, tmp_path, monkeypatch):
    root = environment
    calls = []
    class API:
        def dataset_info(self, repo, revision):
            calls.append(('resolve', repo, revision))
            return SimpleNamespace(sha='commit')
    def fetch(repo, filename, **kwargs):
        calls.append((filename, kwargs['revision']))
        return str(root / 'raw' / filename) if filename in assets.FILES.values() else str(root / filename)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(HfApi=API, hf_hub_download=fetch))
    assets.download(root, 'data')
    assets.download(root, 'corpus')
    assert not any(c[0] == 'resolve' for c in calls)  # Existing immutable pin is reused.
    assert all(c[1] == 'commit' for c in calls)
    destination = tmp_path / 'transfer'
    shutil.copytree(root / 'prepared', destination / 'prepared')
    with pytest.raises(ValueError, match='does not match'):
        assets.download_index(destination, 'fixture/index', title_weight=99.)
    assert not (destination / 'index.sqlite').exists()
    assets.download_index(destination, 'fixture/index', 'commit')
    assert assets.verify_environment_index(destination)['count'] > 0
    with pytest.raises(FileExistsError):
        assets.download_index(destination, 'fixture/index')
    mismatch = tmp_path / 'mismatch'
    shutil.copytree(root / 'prepared', mismatch / 'prepared')
    manifest = json.loads((mismatch / 'prepared/manifest.json').read_text())
    manifest['corpus_sha256'] = 'different'
    dump(mismatch / 'prepared/manifest.json', manifest)
    with pytest.raises(ValueError, match='does not match'):
        assets.download_index(mismatch, 'fixture/index')
    assert not (mismatch / 'index.sqlite').exists()
    with pytest.raises(ValueError, match='INDEX_REPO'):
        assets.download_index(mismatch, None)


def test_native_collection_judge_sft_and_resume(environment, tmp_path, monkeypatch):
    root = environment
    directory = selection(root, selection='original', limit=1)
    from search_comp.workflows import offline_benchmark as backend
    monkeypatch.setattr(backend, 'load_snippet_tokenizer', lambda _: Tokenizer())
    target = next(records(directory / 'questions.jsonl'))
    docid = target['gold_docids'][0]
    snapshots = []
    def response(name=None, arguments=None, content=None):
        message = dict(content=content, reasoning_content='Check evidence.')
        if name:
            message['tool_calls'] = [dict(id=name, type='function', function=dict(name=name, arguments=json.dumps(arguments)))]
        return dict(choices=[dict(message=message, finish_reason='tool_calls' if name else 'stop')],
                    usage=dict(completion_tokens=10))
    replies = iter([response('search', dict(query='Unique evidence')),
                    response('get_document', dict(docid=docid)),
                    response(content=f'Explanation: Paris [{docid}].\nExact Answer: Paris\nConfidence: 99%')])
    def teacher(messages, budget):
        snapshots.append(copy.deepcopy(messages))
        return next(replies)
    teacher.options = dict(model='fixture')
    monkeypatch.setattr(tc, 'TeacherClient', lambda *a, **kw: teacher)
    options = parameters('48_collect_musique_deepseek')
    options.update(benchmark_dir=root, questions_dir=directory, profile='fixture',
                   snippet_tokenizer_path=tmp_path, target_count=1, workers=1)
    collected = mq.collect(**options)
    row = next(records(collected / 'trajectories.jsonl'))
    assert row['source'] == MUSIQUE_SOURCE and row['upstream_dataset'] == 'musique'
    assert row['hops'] == 3 and row['status'] == 'completed'
    assert 'Paris' not in json.dumps(snapshots[0])
    assert 'question_decomposition' not in json.dumps(snapshots)
    assert row['evidence_diagnostics']['read_gold_documents'] == 1
    assert mq.collect(**options) == collected and len(snapshots) == 3
    bad = dict(row, final_response='Explanation: Unknown [bad].\nExact Answer: Paris\nConfidence: 99%')
    with pytest.raises(ValueError, match='citation'):
        validate_training_evidence(bad)
    from search_comp.evaluation import judging
    def client(messages, endpoint=0):
        return 'A'
    client.urls = ['http://127.0.0.1:8010/v1']
    monkeypatch.setattr(judging, 'ChatJudge', lambda *a: client)
    monkeypatch.setattr(judging, 'calibration', lambda *a: None)
    judge_options = parameters('49_judge_musique_deepseek')
    judge_options.update(collection_dir=collected, workers=1)
    judged = tc.judge_collection(**judge_options, expected_source=MUSIQUE_SOURCE)
    verified = next(records(judged / 'verified.jsonl'))
    assert normalize_collected(verified, source=MUSIQUE_SOURCE)['hops'] == 3
    with pytest.raises(ValueError, match='source differs'):
        tc.judge_collection(**judge_options, expected_source=HOTPOT_SOURCE)
    # Exercise real SFT source checks, token measurement, grouped export and training resolution.
    from search_comp.experiments import data as jobs
    from search_comp.workflows import prepare_openseeker as prep
    def initialize(models, offline, mode='normalized', recovery_policy='exclude'):
        monkeypatch.setattr(prep, 'TOKENIZERS', {'student': Tokenizer()}, raising=False)
        monkeypatch.setattr(prep, 'SYSTEM_PROMPT_MODE', mode, raising=False)
        monkeypatch.setattr(prep, 'RECOVERY_POLICY', recovery_policy, raising=False)
    class Pool:
        def __init__(self, workers, *, initializer, initargs): initializer(*initargs)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def map(self, function, items, **kwargs): return map(function, items)
    monkeypatch.setattr(prep, 'initialize', initialize)
    monkeypatch.setattr(prep, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(jobs, 'ROOT', tmp_path)
    monkeypatch.setattr(jobs, 'configure', lambda _: None)
    jobs.prepare_dataset(dataset_name=MUSIQUE_SOURCE, source=MUSIQUE_SOURCE, snapshot_dir=None,
        inputs=[str(judged / 'verified.jsonl')], profile='fixture', models=['student'], min_length=1,
        max_length=16384, correctness='Correct', observations='any', workers=1, seed=42,
        val_fraction=0., test_fraction=0., offline=True, environment={})
    prepared = tmp_path / f'artifacts/datasets/{MUSIQUE_SOURCE}/prepared/fixture'
    assert next(records(prepared / 'train.jsonl'))['source'] == MUSIQUE_SOURCE
    from search_comp.experiments.training import resolve_training
    cfg, manifest, _ = resolve_training('plain', MUSIQUE_SOURCE, prepared, 'student', 'qwen35',
                                       dict(max_length=16384), {})
    assert cfg['train_data_path'] == str(prepared / 'train.jsonl')
    assert manifest['prompt_modes'] == {'official-read': 1}


@pytest.mark.parametrize('name', ['46_prepare_musique', '47_prepare_musique_deepseek',
    '48_collect_musique_deepseek', '49_judge_musique_deepseek', '50_prepare_musique_deepseek_sft'])
def test_launchers(name):
    assert parameters(name)


@pytest.mark.parametrize('changes', [dict(hops=[]), dict(hops=[True]), dict(limit=-1), dict(selection='invalid')])
def test_invalid_selection_fails_before_writing(environment, changes):
    with pytest.raises(ValueError):
        selection(environment, **changes)


def test_malformed_labels_rejected():
    row = raw_question()
    row['question_decomposition'][0]['paragraph_support_idx'] = 999
    with pytest.raises(ValueError, match='support mismatch'):
        assets.question(row)
