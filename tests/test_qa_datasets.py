"""QA source snapshots, split isolation, native collection and mixed training."""
import copy
import json
from pathlib import Path
import runpy
import shutil
import sys
from types import SimpleNamespace
import zipfile

import pytest

from search_comp.data.openseeker import VERSION, question_key
from search_comp.data.qa_registry import DATASETS, QA_SOURCES, REPO, REVISION, CORPUS_FILE
from search_comp.experiments import qa_trajectories as pipeline, trajectory_collection as tc
from search_comp.experiments.runtime import ROOT, read_json, write_json, digest
from search_comp.experiments.shell_config import launcher_defaults, load_settings
from search_comp.offline import qa
from search_comp.offline.data import records
from search_comp.offline.index import build_index
from test_hotpotqa_deepseek import Tokenizer


def jsonl(filename, rows):
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


@pytest.fixture(params=list(DATASETS))
def environment(request, tmp_path, monkeypatch):
    dataset = request.param
    upstream, root = tmp_path / 'upstream', tmp_path / 'benchmark'
    def raw(qid, query):
        return dict(id=qid, question=query, golden_answers=['Paris', 'City of Paris'],
                    metadata=dict(answer_leak='Never send metadata to the teacher.'))
    for split in DATASETS[dataset]:
        values = [raw('0', 'Where is the capital?' if split == 'train' else f'{split} heldout?')]
        if split == 'train':
            values.extend([raw('duplicate', 'Where is the capital?'), raw('overlap', 'dev heldout?')])
        jsonl(upstream / dataset / f'{split}.jsonl', values)
    archive = upstream / CORPUS_FILE
    archive.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive, 'w') as target:
        target.writestr('wiki18_100w.jsonl', json.dumps(dict(id='1', contents='France\nParis is the capital of France.')) + '\n')
    calls = []
    class API:
        def dataset_info(self, repo, revision):
            calls.append((repo, revision))
            return SimpleNamespace(sha=REVISION)
    def fetch(repo, filename, **options):
        from search_comp.data import musique_associations as associations
        if repo == associations.REPO:
            assert options['revision'] == associations.REVISION
        else:
            assert options['revision'] == REVISION
        return str(upstream / filename)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(HfApi=API, hf_hub_download=fetch))
    qa.download(root, dataset, 'data')
    qa.download(root, dataset, 'corpus', corpus_source='wiki18_100w')
    assert all(repo == REPO and revision == REVISION for repo, revision in calls)
    if dataset == 'nq':
        from search_comp.data import musique_associations as associations
        seed_file = upstream / associations.FILENAME
        seed_file.parent.mkdir(parents=True, exist_ok=True)
        write_json(seed_file, dict(natural_questions=[dict(id=12345, question='Reserved seed query?')]))
        monkeypatch.setattr(associations, 'SHA256', digest(seed_file))
        associations.download_exclusions(root)
    qa.prepare_environment(root, dataset)
    if dataset == 'nq':
        train_file = root / 'prepared/train.jsonl'
        train = list(records(train_file))
        train[0]['original_nq_ids'] = ['67890']
        jsonl(train_file, train)
        manifest = read_json(root / 'prepared/manifest.json')
        manifest['train_sha256'] = digest(train_file)
        write_json(root / 'prepared/manifest.json', manifest)
    build_index(root)
    for module in (pipeline, tc):
        monkeypatch.setattr(module, 'ROOT', tmp_path)
        monkeypatch.setattr(module, 'configure', lambda _: None)
    return dataset, root


def selected(dataset, root, **changes):
    settings = dict(dataset=dataset, profile='train', benchmark_dir=root,
                    protected_questions=[], selection='shuffle', seed=42, limit=0, environment={})
    settings.update(changes)
    return pipeline.prepare_questions(**settings)


def settings(group, dataset, stem):
    filename = ROOT / 'scripts' / group / dataset / 'py' / f'{stem}.py'
    schema = runpy.run_path(str(filename), run_name='inspect')['SCHEMA']
    return {k.lower(): v for k, v in launcher_defaults(filename.parent.parent / 'sh' / f'{stem}.sh', schema).items()}


def test_pinned_assets_selection_and_tamper_checks(environment, tmp_path):
    dataset, root = environment
    rows, manifest = qa.prepared_environment(root, dataset)
    assert manifest['split'] == ('test' if 'test' in DATASETS[dataset] else 'dev')
    assert manifest['train_questions'] == 1 and manifest['excluded_train'] == 2
    assert all(r['split'] != 'train' for r in rows)
    assert qa.verify_environment_index(root, dataset)['count'] == 1
    directory = selected(dataset, root)
    selected_rows, _ = pipeline.load_questions(directory, manifest)
    assert len(selected_rows) == 1 and selected_rows[0]['split'] == 'train'
    blocked = tmp_path / 'other-test.jsonl'
    jsonl(blocked, [dict(question=selected_rows[0]['query'])])
    with pytest.raises(ValueError, match='no eligible'):
        selected(dataset, root, profile='blocked', protected_questions=[blocked])
    with (root / 'prepared/protected.jsonl').open('a') as target:
        target.write('\n')
    with pytest.raises(ValueError, match='checksum'):
        pipeline.load_questions(directory, manifest)


def test_extensionless_hub_blob_prepares_and_indexes(environment, tmp_path):
    dataset, root = environment
    destination = tmp_path / 'blob-environment'
    shutil.copytree(root / 'raw', destination / 'raw')
    manifest = read_json(destination / 'raw/corpus.manifest.json')
    item = manifest['files'][CORPUS_FILE]
    blob = tmp_path / 'hub/blobs' / item['sha256']
    blob.parent.mkdir(parents=True)
    shutil.copyfile(item['path'], blob)
    item['path'] = str(blob.resolve())
    write_json(destination / 'raw/corpus.manifest.json', manifest)
    assert not blob.suffix and zipfile.is_zipfile(blob)
    prepared = qa.prepare_environment(destination, dataset, require_associations=True)
    assert prepared['documents'] == 1
    assert next(records(destination / 'prepared/corpus.jsonl'))['text'] == 'Paris is the capital of France.'
    build_index(destination)
    assert qa.verify_environment_index(destination, dataset)['count'] == 1


def test_verify_reuses_existing_assets_without_download_or_rebuild(environment, tmp_path, monkeypatch):
    from search_comp.experiments import runtime
    dataset, root = environment
    destination = tmp_path / 'cli/artifacts/benchmarks' / dataset / 'existing'
    shutil.copytree(root, destination)
    monkeypatch.setattr(runtime, 'ROOT', tmp_path / 'cli')
    monkeypatch.setattr(runtime, 'configure', lambda _: None)
    def forbidden(*args, **kwargs):
        pytest.fail('verify must not download, prepare or rebuild existing assets')
    for name in ('download', 'prepare_environment', 'build_index', 'download_index'):
        monkeypatch.setattr(qa, name, forbidden)
    tracked = [f for f in destination.rglob('*') if f.is_file()]
    before = {f: (digest(f), f.stat().st_mtime_ns) for f in tracked}
    options = dict(dataset=dataset, version='existing', phase='verify', revision=None,
        title_weight=1., index_repo=None, index_revision=None, environment={}, corpus_source='wiki18_100w')
    assert qa.prepare_assets(**options) == destination
    assert {f: (digest(f), f.stat().st_mtime_ns) for f in tracked} == before
    with pytest.raises(ValueError, match='CORPUS_SOURCE differs'):
        qa.prepare_assets(**dict(options, corpus_source='official'))
    with pytest.raises(ValueError, match='index/corpus/settings mismatch'):
        qa.prepare_assets(**dict(options, title_weight=2.))
    if dataset == 'nq':
        # Old wiki manifests omitted corpus_source and still use the same corpus/index.
        manifest_file = destination / 'prepared/manifest.json'
        manifest = read_json(manifest_file)
        manifest.pop('corpus_source')
        write_json(manifest_file, manifest)
        assert qa.prepare_assets(**options) == destination
        (destination / 'raw/musique_associations.manifest.json').unlink()
        with pytest.raises(ValueError, match='download-associations'):
            qa.prepare_assets(**options)
    with (destination / 'prepared/corpus.jsonl').open('a') as target:
        target.write('\n')
    with pytest.raises(ValueError, match='corpus checksum changed'):
        qa.verify_environment_index(destination, dataset)


@pytest.mark.parametrize('name,body,message', [
    ('hash-without-suffix', b'PK\x03\x04truncated', 'invalid or incomplete corpus ZIP'),
    ('corpus.zip', b'not a ZIP', 'invalid or incomplete corpus ZIP'),
    ('binary-blob', b'\xff\xfe\x00\x00', 'neither a valid ZIP nor UTF-8 text'),
])
def test_invalid_binary_corpus_has_actionable_error(tmp_path, name, body, message):
    filename = tmp_path / name
    filename.write_bytes(body)
    with pytest.raises(ValueError, match=message):
        list(qa.corpus_records(filename))


def test_compatible_index_transfer_requires_matching_settings(environment, tmp_path, monkeypatch):
    dataset, root = environment
    destination = tmp_path / 'transfer'
    shutil.copytree(root / 'prepared', destination / 'prepared')
    def fetch(repo, filename, **options):
        return str(root / filename)
    monkeypatch.setattr(sys.modules['huggingface_hub'], 'hf_hub_download', fetch)
    with pytest.raises(ValueError, match='does not match'):
        qa.download_index(destination, dataset, 'fixture/index', title_weight=99.)
    assert not (destination / 'index.sqlite').exists()
    qa.download_index(destination, dataset, 'fixture/index', title_weight=1.)
    assert qa.verify_environment_index(destination, dataset)['count'] == 1
    with pytest.raises(FileExistsError):
        qa.download_index(destination, dataset, 'fixture/index')


def test_actual_offline_scoring_routes_to_answer_metrics(environment, tmp_path):
    dataset, root = environment
    from search_comp.experiments.benchmarks import offline_options
    from search_comp.workflows.offline_benchmark import run
    questions, _ = qa.prepared_environment(root, dataset)
    predictions = tmp_path / 'predictions.jsonl'
    jsonl(predictions, [dict(id=r['id'], query=r['query'], status='completed',
        final_response='Explanation: Paris [1].\nExact Answer: City of Paris\nConfidence: 99%') for r in questions])
    output = tmp_path / 'scored'
    run(offline_options(dataset, root, action='score', predictions=predictions, output_dir=output,
                        prompt_profile='official', snippet_tokenizer_path=tmp_path))
    summary = read_json(output / 'summary.metrics.json')
    assert summary['em'] == summary['f1'] == 1. and summary['complete']
    assert 'answer-only' in summary['metric']


@pytest.mark.parametrize('allow_visit', [False, True])
def test_public_generation_archive_and_separate_score(environment, tmp_path, monkeypatch, allow_visit):
    dataset, root = environment
    from search_comp.experiments import benchmarks
    from search_comp.workflows import offline_benchmark as backend
    monkeypatch.setattr(benchmarks, 'ROOT', tmp_path)
    monkeypatch.setattr(benchmarks, 'configure', lambda _: None)
    model = tmp_path / 'model'
    model.mkdir()
    write_json(model / 'config.json', dict(model_type='qwen3_5'))
    def generate(args, output, rows, manifest, metadata, *unused):
        predictions = output / 'predictions.jsonl'
        jsonl(predictions, [dict(id=r['id'], query=r['query'], status='completed',
            final_response='Exact Answer: Paris\nConfidence: 99%') for r in rows])
        return predictions
    monkeypatch.setattr(backend, 'run_phase', generate)
    generation = settings('baseline', dataset, '01_evaluate')['generation']
    generation.update(allow_visit=allow_visit, vllm_urls=None, snippet_tokenizer_path=tmp_path)
    evaluation = benchmarks.evaluate(method='baseline', benchmark=dataset, benchmark_dir=root,
        training_run=None, model_path=model, prompt_data=None, run_name='public',
        generation=generation, environment={})
    assert read_json(evaluation / 'evaluation.json')['generation']['allow_visit'] is allow_visit
    scored = benchmarks.score(method='baseline', benchmark=dataset, evaluation_dir=evaluation,
        run_name='score', judge=dict(llm_judge=False, judge_model=None), environment={})
    summary = read_json(scored / 'results/summary.metrics.json')
    assert summary['em'] == 1. and summary['benchmark'] == dataset
    if dataset in {'nq', 'triviaqa'}:
        assert 'llm_judge_accuracy' not in summary
        options = settings('baseline', dataset, '01_evaluate')
        options['evaluation_dir'] = evaluation
        options['judge'].update(llm_judge=True, judge_model=str(model))
        labels = iter(['A', 'B'])

        def judge(prompt):
            return next(labels, 'A')

        monkeypatch.setattr(backend, 'LocalJudge', lambda *args: judge)
        if allow_visit:
            options['judge'].update(judge_backend='openai', judge_model='fixture')
            monkeypatch.setenv('OPENAI_API_KEY', 'fixture')
            monkeypatch.setattr('search_comp.evaluation.judging.ChatJudge', lambda *a, **kw: judge)
        rescored = benchmarks.run_offline_benchmark(method='baseline', benchmark=dataset, **options)
        result = read_json(rescored / 'results/summary.metrics.json')
        assert result['em'] == result['f1'] == result['llm_judge_accuracy'] == 1.
        assert result['offline'] is not allow_visit


def test_official_qa_evaluation_rejects_training_overlap(environment, tmp_path, monkeypatch):
    dataset, root = environment
    from search_comp.experiments import benchmarks
    source = QA_SOURCES[dataset]
    training_run = tmp_path / 'trained'
    training_run.mkdir()
    jsonl(training_run / 'train.jsonl', [dict(question=f'{qa.evaluation_split(dataset)} heldout?')])
    write_json(training_run / 'job.json', dict(operation='train', status='complete'))
    write_json(training_run / 'experiment.json', dict(method='plain', dataset_name=source,
        training_config=dict(train_data_path=str(training_run / 'train.jsonl')),
        data_fingerprints=dict(train_data_path=digest(training_run / 'train.jsonl'))))
    monkeypatch.setattr(benchmarks, 'configure', lambda _: None)
    with pytest.raises(ValueError, match='overlaps training'):
        benchmarks.evaluate(method='plain', benchmark=dataset, benchmark_dir=root,
            training_run=training_run, model_path=None, prompt_data=None, run_name='blocked',
            generation=dict(prompt_profile='official', allow_visit=True), environment={})
    jsonl(training_run / 'train.jsonl', [dict(question='A changed training file')])
    with pytest.raises(ValueError, match='unchanged training data fingerprint'):
        benchmarks.evaluate(method='plain', benchmark=dataset, benchmark_dir=root,
            training_run=training_run, model_path=None, prompt_data=None, run_name='tampered',
            generation=dict(prompt_profile='official', allow_visit=True), environment={})


def test_native_collection_judge_prepare_and_train(environment, tmp_path, monkeypatch):
    dataset, root = environment
    directory = selected(dataset, root)
    from search_comp.workflows import offline_benchmark as backend
    monkeypatch.setattr(backend, 'load_snippet_tokenizer', lambda _: Tokenizer())
    histories = []
    def response(name=None, arguments=None, content=None):
        message = dict(content=content, reasoning_content='Verify evidence.')
        if name:
            message['tool_calls'] = [dict(id=name, type='function', function=dict(name=name, arguments=json.dumps(arguments)))]
        return dict(choices=[dict(message=message, finish_reason='tool_calls' if name else 'stop')],
                    usage=dict(completion_tokens=10))
    replies = iter([response('search', dict(query='France capital')),
                    response('get_document', dict(docid='1')),
                    response(content='Explanation: The capital is Paris [1].\nExact Answer: Paris\nConfidence: 99%')])
    def teacher(messages, budget):
        histories.append(copy.deepcopy(messages))
        return next(replies)
    teacher.options = dict(model='fixture')
    monkeypatch.setattr(tc, 'TeacherClient', lambda *a, **kw: teacher)
    options = settings('data', dataset, '02_collect')
    options.update(benchmark_dir=root, questions_dir=directory, profile='fixture',
                   snippet_tokenizer_path=tmp_path, target_count=1, workers=1)
    collected = pipeline.collect(dataset=dataset, **options)
    row = next(records(collected / 'trajectories.jsonl'))
    assert row['source'] == QA_SOURCES[dataset] and row['upstream_split'] == 'train'
    assert row['status'] == 'completed' and row['answer_aliases'] == ['City of Paris']
    if dataset == 'nq':
        assert row['original_nq_ids'] == ['67890']
        assert '67890' not in json.dumps(histories)
    assert 'Paris' not in json.dumps(histories[0]) and 'answer_leak' not in json.dumps(histories)
    from search_comp.data.official_native import TEACHER_SYSTEM
    assert histories[0][0]['content'] == TEACHER_SYSTEM
    assert pipeline.collect(dataset=dataset, **options) == collected and len(histories) == 3
    from search_comp.evaluation import judging
    def judge(messages, endpoint=0): return 'A'
    judge.urls = ['http://127.0.0.1:8010/v1']
    monkeypatch.setattr(judging, 'ChatJudge', lambda *a: judge)
    monkeypatch.setattr(judging, 'calibration', lambda *a: None)
    judged = tc.judge_collection(collection_dir=collected, run_name='fixture', urls=judge.urls[0],
        model='fixture', workers=1, attempts=1, max_tokens=128, timeout=1,
        enable_thinking=False, environment={}, expected_source=QA_SOURCES[dataset])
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
    source = QA_SOURCES[dataset]
    config = dict(mode='filter', max_search_calls=20) if dataset in {'nq', 'triviaqa'} else None
    jobs.prepare_dataset(dataset_name=source, source=source, snapshot_dir=None, trajectory_quality_filter=config,
        inputs=[str(judged / 'verified.jsonl')], profile='fixture', models=['student'], min_length=1,
        max_length=16384, correctness='Correct', observations='any', workers=1, seed=42,
        val_fraction=0., test_fraction=0., offline=True, environment={})
    prepared = tmp_path / f'artifacts/datasets/{source}/prepared/fixture'
    from search_comp.experiments.training import resolve_training
    _, manifest, _ = resolve_training('plain', source, prepared, 'student', 'qwen35', dict(max_length=16384), {})
    assert len(manifest['isolation']['protected_question_keys']) == len(DATASETS[dataset]) - 1 + int(dataset == 'nq')
    if config:
        report = json.loads((prepared / 'trajectory_quality.json').read_text(encoding='utf-8'))
        assert report == manifest['trajectory_quality_filter']
        assert report['counts']['measured'] == 1 and report['counts']['rejected'] == 0
        assert next(records(prepared / 'measurements.jsonl'))['trajectory_quality']['in_scope']
    if dataset == 'nq':
        assert next(records(prepared / 'train.jsonl'))['original_nq_ids'] == ['67890']
        assert manifest['isolation']['association_guard']['source_ids']['nq'] == ['12345']
    # A modified train export cannot bypass protection just by retaining its manifest.
    jsonl(prepared / 'train.jsonl', [dict(question='dev heldout?')])
    with pytest.raises(ValueError, match='overlaps protected'):
        resolve_training('plain', source, prepared, 'student', 'qwen35', dict(max_length=16384), {})


def test_zero_weight_dataset_still_reserves_external_benchmark(tmp_path, monkeypatch):
    from search_comp.experiments import mixed_data
    from test_mixed_data import parent, sample, read_rows
    first = parent(tmp_path, QA_SOURCES['nq'], train=[sample('keep'), sample('reserved')])
    second = parent(tmp_path, QA_SOURCES['triviaqa'], train=[sample('unused')])
    manifest = read_json(second / 'manifest.json')
    manifest['isolation'] = dict(protected_question_keys=[question_key('reserved')], snapshots=[])
    write_json(second / 'manifest.json', manifest)
    monkeypatch.setattr(mixed_data, 'ROOT', tmp_path)
    mixed_data.mix_datasets(datasets={QA_SOURCES['nq']: first, QA_SOURCES['triviaqa']: second},
        profile='mix', tokenizer='mock', max_length=100, ratio='1:0', seed=42)
    output = tmp_path / 'artifacts/datasets/mixed/prepared/mix'
    assert [r['question'] for r in read_rows(output, 'train')] == ['keep']
    assert read_json(output / 'manifest.json')['excluded']['protected_benchmark'] == 1


def test_zero_weight_train_duplicates_do_not_consume_active_source(tmp_path, monkeypatch):
    from search_comp.experiments import mixed_data
    from test_mixed_data import parent, sample, read_rows
    first = parent(tmp_path, QA_SOURCES['nq'], train=[sample('same')])
    second = parent(tmp_path, QA_SOURCES['triviaqa'], train=[sample('same')])
    monkeypatch.setattr(mixed_data, 'ROOT', tmp_path)
    mixed_data.mix_datasets(datasets={QA_SOURCES['nq']: first, QA_SOURCES['triviaqa']: second},
        profile='zero-first', tokenizer='mock', max_length=100, ratio='0:1', seed=42)
    output = tmp_path / 'artifacts/datasets/mixed/prepared/zero-first'
    assert [r['question'] for r in read_rows(output, 'train')] == ['same']


def test_answer_aliases_and_missing_predictions_stay_in_denominator(tmp_path):
    questions = [dict(id='a', answer='Paris', answer_aliases=['City of Paris']), dict(id='b', answer='yes')]
    summary = pipeline.score_answers(questions,
        {'a': dict(status='completed', final_response='Exact Answer: City of Paris\nConfidence: 99%')}, tmp_path)
    assert summary['em'] == summary['f1'] == .5 and summary['count'] == 2


def test_all_dataset_launchers_parse_and_have_nested_identity(monkeypatch):
    for group in ('data', 'baseline', 'plain', 'beacon'):
        for filename in (ROOT / 'scripts' / group).glob('*/py/*.py'):
            schema = runpy.run_path(str(filename), run_name='inspect')['SCHEMA']
            values = launcher_defaults(filename.parent.parent / 'sh' / f'{filename.stem}.sh', schema)
            identity = filename.relative_to(ROOT / 'scripts').with_suffix('').as_posix().replace('/py/', '/')
            monkeypatch.setenv('SA_ENTRY', identity)
            assert load_settings(filename, {}) == {} and values


def test_nq_triviaqa_alignment():
    from search_comp.data.qa_prompt import teacher_task_prompt, validate_teacher_prompt

    def pair(group, stem):
        return [settings(group, ds, stem) for ds in ('nq', 'triviaqa')]

    nq, trivia = pair('data', '02_collect')
    assert nq['teacher_task_prompt'] == 'nq-efficient-v2'
    assert trivia['teacher_task_prompt'] == 'qa-efficient-v2'
    assert nq['benchmark_dir'] != trivia['benchmark_dir']
    for key in ('retriever', 'teacher_model', 'max_turns', 'tool_count', 'max_total_tokens', 'allow_visit'):
        assert nq[key] == trivia[key]
    for version in ('v2', 'v3'):
        profile = f'qa-efficient-{version}'
        validate_teacher_prompt('triviaqa', profile, 'bm25')
        assert teacher_task_prompt('Q', True, profile, 'bm25') == teacher_task_prompt(
            'Q', True, f'nq-efficient-{version}', 'bm25')
        with pytest.raises(ValueError):
            validate_teacher_prompt('triviaqa', profile, 'dpr-nq')
    prepared = pair('data', '04_prepare_sft')
    assert prepared[0]['trajectory_quality_filter'] == prepared[1]['trajectory_quality_filter']
    for method in ('baseline', 'plain', 'beacon'):
        a, b = pair(method, '01_evaluate')
        assert a['judge'] == b['judge'] and not b['judge']['llm_judge']
        assert a['generation'] == b['generation']
        if method != 'baseline':
            runs = pair(method, '00_train')
            assert runs[0]['training'] == runs[1]['training']
            for run, data in zip(runs, prepared):
                assert Path(run['dataset_dir']).name == data['profile']
