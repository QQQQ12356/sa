"""Quality recipes and fit evaluation remain deterministic, traceable and CPU-only."""
import copy
import json
import runpy
import sqlite3
from types import SimpleNamespace

import pytest

from search_comp.data.collected import SOURCE, normalize_collected
from search_comp.data.openseeker import OpenSeekerDataset, encode, question_key
from search_comp.data.trajectory_quality import ErrorSampling, SUPERVISION_VERSION, error_counts
from search_comp.evaluation.group_metrics import training_groups
from search_comp.evaluation.training_overlap import audit_training_overlap, select_questions
from search_comp.experiments.collection_history import FailureHistory
from search_comp.experiments.runtime import digest
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.workflows.trajectory_bucket_report import bucket_report, write_report
from test_tool_call_recovery import rollout, CALL, FINAL
from test_original_sft_inference import Tokenizer


def write_rows(filename, rows):
    filename.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def sample(number, recovered=0):
    row, _, _ = rollout(['<tool_call>{bad}</tool_call>'] * recovered + [CALL, FINAL])
    question = f'Which city is the capital in question {number}?'
    row.update(id=str(number), benchmark_question_id=str(number), question=question,
               original_question=question, question_id=question_key(question), correctness='Correct', judge_score=1)
    from search_comp.data.browsecomp_plus_official import task_prompt
    row['messages'][1]['content'] = task_prompt(question, True)
    row['api_messages'][1] = copy.deepcopy(row['messages'][1])
    return row


@pytest.mark.parametrize('ratios', [[], {'-1': 1}, {'01': 1}, {'0': True}, {'1': float('nan')},
                                   {'1': 1.01}, {'1': -.1}, {'1': 1, '1+': 1}, {'2+': 1, '3+': 1}])
def test_invalid_recipes_fail_before_processing(ratios):
    with pytest.raises(ValueError):
        ErrorSampling(ratios=ratios)


def test_retention_is_within_bucket_and_defaults_preserve_heldout():
    policy = ErrorSampling(ratios={'0': .29, '1': .5, '2+': 0, 'unknown': .1})
    assert policy.quota('0', 'train', 100) == 29
    assert policy.quota('1', 'train', 9) == 4
    assert policy.quota('7', 'train', 10) == 0
    assert policy.quota('2+', 'validation', 10) == 10
    assert policy.bucket(6) == '2+'
    assert policy.bucket(None) == 'unknown'
    assert ErrorSampling().quota('unknown', 'train', 10) == 10


def test_history_is_frozen_before_attempt_and_missing_outcomes_stay_unknown():
    db = sqlite3.connect(':memory:')
    history = FailureHistory(db)
    history.record('q', 1, dict(status='failed', collection_attempt=1), 'fixture')
    history.record('q', 2, dict(status='completed', collection_attempt=2, judge_score=0,
                              correctness='Incorrect'), 'fixture')
    snapshot = history.snapshot('q', 3)
    row = dict(protocol='fixture', collection_attempt=3, error_history=snapshot)
    assert error_counts(row) == dict(tool_recovery=0, incorrect_count=1, collection_fail_count=1, failure_count=2)
    history.record('q', 4, dict(status='failed', collection_attempt=4), 'later')
    assert error_counts(row)['failure_count'] == 2
    assert history.snapshot('q', 3) == snapshot
    assert not history.snapshot('q', 5)['complete']  # Attempt 3 has no archived outcome.
    assert error_counts(dict(protocol='fixture', collection_attempt=5,
                             error_history=history.snapshot('q', 5)))['failure_count'] is None
    broken = copy.deepcopy(row)
    broken['error_history']['counts']['incorrect_count'] = 9
    with pytest.raises(ValueError, match='inconsistent'):
        error_counts(broken)
    db.close()


def test_masked_recovery_preserves_tokens_and_masks_body_end_and_segment_labels(tmp_path):
    raw = sample(1, 1)
    with pytest.raises(ValueError, match='excluded'):
        normalize_collected(raw)
    row = normalize_collected(raw, recovery_policy='mask')
    assert row['error_counts']['tool_recovery'] == 1
    assert row['messages'] == raw['messages']
    class SegmentTokenizer(Tokenizer):
        def __call__(self, text, **kwargs):
            return dict(input_ids=self.encode(text), offset_mapping=[(i, i + 1) for i in range(len(text))])
    tokenizer = SegmentTokenizer()
    options = dict(call_protocol='research-original', system_prompt_mode='official-read')
    baseline = encode(row['messages'], tokenizer, allow_invalid_calls=True, **options)
    masked = encode(row['messages'], tokenizer, recovery_supervision=SUPERVISION_VERSION,
                    return_loss_segment_ids=True, **options)
    assert baseline['input_ids'] == masked['input_ids']
    text = bytes(masked['input_ids'])
    bad = (row['messages'][2]['content'] + '<|im_end|>\n').encode()
    start = text.index(bad)
    assert all(value == -100 for value in masked['labels'][start:start + len(bad)])
    from search_comp.loss_segments import SEGMENT_IGNORE
    assert set(masked['loss_segment_ids'][start:start + len(bad)]) == {SEGMENT_IGNORE}
    final = text.index(FINAL.encode())
    assert masked['labels'][final:final + len(FINAL)] == masked['input_ids'][final:final + len(FINAL)]
    write_rows(tmp_path / 'train.jsonl', [row])
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(error_sampling=dict(supervision=SUPERVISION_VERSION))))
    assert OpenSeekerDataset(tmp_path / 'train.jsonl', tokenizer)[0]['labels'] == masked['labels']
    (tmp_path / 'manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='manifest'):
        OpenSeekerDataset(tmp_path / 'train.jsonl', tokenizer)[0]
    forged = copy.deepcopy(raw)
    forged['messages'][3]['content'] += ' forged'
    with pytest.raises(ValueError, match='feedback'):
        normalize_collected(forged, recovery_policy='mask')


def test_prepare_pipeline_exact_quotas_invalid_counts_and_order_independence(tmp_path, monkeypatch):
    from search_comp.workflows import prepare_openseeker as workflow

    class MeasuredTokenizer(Tokenizer):
        name_or_path = 'mock'
        backend_tokenizer = SimpleNamespace(to_str=lambda: 'mock-backend')
        def __len__(self):
            return 256

    def initialize(models, offline, mode='normalized', recovery_policy='exclude'):
        monkeypatch.setattr(workflow, 'TOKENIZERS', {'mock': MeasuredTokenizer()}, raising=False)
        monkeypatch.setattr(workflow, 'SYSTEM_PROMPT_MODE', mode, raising=False)
        monkeypatch.setattr(workflow, 'RECOVERY_POLICY', recovery_policy, raising=False)

    class Pool:
        def __init__(self, workers, *, initializer, initargs):
            initializer(*initargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def map(self, function, items, **kwargs):
            return map(function, items)

    monkeypatch.setattr(workflow, 'initialize', initialize)
    monkeypatch.setattr(workflow, 'ProcessPoolExecutor', Pool)
    rows = [sample(i, int(i >= 4)) for i in range(8)]
    rows.append(sample(0, 1))  # Prefer the clean trajectory, independent of input order.
    rows.append(dict(sample(99), correctness='Incorrect', judge_score=0))
    source = tmp_path / 'verified.jsonl'
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(collection_identity=dict(mode='official-read'))))
    for name, ordered, workers in [('a', rows, 1), ('b', list(reversed(rows)), 3)]:
        write_rows(source, ordered)
        workflow.run(SimpleNamespace(source=SOURCE, input=[source], output=tmp_path / name,
            models=['mock'], workers=workers, offline=True, min_length=1, max_length=10000,
            exact_length=None, correctness='Correct', require_correct=True, observations='any',
            tokenizer=None, seed=42, val_fraction=0, test_fraction=0, limit=None,
            recovery_policy='mask', error_keep_ratios={'0': .5, '1': .5}, sample_seed=17))
    assert (tmp_path / 'a/train.jsonl').read_bytes() == (tmp_path / 'b/train.jsonl').read_bytes()
    kept = [json.loads(line) for line in (tmp_path / 'a/train.jsonl').read_text().splitlines()]
    assert len(kept) == 4
    assert sum(row['error_counts']['tool_recovery'] == 0 for row in kept) == 2
    manifest = json.loads((tmp_path / 'a/manifest.json').read_text())
    lengths = manifest['prepared_lengths']
    expected = [row['lengths']['mock']['total'] for row in kept]
    assert lengths['all']['count'] == lengths['splits']['train']['count'] == len(kept)
    assert lengths['splits']['train']['distributions']['mock/total']['mean'] == sum(expected) / len(expected)
    assert lengths['all']['distributions']['mock/total']['n'] == 4
    assert lengths['splits']['validation']['distributions']['mock/total'] == {'n': 0}
    assert lengths == json.loads((tmp_path / 'b/manifest.json').read_text())['prepared_lengths']
    assert manifest['counts']['duplicate_question'] == 1
    assert manifest['counts']['invalid'] == 1
    assert sum(manifest['error_buckets']['input_buckets'].values()) == len(rows)
    assert not (tmp_path / 'a/.sampling.sqlite').exists()
    if kept:
        OpenSeekerDataset(tmp_path / 'a/train.jsonl', MeasuredTokenizer())[0]


def test_overlap_three_modes_exact_fit_fuzzy_exclusion_and_fingerprint(tmp_path):
    question = 'Which historic building was designed by the same architect as this palace?'
    rows = [dict(id='1', query=question, answer='A'), dict(id='2', query='Capital of Japan?', answer='Tokyo')]
    questions = tmp_path / 'questions.jsonl'
    train = tmp_path / 'train.jsonl'
    write_rows(questions, rows)
    write_rows(train, [dict(id='t', question=question, question_id=question_key(question))])
    report = audit_training_overlap(questions, train, digest(train), .3)
    assert report['train_ids'] == ['1']
    filename = tmp_path / 'overlap.json'
    for mode, expected in [('filter', ['2']), ('off', ['1', '2']), ('train', ['1'])]:
        filename.write_text(json.dumps(dict(report, mode=mode)))
        assert [row['id'] for row in select_questions(rows, -1, filename)] == expected
    with pytest.raises(ValueError, match='指纹'):
        audit_training_overlap(questions, train, '0' * 64, .3)
    write_rows(train, [dict(id='t', question='Answer this: ' + question)])
    fuzzy = audit_training_overlap(questions, train, digest(train), .3)
    assert fuzzy['excluded_ids'] == ['1'] and fuzzy['train_ids'] == []
    filename.write_text(json.dumps(dict(fuzzy, mode='train')))
    with pytest.raises(ValueError, match='OVERLAP'):
        select_questions(rows, -1, filename)
    from search_comp.evaluation.question_selection import VERSION
    selection = tmp_path / 'fixed.json'
    selection.write_text(json.dumps(dict(version=VERSION, benchmark='browsecomp-plus',
        questions_sha256=digest(questions), source_manifest_sha256='a' * 64, selected_ids=['2'])))
    filename.write_text(json.dumps(dict(report, mode='train')))
    with pytest.raises(ValueError, match='outside OVERLAP=train'):
        select_questions(rows, -1, filename, question_selection=selection,
                         benchmark='browsecomp-plus', questions_sha256=digest(questions))
    filename.write_text(json.dumps(dict(report, mode='off')))
    assert select_questions(rows, -1, filename, question_selection=selection,
                            benchmark='browsecomp-plus', questions_sha256=digest(questions)) == rows[1:]



def test_grouped_scores_keep_failed_and_unknown_in_denominator():
    groups = training_groups([dict(id='1', correct=True), dict(id='2', correct=False),
                              dict(id='3', correct=False, judge_error='timeout')],
                             dict(mode='off', train_ids=['1']))['groups']
    assert groups['train']['accuracy'] == 1
    assert groups['non_train']['accuracy'] == 0
    assert groups['all']['accuracy'] == 1 / 3
    assert groups['all']['unknown'] == 1 and not groups['all']['complete']
    assert training_groups([], dict(train_ids=[]))['groups']['train']['accuracy'] is None


def test_report_preparation_and_model_scores_no_silent_dropped_questions(tmp_path):
    dataset = tmp_path / 'prepared'
    dataset.mkdir()
    write_rows(dataset / 'train.jsonl', [sample(1), sample(2, 1)])
    (dataset / 'error_buckets.json').write_text(json.dumps(dict(input_buckets={'0': 2}, splits=[], invalid=[])))
    scores = tmp_path / 'scores'
    scores.mkdir()
    (scores / 'per_question.json').write_text(json.dumps([
        dict(id='1', correct=True), dict(id='2', correct=False), dict(id='3', correct=False, judge_error='timeout')]))
    report = bucket_report(dataset, score_dir=scores)
    assert report['score_count'] == 3
    assert report['unmatched_score_questions'] == 1
    buckets = {row['bucket']: row for row in report['scores']}
    assert buckets['0']['accuracy'] == 1
    assert buckets['1']['accuracy'] == 0
    assert buckets['unknown']['count'] == 1 and buckets['unknown']['unknown'] == 1
    write_report(report, tmp_path / 'report')
    assert (tmp_path / 'report/error_buckets.csv').is_file()
    assert report['preparation']['input_buckets'] == {'0': 2}


def test_new_launchers_have_complete_typed_settings():
    from search_comp.experiments.runtime import ROOT
    for group, name in [('data', '40_prepare_browsecomp_plus_trajectories'),
                        ('tools', '88_trajectory_bucket_report')]:
        namespace = runpy.run_path(str(ROOT / f'scripts/{group}/py/{name}.py'))
        settings = launcher_defaults(ROOT / f'scripts/{group}/sh/{name}.sh', namespace['SCHEMA'])
        assert settings['ERROR_METRIC'] == 'tool_recovery'


@pytest.mark.parametrize('mode,expected', [('off', ['1', '2']), ('train', ['1']), ('filter', ['2'])])
def test_public_evaluation_archives_scope_and_passes_same_report_to_scoring(tmp_path, monkeypatch, mode, expected):
    from search_comp.experiments import benchmarks
    from search_comp.workflows import offline_benchmark
    from search_comp.experiments.runtime import write_json
    benchmark = tmp_path / 'benchmark'
    (benchmark / 'prepared').mkdir(parents=True)
    rows = [dict(id='1', query='Capital of France?', answer='Paris'),
            dict(id='2', query='Capital of Japan?', answer='Tokyo')]
    questions = benchmark / 'prepared/questions.jsonl'
    write_rows(questions, rows)
    train = tmp_path / 'train.jsonl'
    write_rows(train, [dict(id='training', question=rows[0]['query'], question_id=question_key(rows[0]['query']))])
    write_json(tmp_path / 'experiment.json', dict(
        dataset_manifest=dict(arguments=dict(source=SOURCE), prompt_modes={'official': 1}),
        training_config=dict(train_data_path=str(train)), data_fingerprints=dict(train_data_path=digest(train))))
    monkeypatch.setattr(benchmarks, 'configure', lambda options: None)
    monkeypatch.setattr(benchmarks, 'resolve_target', lambda *args: (SOURCE, tmp_path, 'mock', 'plain', 'checkpoint'))
    observed = []

    def engine(args):
        selected = select_questions(rows, args.limit, args.overlap_report)
        observed.append([row['id'] for row in selected])
        args.output_dir.mkdir(parents=True)
        if args.action == 'score':
            assert json.loads(args.overlap_report.read_text())['mode'] == mode
            return
        write_rows(args.output_dir / 'predictions.jsonl', [dict(id=row['id'], prediction=row['answer']) for row in selected])
        write_json(args.output_dir / 'manifest.json', dict(selected_ids=observed[-1], questions_sha256=digest(questions)))

    monkeypatch.setattr(offline_benchmark, 'run', engine)
    evaluation = benchmarks.evaluate(method='plain', benchmark='browsecomp-plus', benchmark_dir=benchmark,
        training_run=tmp_path, model_path=None, prompt_data=None, run_name=mode, environment={}, overlap=mode,
        generation=dict(prompt_profile='official', allow_visit=False, limit=-1))
    record = json.loads((evaluation / 'evaluation.json').read_text())
    assert record['overlap_report_sha256'] == digest(evaluation / 'overlap.json')
    benchmarks.score(method='plain', benchmark='browsecomp-plus', evaluation_dir=evaluation,
                     run_name='judge', judge={}, environment={})
    assert observed == [expected, expected]


def test_unknown_supervision_contract_is_rejected_before_model_loading():
    from search_comp.data.trajectory_quality import validate_quality_manifest
    record = ErrorSampling(recovery_policy='mask').record()
    validate_quality_manifest(dict(error_sampling=record))
    with pytest.raises(ValueError, match='contract'):
        validate_quality_manifest(dict(error_sampling=dict(record, supervision='future-unrecognized-version')))


def test_judge_fills_old_history_from_memory_copy_without_mutating_database(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from search_comp.experiments import trajectory_collection as tc
    from search_comp.experiments.collection_store import CollectionStore
    from search_comp.experiments.runtime import write_json
    identity = dict(source=SOURCE, mode='official-read', system='fixed system')
    row = sample(1)
    store = CollectionStore(tmp_path / 'state.sqlite', identity)
    store.add([dict(id='1', query=row['question'], answer='Paris')])
    key = row['question_id']
    store.claim(key)
    store.finish(key, dict(row, correctness='Incorrect', judge_score=0))
    first = json.loads(store.db.execute('SELECT result FROM questions').fetchone()[0])
    previous = tmp_path / 'judgments/old'
    previous.mkdir(parents=True)
    write_rows(previous / 'scored.jsonl', [first])
    write_json(previous / 'manifest.json', dict(source=SOURCE, collection_identity=identity,
                                              scored_sha256=digest(previous / 'scored.jsonl')))
    store.sync_judgments(tmp_path)
    assert store.claim(key)
    store.finish(key, dict(row, correctness=None, judge_score=None))
    store.export(tmp_path)
    store.close()
    exported = json.loads((tmp_path / 'trajectories.jsonl').read_text())
    exported.pop('error_history')  # Simulate an old export, retaining the real archived attempts.
    write_rows(tmp_path / 'trajectories.jsonl', [exported])
    write_json(tmp_path / 'collection.json', identity)
    before = digest(tmp_path / 'state.sqlite')

    def judge(messages, endpoint=0):
        payload = json.loads(messages[0]['content'].split('\n', 1)[1])
        return 'A' if payload['candidate_answer'] == payload['reference_answer'] else 'B'

    client = Mock(urls=['http://127.0.0.1:8010/v1'], side_effect=judge)
    monkeypatch.setattr(tc, 'configure', lambda values: None)
    monkeypatch.setattr('search_comp.evaluation.judging.ChatJudge', lambda *args: client)
    output = tc.judge_collection(collection_dir=str(tmp_path), run_name='new',
        urls='http://127.0.0.1:8010/v1', model='local', workers=1, attempts=1,
        max_tokens=100, timeout=1, enable_thinking=False, environment={})
    verified = json.loads((output / 'verified.jsonl').read_text())
    assert error_counts(verified)['incorrect_count'] == 1
    assert digest(tmp_path / 'state.sqlite') == before
    assert 'error_history' not in json.loads((tmp_path / 'trajectories.jsonl').read_text())


def test_report_python_entry_writes_versioned_json_csv(tmp_path, monkeypatch):
    from search_comp.experiments.runtime import ROOT
    write_rows(tmp_path / 'train.jsonl', [sample(1)])
    settings = dict(SA_ENTRY='tools/88_trajectory_bucket_report', SA_DATASET_DIR=str(tmp_path),
                    SA_SPLIT='all', SA_ERROR_METRIC='tool_recovery', SA_BUCKETS='["0","1+","unknown"]', SA_SCORE_DIR='')
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    runpy.run_path(str(ROOT / 'scripts/tools/py/88_trajectory_bucket_report.py'), run_name='__main__')
    report_dir = next((tmp_path / 'reports').iterdir())
    assert json.loads((report_dir / 'job.json').read_text())['status'] == 'complete'
    report = json.loads((report_dir / 'error_buckets.json').read_text())
    assert report['dataset'][0]['count'] == 1
    assert (report_dir / 'error_buckets.csv').is_file()


def test_split_membership_precedes_sampling_and_default_keeps_all_heldout(tmp_path):
    import io
    from collections import Counter
    from search_comp.workflows.trajectory_sampling import TrajectorySampling, grouped_split
    args = SimpleNamespace(seed=42, val_fraction=.2, test_fraction=.2)
    outputs = []
    for seed in (17, 23):
        folder = tmp_path / str(seed)
        folder.mkdir()
        policy = ErrorSampling(ratios={'0': .5}, seed=seed)
        stage = TrajectorySampling(folder, policy, args)
        handles = {name: io.StringIO() for name in ('train', 'validation', 'test', 'rejected', 'measurements')}
        for i in range(100):
            row = dict(id=str(i), question_id=str(i), error_counts=dict(tool_recovery=0), lengths={})
            stage.observe(row['error_counts'])
            stage.add(row, dict(tools={}, calls=0), None)
        try:
            stage.finish(handles, Counter(), lambda stream, row: stream.write(json.dumps(row) + '\n'))
        finally:
            stage.close()
        split_ids = {name: {json.loads(line)['question_id'] for line in handles[name].getvalue().splitlines()}
                     for name in ('train', 'validation', 'test')}
        for name, keys in split_ids.items():
            assert all(grouped_split(key, 42, .2, .2) == name for key in keys)
        assert not split_ids['train'] & (split_ids['validation'] | split_ids['test'])
        outputs.append(split_ids)
    assert outputs[0]['validation'] == outputs[1]['validation']
    assert outputs[0]['test'] == outputs[1]['test']
    assert outputs[0]['train'] != outputs[1]['train']
