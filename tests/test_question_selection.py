"""Frozen selections preserve order, training exclusion and evaluation ownership."""
import json
from pathlib import Path

import pytest

from search_comp.evaluation.question_selection import (
    VERSION, export_selection, compare_selections, load_selection,
)
from search_comp.evaluation.training_overlap import select_questions
from search_comp.experiments import benchmarks
from search_comp.experiments.runtime import digest, read_json, write_json


def completed(directory, ids=('2', '0'), method='plain', fingerprint='a' * 64, benchmark='browsecomp-plus'):
    results = directory / 'results'
    results.mkdir(parents=True)
    predictions = results / 'predictions.jsonl'
    predictions.write_text(''.join(json.dumps({'id': key, 'status': 'empty_answer'}) + '\n' for key in ids))
    write_json(results / 'manifest.json', dict(status='complete', benchmark=benchmark,
        selected_ids=list(ids), questions_sha256=fingerprint, predictions_sha256=digest(predictions)))
    write_json(directory / 'job.json', dict(status='complete', operation='evaluate'))
    write_json(directory / 'evaluation.json', dict(method=method, benchmark=benchmark,
        predictions=str(predictions), predictions_sha256=digest(predictions), generation={'limit': -1},
        engine_manifest_sha256=digest(results / 'manifest.json')))
    return directory


@pytest.fixture
def selection(tmp_path):
    source = completed(tmp_path / 'plain')
    filename = tmp_path / 'selection.json'
    export_selection(source, filename)
    return filename


def test_export_is_ordered_provenance_only_and_never_overwrites(tmp_path, selection):
    record = load_selection(selection)
    assert record['selected_ids'] == ['2', '0']
    assert record['source_manifest_sha256'] == digest(tmp_path / 'plain/results/manifest.json')
    assert 'prediction' not in record and 'answer' not in record
    with pytest.raises(FileExistsError):
        export_selection(tmp_path / 'plain', selection)


def test_selection_follows_manifest_order_not_benchmark_order(selection):
    rows = [dict(id=str(i)) for i in range(3)]
    selected = select_questions(rows, -1, question_selection=selection,
                                benchmark='browsecomp-plus', questions_sha256='a' * 64)
    assert selected == [rows[2], rows[0]]


@pytest.mark.parametrize('change,message', [
    ('limit', 'LIMIT=-1'), ('fingerprint', 'questions_sha256'),
    ('missing', 'missing'), ('duplicate', 'duplicate'), ('benchmark', 'benchmark'),
    ('empty', 'nonempty'), ('version', 'version'),
])
def test_invalid_selection_fails_before_generation(selection, change, message):
    record = read_json(selection)
    limit, fingerprint, rows = -1, 'a' * 64, [dict(id=str(i)) for i in range(3)]
    if change == 'limit': limit = 0
    if change == 'fingerprint': fingerprint = 'b' * 64
    if change == 'missing': record['selected_ids'] = ['missing']
    if change == 'duplicate': record['selected_ids'] = ['2', '2']
    if change == 'benchmark': record['benchmark'] = 'hotpotqa'
    if change == 'empty': record['selected_ids'] = []
    if change == 'version': record['version'] = 'unknown'
    write_json(selection, record)
    with pytest.raises(ValueError, match=message):
        select_questions(rows, limit, question_selection=selection,
                         benchmark='browsecomp-plus', questions_sha256=fingerprint)


def test_fixed_selection_rejects_training_overlap_without_silently_dropping(selection, tmp_path):
    report = tmp_path / 'overlap.json'
    write_json(report, {'excluded_ids': ['2']})
    with pytest.raises(ValueError, match='overlaps training: 2'):
        select_questions([{'id': '2'}, {'id': '0'}], -1, report,
                         question_selection=selection, benchmark='browsecomp-plus', questions_sha256='a' * 64)
    assert select_questions([{'id': '2'}, {'id': '0'}], 1, report) == [{'id': '0'}]


@pytest.mark.parametrize('method', ['plain', 'baseline'])
@pytest.mark.parametrize('benchmark', ['browsecomp-plus', 'nq', 'triviaqa', 'hotpotqa', '2wikimultihopqa', 'musique'])
def test_export_supports_plain_and_baseline(tmp_path, method, benchmark):
    source = completed(tmp_path / method, method=method, benchmark=benchmark)
    output = tmp_path / 'selection.json'
    assert export_selection(source, output)['questions'] == 2
    record = load_selection(output, benchmark)
    assert record['selected_ids'] == ['2', '0']
    assert record['source_evaluation_dir'] == str(source.resolve())
    assert record['source_manifest_sha256'] == digest(source / 'results/manifest.json')


@pytest.mark.parametrize('method', ['beacon', 'unknown'])
def test_export_rejects_unsupported_methods(tmp_path, method):
    source = completed(tmp_path / method, method=method)
    output = tmp_path / 'selection.json'
    with pytest.raises(ValueError, match='only plain or baseline'):
        export_selection(source, output)
    assert not output.exists()


@pytest.mark.parametrize('method', ['plain', 'baseline'])
def test_export_rejects_duplicate_predictions(tmp_path, method):
    source = completed(tmp_path / method, ids=('2', '2'), method=method)
    with pytest.raises(ValueError, match='duplicate'):
        export_selection(source, tmp_path / 'bad.json')


def test_compare_qa_requires_same_benchmark(tmp_path):
    source = completed(tmp_path / 'plain', benchmark='nq')
    target = completed(tmp_path / 'baseline', method='baseline', benchmark='nq')
    assert compare_selections(source, target)['aligned']
    other = completed(tmp_path / 'other', method='baseline', benchmark='triviaqa')
    with pytest.raises(ValueError, match='benchmark'):
        compare_selections(source, other)


def test_compare_checks_order_and_retains_empty_answers(tmp_path):
    source = completed(tmp_path / 'plain')
    target = completed(tmp_path / 'baseline', method='baseline')
    assert compare_selections(source, target)['questions'] == 2
    reversed_run = completed(tmp_path / 'reversed', ids=('0', '2'), method='baseline')
    with pytest.raises(ValueError, match='selected_ids'):
        compare_selections(source, reversed_run)


def test_generation_archives_selection_and_scoring_uses_snapshot(tmp_path, monkeypatch):
    from search_comp.workflows import offline_benchmark as workflow

    root = tmp_path / 'benchmark'
    (root / 'prepared').mkdir(parents=True)
    questions = root / 'prepared/questions.jsonl'
    questions.write_text('{}\n')
    source = completed(tmp_path / 'plain', fingerprint=digest(questions))
    selection = tmp_path / 'selection.json'
    export_selection(source, selection)
    monkeypatch.setattr(benchmarks, 'configure', lambda _: None)
    monkeypatch.setattr(benchmarks, 'ROOT', tmp_path)

    def engine(args):
        frozen = Path(args.question_selection)
        assert frozen.name == 'question_selection.json' and frozen != selection
        if args.action == 'score':
            assert args.limit == -1
            return
        args.output_dir.mkdir()
        predictions = args.output_dir / 'predictions.jsonl'
        predictions.write_text('{"id":"2"}\n{"id":"0"}\n')
        write_json(args.output_dir / 'manifest.json', dict(status='complete', benchmark='browsecomp-plus',
            selected_ids=['2', '0'], questions_sha256=digest(questions),
            question_selection_sha256=digest(frozen), predictions_sha256=digest(predictions)))

    monkeypatch.setattr(workflow, 'run', engine)
    directory = benchmarks.evaluate(method='baseline', benchmark='browsecomp-plus', benchmark_dir=root,
        training_run=None, model_path=tmp_path / 'base', prompt_data=None, run_name='aligned',
        generation={'question_selection': str(selection), 'limit': -1}, environment={})
    archived = directory / 'question_selection.json'
    assert digest(archived) == digest(selection)
    selection.unlink()  # Scoring does not depend on the external export's location.
    benchmarks.score(method='baseline', benchmark='browsecomp-plus', evaluation_dir=directory,
                     run_name='judge', judge={'judge_backend': 'local', 'judge_model': None}, environment={})
    write_json(archived, dict(read_json(archived), selected_ids=['0', '2']))
    with pytest.raises(ValueError, match='SHA256'):
        benchmarks.resolve_evaluation('baseline', 'browsecomp-plus', directory)


def test_resume_rejects_changed_selection_fingerprint(tmp_path):
    from search_comp.evaluation.benchmark_resume import resume_prefix

    previous = completed(tmp_path / 'plain')
    manifest_file = previous / 'results/manifest.json'
    metadata = read_json(manifest_file)
    metadata.update(model='/base', kind='plain', index={}, question_selection_sha256='old')
    write_json(manifest_file, metadata)
    current = dict(metadata, question_selection_sha256='new')
    with pytest.raises(ValueError, match='固定题目清单'):
        resume_prefix(previous, [{'id': '2'}, {'id': '0'}, {'id': '3'}], current,
                      digest(manifest_file), metadata['predictions_sha256'])


@pytest.mark.parametrize('benchmark', ['browsecomp-plus', 'nq'])
def test_workflow_applies_selection_before_generation_and_score(tmp_path, monkeypatch, benchmark):
    from search_comp.workflows import offline_benchmark as workflow

    selection = tmp_path / 'selection.json'
    export_selection(completed(tmp_path / 'plain', benchmark=benchmark), selection)
    rows = [dict(id=str(i), query='Question ' + str(i), answer='Answer') for i in range(3)]
    prepared = {'questions_sha256': 'a' * 64, 'corpus_sha256': 'b' * 64}
    monkeypatch.setattr(workflow, 'prepared_questions', lambda *args: (rows, prepared))
    monkeypatch.setattr(workflow, 'enforce_offline', lambda: None)
    monkeypatch.setattr(workflow, 'resolve_checkpoint', lambda *args: ('/base', 'plain'))
    monkeypatch.setattr(workflow, 'verify_index', lambda *args: {})
    seen = []

    def generate(args, output, selected, manifest, index):
        seen.append([row['id'] for row in selected])
        prediction = output / 'predictions.jsonl'
        prediction.write_text(''.join(json.dumps(dict(row, status='empty_answer')) + '\n' for row in selected))
        return prediction

    def score(args, output, selected, manifest, prediction):
        seen.append([row['id'] for row in selected])

    monkeypatch.setattr(workflow, 'run_phase', generate)
    monkeypatch.setattr(workflow, 'score_phase', score)
    for action in ('run', 'score'):
        args = benchmarks.offline_options(benchmark, tmp_path, action=action, limit=-1,
            question_selection=selection, output_dir=tmp_path / action, model='/base', kind='plain',
            snippet_tokenizer_path=tmp_path, prompt_profile='official', model_origin='base-qwen35', retrieval_only=True,
            predictions=tmp_path / 'run/predictions.jsonl')
        workflow.run(args)
        assert read_json(tmp_path / action / 'manifest.json')['question_selection_sha256'] == digest(selection)
    assert seen == [['2', '0'], ['2', '0']]


@pytest.mark.parametrize('method', ['plain', 'baseline'])
def test_export_rejects_missing_predictions_even_with_updated_checksums(tmp_path, method):
    source = completed(tmp_path / method, method=method)
    prediction = source / 'results/predictions.jsonl'
    prediction.write_text('{"id":"2"}\n')
    manifest_file = source / 'results/manifest.json'
    write_json(manifest_file, dict(read_json(manifest_file), predictions_sha256=digest(prediction)))
    evaluation_file = source / 'evaluation.json'
    write_json(evaluation_file, dict(read_json(evaluation_file), predictions_sha256=digest(prediction),
                                    engine_manifest_sha256=digest(manifest_file)))
    with pytest.raises(ValueError, match='missing or duplicate'):
        export_selection(source, tmp_path / 'selection.json')


@pytest.mark.parametrize('benchmark', ['nq', 'browsecomp-plus'])
def test_fixed_selection_incremental_run_and_score(tmp_path, monkeypatch, benchmark):
    from search_comp.data.agent_prompt import prompt_metadata
    from search_comp.workflows import offline_benchmark as workflow

    root = tmp_path / 'benchmark'
    (root / 'prepared').mkdir(parents=True)
    questions = root / 'prepared/questions.jsonl'
    rows = [dict(id=str(i), query=f'Q{i}', answer='A') for i in range(105)]
    questions.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    prepared = dict(questions_sha256=digest(questions), corpus_sha256='a' * 64)
    monkeypatch.setattr(benchmarks, 'configure', lambda _: None)
    monkeypatch.setattr(benchmarks, 'ROOT', tmp_path)
    monkeypatch.setattr(workflow, 'prepared_questions', lambda *args: (rows, prepared))
    monkeypatch.setattr(workflow, 'enforce_offline', lambda: None)
    monkeypatch.setattr(workflow, 'resolve_checkpoint', lambda *args: ('/base', 'plain'))
    monkeypatch.setattr(workflow, 'verify_index', lambda *args: {})
    monkeypatch.setattr(workflow, 'agent_prompt', lambda args: ('system', 'test'))
    generated = []

    def generate(args, output, selected, manifest, index, prompt=None):
        generated.append([row['id'] for row in selected])
        file = output / 'predictions.jsonl'
        file.write_text(''.join(json.dumps(dict(row, sample_index=i, status='completed',
                             **prompt_metadata('system'))) + '\n' for i, row in enumerate(selected)))
        return file

    monkeypatch.setattr(workflow, 'run_phase', generate)

    def evaluate(file, limit, previous=None, temperature=0.7):
        return benchmarks.evaluate(method='baseline', benchmark=benchmark, benchmark_dir=root,
            training_run=None, model_path=tmp_path / 'base', prompt_data=None, run_name='aligned',
            generation=dict(question_selection=str(file), limit=limit, temperature=temperature,
                            prompt_profile='official', snippet_tokenizer_path=str(tmp_path),
                            allow_visit=False), environment={}, resume_from=previous)

    first, extra = tmp_path / 'first.json', tmp_path / 'extra.json'
    for file, ids in [(first, ['2', '0', '1']), (extra, ['0', '4', '2', '5'])]:
        export_selection(completed(tmp_path / file.stem, ids, benchmark=benchmark,
                                   fingerprint=digest(questions)), file)
    a = evaluate(first, 1)
    b = evaluate(first, 2, a)
    with pytest.raises(ValueError, match='temperature'):
        evaluate(extra, -1, b, temperature=0.8)
    with pytest.raises(ValueError, match='没有新增'):
        evaluate(first, 2, b)
    c = evaluate(extra, 3, b)
    assert digest(c / 'incoming_selection.json') == digest(extra)
    assert load_selection(c / 'question_selection.json')['selected_ids'] == ['2', '0', '4', '5']
    d = evaluate(extra, -1, c)
    assert generated == [['2'], ['0'], ['4'], ['5']]
    assert read_json(d / 'results/manifest.json')['resume']['reused'] == 3
    predictions = [json.loads(line) for line in (d / 'results/predictions.jsonl').read_text().splitlines()]
    assert [row['id'] for row in predictions] == ['2', '0', '4', '5']
    assert [row['sample_index'] for row in predictions] == list(range(4))
    first.unlink()
    extra.unlink()
    scored = []
    monkeypatch.setattr(workflow, 'score_phase', lambda args, output, selected, *rest:
                        scored.append([row['id'] for row in selected]))
    benchmarks.score(method='baseline', benchmark=benchmark, evaluation_dir=c,
                     run_name='score', judge={'judge_backend': 'local', 'judge_model': tmp_path}, environment={})
    assert scored == [['2', '0', '4']]

    # A non-prefix set of 40 IDs, including IDs outside the dataset's first 100.
    seed = tmp_path / 'seed.json'
    old_ids = [str(i) for i in reversed(range(0, 105, 3))] + ['1', '4', '7', '10', '13']
    export_selection(completed(tmp_path / 'seed', old_ids, benchmark=benchmark,
                               fingerprint=digest(questions)), seed)
    initial = evaluate(seed, -1)
    seed.unlink()
    filled = evaluate('', 100, initial)
    unseen = [row['id'] for row in rows if row['id'] not in old_ids]
    assert generated[-1] == unseen[:60]
    assert read_json(filled / 'results/manifest.json')['resume']['reused'] == 40
    assert load_selection(filled / 'question_selection.json')['selected_ids'] == old_ids + unseen[:60]
    assert not (filled / 'incoming_selection.json').exists()
    benchmarks.score(method='baseline', benchmark=benchmark, evaluation_dir=filled,
                     run_name='score', judge={'judge_backend': 'local', 'judge_model': tmp_path}, environment={})
    assert scored[-1] == old_ids + unseen[:60]
    full = evaluate('', -1, filled)
    assert generated[-1] == unseen[60:]
    assert read_json(full / 'results/manifest.json')['selected_ids'] == old_ids + unseen
    with pytest.raises(ValueError, match='没有新增'):
        evaluate('', -1, full)


@pytest.mark.parametrize('mode,expected', [('filter', ['3', '0', '2']), ('train', ['3', '1'])])
def test_autofill_respects_original_overlap_scope(tmp_path, monkeypatch, mode, expected):
    from search_comp.evaluation.question_selection import autofill_selection
    from search_comp.workflows import offline_benchmark as workflow

    directory = completed(tmp_path / 'source', ['3'])
    write_json(directory / 'overlap.json', dict(mode=mode, excluded_ids=['1'], train_ids=['1', '3']))
    previous = dict(read_json(directory / 'evaluation.json'), overlap_report_sha256=digest(directory / 'overlap.json'))
    rows = [dict(id=i) for i in range(4)]
    monkeypatch.setattr(workflow, 'prepared_questions', lambda *args: (rows, dict(questions_sha256='a' * 64)))
    assert autofill_selection(directory, previous, tmp_path, -1)['selected_ids'] == expected
    monkeypatch.setattr(workflow, 'prepared_questions', lambda *args: (rows, dict(questions_sha256='b' * 64)))
    with pytest.raises(ValueError, match='题库指纹'):
        autofill_selection(directory, previous, tmp_path, -1)
