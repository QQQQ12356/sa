"""Dataset rendering preserves source data and observation role boundaries."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'search_comp/workflows/render_dataset_html.py'
spec = importlib.util.spec_from_file_location('render_dataset_html', SCRIPT)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


def sample():
    return dict(id='sample', question='中文问题 </script><script>alert(1)</script>', answer='答案',
                lengths={'model': {'total': 10, 'observations': 3}}, messages=[
        dict(role='system', content='Example: <tool_response>not evidence</tool_response>'),
        dict(role='user', content='Question'),
        dict(role='assistant', content='<think>reason</think><tool_call>{"name":"search","arguments":{}}</tool_call>'),
        dict(role='user', content='<tool_response>证据 😀 <answer>quoted text</answer></tool_response>'),
        dict(role='assistant', content='<answer>答案</answer>')])


def payload(destination):
    markup = destination.read_text(encoding='utf-8')
    data = markup.split('<script id="dataset-data" type="application/json">')[1].split('</script>')[0]
    assert '<' not in data and '&' not in data
    return json.loads(data)


def test_preserves_data_and_excludes_prompt_examples(tmp_path):
    row = sample()
    source, output = tmp_path / 'data.jsonl', tmp_path / 'data.html'
    source.write_text('\ufeff' + json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
    assert renderer.render_report(source, output) == 1
    result = payload(output)['records'][0]
    assert result['raw'] == row
    assert result['observations'] == [dict(message=3, kind='tool_response',
                                          text='证据 😀 <answer>quoted text</answer>')]
    assert result['observation_chars'] == len(result['observations'][0]['text'])


def test_raw_trajectory_and_searchr1(tmp_path):
    row = dict(trajectory=json.dumps([
        dict(role='user', content='Q'), dict(role='assistant', content='<search>q</search>'),
        dict(role='tool', content='raw result'),
        dict(role='user', content=' <information>docs</information> ')]))
    record = renderer.prepare_record(row, tmp_path / 'raw.jsonl', 1)
    assert [o['kind'] for o in record['observations']] == ['raw_tool', 'information']
    assert record['raw'] == row


@pytest.mark.parametrize(('fields', 'expected'), [
    ({'correctness': 'Incorrect', 'judge_score': 0}, {'answer'}),
    ({'status': 'failed', 'error': 'invalid_tool_call'}, {'collection', 'parse', 'tool_call'}),
    ({'status': 'failed', 'error': 'unknown_tool'}, {'collection', 'tool_call'}),
    ({'status': 'failed', 'error': 'invalid_browser_arguments'}, {'collection', 'parse', 'tool_call'}),
    ({'status': 'failed', 'error': 'invalid_official_native_arguments'}, {'collection', 'parse', 'tool_call'}),
    ({'status': 'failed', 'error': 'empty_final_answer'}, {'collection', 'parse'}),
    ({'status': 'failed', 'error': 'generation_token_limit'}, {'collection', 'budget'}),
    ({'status': 'failed', 'error': 'tool_call_recovery_limit'}, {'collection', 'budget'}),
    ({'status': 'failed', 'error': 'incomplete_generation'}, {'collection', 'generation'}),
    ({'status': 'failed', 'error': 'teacher_http_429'}, {'collection', 'transport'}),
    ({'status': 'failed', 'error': 'teacher_transport_error'}, {'collection', 'transport'}),
    ({'status': 'failed', 'error': 'collection_error', 'error_type': 'JSONDecodeError'},
     {'collection', 'parse'}),
    ({'status': 'failed', 'error_type': 'RuntimeError'}, {'collection'}),
    ({'judge_score': None, 'judge_attempts': []}, {'judge'}),
    ({'correctness': None}, set()),  # Unjudged is not a judge failure.
    ({'recovered_tool_errors': 2}, {'tool_call'}),
    ({'tool_error_counts': {'invalid_tool_call': 2, 'unknown_tool': 0}}, {'tool_call', 'parse'}),
    ({'error_history': {'complete': True, 'counts': {'incorrect_count': 3, 'collection_fail_count': 2}}},
     set()),  # Previous attempts must not label the current answer as incorrect.
])
def test_error_classification(tmp_path, fields, expected):
    row = dict(sample(), **fields)
    record = renderer.prepare_record(row, tmp_path / 'data.jsonl', 1)
    assert set(record['error_types']) == expected
    assert record['raw'] == row


def test_error_evidence_uses_feedback_and_actual_tool_messages(tmp_path):
    feedback = dict(role='user', content='<tool_response>Tool call error</tool_response>',
                    tool_call_error=dict(code='invalid_tool_call', assistant_index=2))
    tool = dict(role='tool', content='Error executing browser.open: invalid cursor')
    row = dict(sample(), correctness='Correct', judge_score=1, recovered_tool_errors=1,
               tool_error_counts={'invalid_tool_call': 1},
               api_messages=[tool, dict(role='tool', content='Error rendering browser.find: invalid range')])
    row['messages'].extend([feedback, tool])
    record = renderer.prepare_record(row, tmp_path / 'data.jsonl', 1)
    assert set(record['error_types']) == {'parse', 'tool_call', 'tool_execution'}
    calls = [e for e in record['errors'] if e['type'] == 'tool_call']
    assert len(calls) == 1
    assert calls[0]['assistant_message'] == 2
    assert calls[0]['message'] == 5
    executions = [e for e in record['errors'] if e['type'] == 'tool_execution']
    assert len(executions) == 2  # Same tool message in API history is not duplicated.
    assert executions[0]['message'] == 6
    assert executions[1]['api_message'] == 1


def test_error_words_in_prompts_answers_and_documents_are_not_errors(tmp_path):
    row = dict(messages=[
        dict(role='system', content='Error executing browser.open: example'),
        dict(role='user', content='Explain invalid_tool_call'),
        dict(role='assistant', content='Error executing browser.open: quoted text'),
        dict(role='tool', content='Document about errors: Error executing browser.open: example'),
        dict(role='user', content='<tool_response>invalid_tool_call in document</tool_response>'),
    ])
    record = renderer.prepare_record(row, tmp_path / 'data.jsonl', 1)
    assert record['error_types'] == []
    assert record['errors'] == []


def test_directory_offset_limit_manifest_and_overwrite(tmp_path):
    for split in ['train', 'validation']:
        (tmp_path / f'{split}.jsonl').write_text('\n' + json.dumps(sample()) + '\n')
    (tmp_path / 'manifest.json').write_text('{"protocol":"test"}')
    destination = tmp_path / 'report.html'
    assert renderer.render_report(tmp_path, destination, split='all', offset=1, limit=1) == 1
    result = payload(destination)
    assert result['manifest']['protocol'] == 'test'
    assert result['records'][0]['source'].endswith('validation.jsonl')
    assert result['records'][0]['line'] == 2
    with pytest.raises(ValueError, match='overwrite'):
        renderer.render_report(tmp_path, tmp_path / 'manifest.json')


def test_bad_data_reports_line_and_empty_is_supported(tmp_path):
    source, destination = tmp_path / 'bad.jsonl', tmp_path / 'report.html'
    source.write_text('\n[]\n')
    with pytest.raises(ValueError, match='bad.jsonl:2:'):
        renderer.render_report(source, destination)
    source.write_text('')
    assert renderer.render_report(source, destination) == 0
    assert payload(destination)['records'] == []


def test_deepseek_collection_and_judgment_directories(tmp_path):
    collection = tmp_path / 'collection'
    collection.mkdir()
    row = dict(sample(), source='browsecomp-plus-deepseek-trajectories', status='completed',
               system_prompt_mode='official', prediction='生成答案',
               api_messages=[dict(role='assistant', content='original API content', reasoning_content='reason')],
               api_responses=[{'usage': {'prompt_tokens': 100}}],
               usage=dict(prompt_tokens=100, prompt_cache_hit_tokens=80, prompt_cache_miss_tokens=20))
    (collection / 'trajectories.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    (collection / 'failures.jsonl').write_text(json.dumps(dict(query='failed question', status='failed')) + '\n')
    (collection / 'collection.json').write_text(json.dumps(dict(source=row['source'], mode='official')))
    (collection / 'summary.json').write_text('{"completed": 1}')
    output = tmp_path / 'collection.html'
    assert renderer.render_report(collection, output) == 1
    report = payload(output)
    assert report['records'][0]['raw'] == row
    assert report['manifest']['source'] == row['source']
    assert report['metadata']['summary.json']['completed'] == 1
    with pytest.raises(ValueError, match='overwrite'):
        renderer.render_report(collection / 'trajectories.jsonl', collection / 'collection.json')
    assert renderer.render_report(collection, output, split='all', limit=-1) == 2
    assert payload(output)['records'][1]['question'] == 'failed question'
    assert renderer.render_report(collection, output, split='failures') == 1

    judgments = collection / 'judgments' / 'local'
    judgments.mkdir(parents=True)
    correct = dict(row, correctness='Correct', judge_score=1, em=1, f1=1)
    incorrect = dict(row, id='wrong', correctness='Incorrect', judge_score=0, em=0, f1=0)
    (judgments / 'scored.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in (correct, incorrect)))
    (judgments / 'verified.jsonl').write_text(json.dumps(correct) + '\n')
    (judgments / 'manifest.json').write_text('{"complete": true, "correct": 1}')
    assert renderer.render_report(judgments, output, split='all') == 2  # do not count verified twice
    assert renderer.render_report(judgments, output, split='verified') == 1
    assert payload(output)['records'][0]['raw']['correctness'] == 'Correct'
    assert renderer.render_report(judgments / 'scored.jsonl', output, limit=-1) == 2
    assert payload(output)['manifest']['complete'] is True


def test_invalid_selection_and_limits_fail_clearly(tmp_path):
    (tmp_path / 'train.jsonl').write_text(json.dumps(sample()) + '\n')
    for split in ('../train', 'unknown'):
        with pytest.raises(ValueError, match='unsupported split'):
            renderer.render_report(tmp_path, tmp_path / 'out.html', split=split)
    with pytest.raises(FileNotFoundError, match='split is absent'):
        renderer.resolve_sources(tmp_path, 'scored')
    with pytest.raises(FileNotFoundError, match='does not exist'):
        renderer.resolve_sources(tmp_path / 'missing')
    with pytest.raises(ValueError, match='limit must be'):
        renderer.render_report(tmp_path, tmp_path / 'out.html', limit=-2)
    with pytest.raises(ValueError, match='offset must be'):
        renderer.render_report(tmp_path, tmp_path / 'out.html', offset=-1)


def test_auto_handles_partial_prepared_and_failure_only_exports(tmp_path):
    source = tmp_path / 'validation.jsonl'
    source.write_text(json.dumps(sample()) + '\n')
    assert renderer.resolve_sources(tmp_path) == [source]
    source.unlink()
    source = tmp_path / 'failures.jsonl'
    source.write_text('{"status":"failed","error_type":"ValueError"}\n')
    assert renderer.render_report(tmp_path, tmp_path / 'failed.html') == 1
    assert payload(tmp_path / 'failed.html')['records'][0]['messages'] == []


def test_public_adapter_accepts_jsonl_and_keeps_input_unchanged(tmp_path, monkeypatch):
    import runpy
    from search_comp.experiments import runtime
    source = tmp_path / 'verified.jsonl'
    source.write_text(json.dumps(sample()) + '\n')
    original = source.read_bytes()
    for key, value in dict(SA_ENTRY='tools/80_dataset_report', HF_ENDPOINT='https://huggingface.co',
                           HF_HUB_OFFLINE='1', SA_DATASET_DIR=str(source), SA_SPLIT='auto',
                           SA_LIMIT='-1', SA_OFFSET='0', SA_TITLE='DS 轨迹检查').items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(runtime, 'configure', lambda environment: None)
    runpy.run_path(str(SCRIPT.parents[2] / 'scripts/tools/py/80_dataset_report.py'), run_name='__main__')
    output = next((tmp_path / 'reports').glob('*/dataset.html'))
    assert payload(output)['title'] == 'DS 轨迹检查'
    assert source.read_bytes() == original


def test_offline_client_interactions(tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js unavailable')
    source, destination = tmp_path / 'data.jsonl', tmp_path / 'data.html'
    rows = [dict(sample(), prediction='Generated result', status='completed', system_prompt_mode='official',
                 correctness='Correct', judge_score=1, em=0, f1=0.5,
                 usage=dict(prompt_tokens=100, prompt_cache_hit_tokens=80)),
            dict(id='no-observation', messages=[dict(role='user', content='Second question')])]
    source.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    renderer.render_report(source, destination)
    result = subprocess.run([node, str(Path(__file__).with_name('dataset_html_client_test.js')),
                             str(destination)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_offline_error_filter_interactions(tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js unavailable')
    source, destination = tmp_path / 'errors.jsonl', tmp_path / 'errors.html'
    rows = [dict(id='wrong', correctness='Incorrect', judge_score=0),
            dict(id='recovered', correctness='Correct', judge_score=1, messages=[
                dict(role='assistant', content='bad call'),
                dict(role='user', content='Tool call error', tool_call_error={
                    'code': 'invalid_tool_call', 'assistant_index': 0})]),
            dict(id='parse-failed', status='failed', error='invalid_browser_arguments'),
            dict(id='budget-failed', status='failed', error='tool_budget'),
            dict(id='unknown', judge_score=None),
            dict(id='clean', messages=[dict(role='user', content='plain question')])]
    source.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    renderer.render_report(source, destination)
    result = subprocess.run([node, str(Path(__file__).with_name('dataset_html_client_test.js')),
                             str(destination), 'errors'], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
