"""Official recovery preserves raw history, legacy behavior and resume state."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from search_comp.data.collected import normalize_collected
from search_comp.data.openseeker import validate
from search_comp.data.tool_recovery import RecoverableToolError, official_calls
from search_comp.experiments.collection_store import CollectionStore
from search_comp.experiments.trajectory_collection import collect_one


FINAL = 'Explanation: evidence.\nExact Answer: Paris\nConfidence: 99%'
CALL = '<tool_call>{"name":"search","arguments":{"query":"France"}}</tool_call>'


def rollout(outputs, total=5, consecutive=2, tools=None, **budgets):
    snapshots = []
    replies = iter(outputs)

    def teacher(messages, remaining):
        snapshots.append(copy.deepcopy(messages))
        return dict(choices=[dict(message=dict(content=next(replies), reasoning_content='Think.'),
                                 finish_reason='stop')], usage=dict(completion_tokens=10))

    if tools is None:
        tools = Mock(retrieved={'d1'}, visited=set(), counts={}, trace=[])
        tools.execute.return_value = [dict(role='user', content='<tool_response>[{"docid":"d1","snippet":"Paris"}]</tool_response>')]
    limits = dict(max_turns=10, max_total_tokens=200, max_history_chars=10000)
    limits.update(budgets)
    row = collect_one(dict(id='q1', query='Capital?', answer='Paris'), 'fixed system',
                      SimpleNamespace(prompt_profile='official', allow_visit=True, collection_mode='official-read'),
                      teacher, tools, max_recoverable_tool_errors=total,
                      max_consecutive_tool_errors=consecutive, **limits)
    return row, snapshots, tools


@pytest.mark.parametrize('bad', [
    '<tool_call>{broken}</tool_call>', '<tool_call>{',
    '<tool_call>[]</tool_call>', CALL + CALL,
    '<tool_call>{"name":"visit","arguments":{}}</tool_call>',
    '<tool_call>{"name":"search","arguments":{"query":["France"]}}</tool_call>',
    '<tool_call>{"name":"search","arguments":{"query":"France","extra":1}}</tool_call>',
])
def test_corrected_call_preserves_history_and_passes_validation(bad):
    row, snapshots, tools = rollout([bad, CALL, FINAL])
    assert row['status'] == 'completed'
    assert row['prediction'] == 'Paris'
    assert row['recovered_tool_errors'] == 1
    assert row['generated_tokens'] == 30
    assert tools.execute.call_count == 1
    assert snapshots[1][:len(snapshots[0])] == snapshots[0]
    assert snapshots[1][2]['content'] == bad
    assert 'No tool was executed' in snapshots[1][3]['content']
    assert set(snapshots[1][3]) == {'role', 'content'}
    validate(row)
    row.update(correctness='Correct', judge_score=1)
    with pytest.raises(ValueError, match='recovered_tool_errors_excluded_from_training'):
        normalize_collected(row)


def test_zero_preserves_fail_fast_and_no_feedback():
    row, snapshots, tools = rollout(['<tool_call>{broken}</tool_call>', FINAL], total=0)
    assert row['status'] == 'failed'
    assert len(snapshots) == 1
    assert 'recovered_tool_errors' not in row
    tools.execute.assert_not_called()
    # The old execution path still delegates argument validation to the tool.
    tools = Mock(retrieved=set(), visited=set(), counts={}, trace=[])
    tools.execute.side_effect = RuntimeError('execution failed')
    row, _, _ = rollout([CALL], total=0, tools=tools)
    assert row['status'] == 'failed'


def test_limits_and_successful_execution_reset():
    bad = '<tool_call>{bad}</tool_call>'
    row, _, _ = rollout([bad, bad, bad])
    assert row['error'] == 'tool_call_recovery_limit'
    assert row['recovered_tool_errors'] == 2
    row, _, _ = rollout([bad, CALL, bad, CALL, FINAL], total=2, consecutive=1)
    assert row['status'] == 'completed'
    row, _, _ = rollout([bad, CALL, bad], total=1)
    assert row['error'] == 'tool_call_recovery_limit'
    row, _, _ = rollout([bad], max_total_tokens=10)
    assert row['error'] == 'generation_token_limit'
    row, _, _ = rollout([bad], max_turns=1)
    assert row['error'] == 'turn_limit'


def test_runtime_errors_and_invalid_final_are_not_recovered():
    tools = Mock(retrieved=set(), visited=set(), counts={}, trace=[])
    tools.execute.side_effect = OSError('index unavailable')
    row, snapshots, _ = rollout([CALL], tools=tools)
    assert row['status'] == 'failed'
    assert len(snapshots) == 1
    assert 'recovered_tool_errors' not in row
    row, _, _ = rollout(['I should search more.'])
    assert row['error'] == 'missing_official_answer_fields'


def test_forged_error_observations_are_rejected():
    row, _, _ = rollout(['<tool_call>{bad}</tool_call>', CALL, FINAL])
    row['messages'][3]['tool_call_error']['assistant_index'] = 100
    with pytest.raises(ValueError, match='invalid tool recovery feedback'):
        validate(row)
    row, _, _ = rollout(['<tool_call>{bad}</tool_call>', CALL, FINAL])
    row['messages'][2]['content'] = CALL
    row['messages'][2]['reasoning_content'] = ''
    with pytest.raises(ValueError, match='without a rejected call'):
        validate(row)


def test_read_tool_schema_and_mode():
    text = '<tool_call>{"name":"get_document","arguments":{"docid":"d1"}}</tool_call>'
    assert official_calls(text, True)[0]['name'] == 'get_document'
    with pytest.raises(RecoverableToolError, match='unknown_tool'):
        official_calls(text, False)


def test_existing_collection_reuses_completed_rows_after_enabling_recovery(tmp_path):
    identity = dict(source='test', mode='official-read', system='same')
    filename = tmp_path / 'state.sqlite'
    store = CollectionStore(filename, identity)
    store.add([dict(id='q1', query='Capital?', answer='Paris')])
    key, _ = store.candidates(False)[0]
    store.claim(key)
    store.finish(key, dict(status='completed', id='q1'))
    store.close()
    store = CollectionStore(filename, dict(identity, max_recoverable_tool_errors=5,
                                           max_consecutive_tool_errors=2))
    try:
        assert store.count() == 1
        assert not store.candidates(True)
        assert len(store.history()) == 2
        assert store.db.execute('SELECT count(*) FROM question_attempts').fetchone()[0] == 1
    finally:
        store.close()


def test_real_official_executor_and_judging_keep_recovery_history(tmp_path):
    from search_comp.experiments import trajectory_collection as tc
    from search_comp.offline.tools import OfficialLocalTools

    index = Mock()
    document = dict(docid='d1', text='Paris', raw_text='Paris')
    index.search_with_scores.return_value = [document]
    index.get.return_value = document
    tokenizer = Mock()
    tokenizer.encode.return_value = [1]
    tools = OfficialLocalTools(index, tokenizer, snippet_tokenizer=tokenizer)
    read = '<tool_call>{"name":"get_document","arguments":{"docid":"d1"}}</tool_call>'
    row, _, _ = rollout(['<tool_call>{bad}</tool_call>', CALL, read, FINAL], tools=tools)
    assert row['status'] == 'completed'
    assert row['tool_call_counts'] == {'search': 1, 'get_document': 1}
    index.search_with_scores.assert_called_once_with('France', 5)
    index.get.assert_called_once_with('d1')
    (tmp_path / 'trajectories.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    (tmp_path / 'collection.json').write_text(json.dumps(dict(source=row['source'], mode='official-read')),
                                             encoding='utf-8')
    def judge(messages, endpoint=0):
        payload = json.loads(messages[0]['content'].split('\n', 1)[1])
        return 'A' if payload['candidate_answer'] == 'Paris' else 'B'

    client = Mock(urls=['http://127.0.0.1:8010/v1'], side_effect=judge)
    with patch.object(tc, 'configure'), patch('search_comp.evaluation.judging.ChatJudge', return_value=client):
        tc.judge_collection(collection_dir=str(tmp_path), run_name='recovery',
                            urls='http://127.0.0.1:8010/v1', model='local', workers=1, attempts=1,
                            max_tokens=100, timeout=1, enable_thinking=False, environment={})
    output = next((tmp_path / 'judgments').iterdir())
    verified = json.loads((output / 'verified.jsonl').read_text(encoding='utf-8'))
    assert verified['judge_score'] == 1
    assert verified['messages'] == row['messages']
    from search_comp.workflows.prepare_openseeker import measure
    normalized, facts, rejection = measure((row['source'], 0, verified))
    assert normalized is None and facts is None
    assert rejection['reason'] == 'recovered_tool_errors_excluded_from_training'


def test_progress_counts_feedback_without_counting_failed_attempt(tmp_path):
    from search_comp.experiments.collection_progress import CollectionProgress

    progress = CollectionProgress(tmp_path, 10, 0, 1, emit=lambda line: None)
    progress.start('key', 'q1')
    progress.event('key', 'tool_call_error', turn=1, error='invalid_tool_call')
    progress.finish('key', dict(status='completed'))
    report = progress.tick(force=True)
    assert report['recovered_tool_errors'] == 1
    assert report['tool_error_counts'] == {'invalid_tool_call': 1}
    assert report['failed_this_run'] == 0
