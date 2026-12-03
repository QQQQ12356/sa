"""Batch calls survive collection, evidence checks, SFT and local generation."""
import copy
from types import SimpleNamespace

import pytest

from search_comp.data.collected import normalize_collected
from search_comp.data.official_native import from_api
from search_comp.data.openseeker import encode, message_calls, validate
from search_comp.evaluation.tool_agent import run_agent
from search_comp.offline.tools import OfficialLocalTools
from test_browsecomp_official_task import main_row
from test_official_boundaries import CALL, FINAL, rollout as text_rollout
from test_official_native_teacher import reply, rollout as native_rollout
from test_original_sft_inference import Tokenizer


def batch(*responses):
    response = copy.deepcopy(responses[0])
    response['choices'][0]['message']['tool_calls'] = [
        call for item in responses for call in item['choices'][0]['message']['tool_calls']]
    return response


def searches():
    return batch(reply('search', {'query': 'France'}, call_id='a'),
                 reply('search', {'query': 'Paris'}, call_id='b'))


@pytest.mark.parametrize('allow_read', [False, True])
def test_native_batch_roundtrips_and_has_two_unsupervised_observations(allow_read):
    row, snapshots, tools = native_rollout([searches(), reply(content=FINAL)], allow_read=allow_read)
    assert row['status'] == 'completed', row
    assert row['tool_call_counts'] == {'search': 2}
    assert len(snapshots) == 2
    assert [m['tool_call_id'] for m in row['api_messages'] if m['role'] == 'tool'] == ['a', 'b']
    assert len(message_calls(row['messages'][2], 'research-original')) == 2
    assert from_api(row) == row
    verified = dict(row, correctness='Correct', judge_score=1)
    normalize_collected(verified)
    encoded = encode(row['messages'], Tokenizer(), call_protocol='research-original')
    assert encoded['n_searches'] == 2 and len(encoded['regions']) == 2
    for start, end in encoded['regions']:
        assert encoded['labels'][start:end] == [-100] * (end - start)


def test_mixed_native_batch_after_search_keeps_each_read_result():
    calls = batch(reply('get_document', {'docid': '130'}, call_id='b'),
                  reply('search', {'query': 'Paris'}, call_id='c'))
    row, _, _ = native_rollout([reply('search', {'query': 'France'}, call_id='a'), calls,
                               reply(content=FINAL)])
    assert row['status'] == 'completed', row
    assert row['tool_call_counts'] == {'search': 2, 'get_document': 1}
    assert [e['tool_call_id'] for e in row['tool_executions']] == ['a', 'b', 'c']
    validate(row)


@pytest.mark.parametrize('change', ['invalid_second', 'duplicate_id', 'budget'])
def test_native_batch_preflight_executes_nothing_on_invalid_batch(change):
    response = searches()
    if change == 'invalid_second':
        response['choices'][0]['message']['tool_calls'][1]['function']['name'] = 'unknown'
    elif change == 'duplicate_id':
        response['choices'][0]['message']['tool_calls'][1]['id'] = 'a'
    row, _, tools = native_rollout([response], max_calls=1 if change == 'budget' else 200)
    assert row['status'] == 'failed'
    assert row['error'] == {'invalid_second': 'unknown_tool', 'duplicate_id': 'duplicate_official_call_id',
                            'budget': 'tool_budget'}[change]
    assert not tools.counts and not row['tool_executions']


def test_native_runtime_failure_preserves_earlier_batch_result(monkeypatch):
    from test_official_native_teacher import Corpus

    search = Corpus.search

    def fail_second(self, query, topk):
        if query == 'Paris':
            raise OSError('unavailable corpus')
        return search(self, query, topk)

    monkeypatch.setattr(Corpus, 'search', fail_second)
    row, _, _ = native_rollout([searches()])
    assert row['status'] == 'failed'
    assert [e['tool_call_id'] for e in row['tool_executions']] == ['a']
    assert row['api_messages'][-1]['tool_call_id'] == 'a'


@pytest.mark.parametrize('change', ['reorder', 'missing', 'extra', 'execution'])
def test_batch_result_corruption_is_rejected(change):
    row, _, _ = native_rollout([searches(), reply(content=FINAL)])
    if change == 'reorder':
        row['api_messages'][3:5] = reversed(row['api_messages'][3:5])
    elif change == 'missing':
        del row['api_messages'][4]
    elif change == 'extra':
        row['api_messages'].insert(5, copy.deepcopy(row['api_messages'][4]))
    else:
        row['tool_executions'].pop()
    with pytest.raises(ValueError):
        from_api(row)


@pytest.mark.parametrize('recovery', [0, 5])
def test_text_batch_and_combined_observations_validate(recovery):
    row, _ = text_rollout([CALL + '\n' + CALL, FINAL], total=recovery)
    assert row['status'] == 'completed', row
    assert row['tool_call_counts'] == {'search': 2}
    assert 'recovered_tool_errors' not in row
    validate(row)
    row['messages'][3]['content'] += row['messages'].pop(4)['content']
    validate(row)
    row['messages'][3]['content'] += '<tool_response>[]</tool_response>'
    with pytest.raises(ValueError, match='invalid_official_observation'):
        validate(row)


def test_text_missing_batch_result_is_rejected():
    row, _ = text_rollout([CALL + CALL, FINAL], total=0)
    row['messages'].pop(4)
    with pytest.raises(ValueError, match='missing_official_observation'):
        validate(row)


def test_invalid_second_text_call_rejects_whole_batch_before_recovery():
    bad = CALL + '<tool_call>{"name":"unknown","arguments":{}}</tool_call>'
    row, _ = text_rollout([bad, CALL + CALL, FINAL])
    assert row['status'] == 'completed', row
    assert row['tool_error_counts'] == {'unknown_tool': 1}
    assert row['tool_call_counts'] == {'search': 2}


@pytest.mark.parametrize('mode', ['original', 'original-read', 'openseeker'])
def test_other_text_collectors_execute_two_calls_in_one_turn(mode):
    from search_comp.experiments.trajectory_collection import collect_one
    from search_comp.offline.tools import LocalTools, OriginalLocalTools

    tokenizer = Tokenizer()
    document = dict(docid='130', title='France', text='Paris', sentences=[],
                    url='local://130', source_url='https://example.invalid/130')
    index = SimpleNamespace(search=lambda query, topk: [document])
    original = mode.startswith('original')
    tools = (OriginalLocalTools if original else LocalTools)(index, tokenizer)
    action = CALL + CALL
    if not original:
        action = '<tool_calls_begin>' + action.replace('"France"', '["France"]') + '</tool_calls_end>'
    responses = iter([reply(content=action), reply(content=FINAL)])
    snapshots = []

    def teacher(messages, budget):
        snapshots.append(copy.deepcopy(messages))
        return next(responses)

    row = collect_one(dict(id='q1', query='Capital?', answer='Paris'), 'Tools',
                      SimpleNamespace(prompt_profile='original' if original else 'legacy',
                                      allow_visit=mode != 'original', collection_mode=mode),
                      teacher, tools, max_turns=3, max_total_tokens=100, max_history_chars=100000)
    assert row['status'] == 'completed', row
    assert row['tool_call_counts'] == {'search': 2}
    assert len(snapshots) == 2
    assert [m['role'] for m in snapshots[1][3:]] == ['user', 'user']
    validate(row)


def test_official_executor_preflights_the_entire_batch():
    from search_comp.evaluation.tool_agent import ToolError
    index = SimpleNamespace(search=lambda *args: pytest.fail('invalid batch executed a search'))
    tools = OfficialLocalTools(index, Tokenizer(), snippet_tokenizer=Tokenizer())
    with pytest.raises(ToolError, match='unknown_tool'):
        tools.execute([dict(name='search', arguments={'query': 'France'}),
                       dict(name='unknown', arguments={})])
    assert not tools.counts


@pytest.mark.parametrize('version', [1, 2])
@pytest.mark.parametrize('second', [CALL, '<tool_call>{"name":"unknown","arguments":{}}</tool_call>'])
def test_old_single_call_recovery_is_archive_only(version, second):
    from search_comp.data.tool_recovery import feedback
    row, _ = text_rollout([CALL, FINAL], total=0)
    row['messages'][2:2] = [dict(role='assistant', content=CALL + second),
                            feedback('official_requires_one_call', 2, version=version)]
    validate(row)
    # The same calls are accepted for current execution with no feedback.
    current, _ = text_rollout([CALL + CALL, FINAL], total=0)
    assert current['status'] == 'completed'


@pytest.mark.parametrize('prompt_version', ['official-search-agent-v1', 'official-search-agent-v2'])
def test_old_native_conversion_preserves_archived_student_system(prompt_version):
    from search_comp.data.browsecomp_plus_official import LEGACY_VERSION, system_prompt
    from search_comp.data.official_native import LEGACY_CONVERSION_VERSION, TEACHER_SYSTEMS
    row, _, _ = native_rollout()
    row['teacher_prompt_version'] = prompt_version
    row['conversion_version'] = LEGACY_CONVERSION_VERSION
    row['api_messages'][0]['content'] = TEACHER_SYSTEMS[prompt_version]
    row['messages'][0]['content'] = system_prompt(True, version=LEGACY_VERSION)
    original = copy.deepcopy(row)
    assert from_api(row) == original
    validate(row)


def test_sft_adapter_preserves_two_calls_in_one_assistant_turn():
    from search_comp.data.browsecomp_sft import normalize_browsecomp_sft
    raw = main_row()
    raw['messages'][3]['content'] += raw['messages'][5]['content']
    raw['messages'][4]['content'] += raw['messages'][6]['content']
    del raw['messages'][5:7]
    row = normalize_browsecomp_sft(raw, 'browsecomp-sft/data.parquet', 0, system_prompt_mode='official')
    assert len(message_calls(row['messages'][2], 'research-original')) == 2
    assert encode(row['messages'], Tokenizer(), call_protocol='research-original')['n_searches'] == 2


def test_local_agent_waits_for_both_results_and_keeps_batch_boundary():
    tokenizer = Tokenizer()
    document = dict(docid='130', text='Paris')
    index = SimpleNamespace(search=lambda query, topk: [document])
    tools = OfficialLocalTools(index, tokenizer, snippet_tokenizer=tokenizer)
    outputs = iter([CALL + '\n' + CALL + '<tool_response>', FINAL])
    prompts = []

    def generate(encoded, budget, *, stop_texts):
        assert '</tool_call>' not in stop_texts
        assert '<tool_response>' in stop_texts
        prompts.append(tokenizer.decode(encoded['input_ids']))
        return next(outputs), True, 20

    result = run_agent([dict(role='system', content='Tools'), dict(role='user', content='Capital?')],
                       tokenizer, generate, tools, call_protocol='research-original', max_context=10000)
    assert result['status'] == 'completed'
    assert tools.counts == {'search': 2}
    assert prompts[1].count('<tool_response>') == 2
    assert result['messages'][2]['content'] == CALL + '\n' + CALL
