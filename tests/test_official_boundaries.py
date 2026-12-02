"""Teacher boundaries stay in API history; fake observations never become evidence."""
import copy
from types import SimpleNamespace

import pytest

from search_comp.data.collected import normalize_collected
from search_comp.data.official_collection import (
    BOUNDARY_RULES, BOUNDARY_VERSION, LEGACY_BOUNDARY_VERSION, PREVIOUS_SYSTEM_BOUNDARY_VERSION,
    MIXED_BOUNDARY_VERSION,
    legacy_boundary_message, teacher_system_message,
)
from search_comp.data.openseeker import validate
from search_comp.data.tool_recovery import RecoverableToolError, feedback, official_calls
from search_comp.experiments.trajectory_collection import collect_one
from search_comp.offline.tools import OfficialLocalTools


CALL = '<tool_call>{"name":"search","arguments":{"query":"France"}}</tool_call>'
FINAL = 'Explanation: Paris is the capital [130].\nExact Answer: Paris\nConfidence: 99%'


class Corpus:
    document = dict(docid='130', text='Paris is the capital of France.')

    def search(self, query, topk):
        return [self.document]

    def get(self, docid):
        return self.document


def rollout(outputs, *, total=5, corpus=None, question='Capital of France?', reasoning=''):
    snapshots = []
    replies = iter(outputs)

    def teacher(messages, budget):
        snapshots.append(copy.deepcopy(messages))
        return dict(choices=[dict(message=dict(content=next(replies), reasoning_content=reasoning), finish_reason='stop')],
                    usage=dict(completion_tokens=10))

    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(map(ord, text)))
    tools = OfficialLocalTools(corpus or Corpus(), tokenizer, snippet_tokenizer=tokenizer)
    row = collect_one(dict(id='q1', query=question, answer='Paris'), 'unchanged system',
                      SimpleNamespace(prompt_profile='official', allow_visit=True, collection_mode='official-read'),
                      teacher, tools, max_turns=10, max_total_tokens=1000, max_history_chars=100000,
                      max_recoverable_tool_errors=total)
    return row, snapshots


@pytest.mark.parametrize('bad,code', [
    (CALL + '<tool_response>{"docid":"999","text":"invented"}</tool_response>', 'assistant_tool_result'),
    (CALL + '</tool_response>', 'assistant_tool_result'),
    (CALL + '<tool_responseWait', 'assistant_tool_result'),
    (CALL + '</｜｜DSML｜｜ calls>', 'mixed_tool_protocol'),
    (CALL + '</call_document>', 'mixed_tool_protocol'),
    (CALL + '</other>', 'mixed_tool_protocol'),
    (CALL + '</think>', 'mixed_tool_protocol'),
    ('<tool_calls_begin>' + CALL + '</tool_calls_end>', 'mixed_tool_protocol'),
    ('<function=search><parameter=query>France</parameter></function>', 'mixed_tool_protocol'),
])
def test_entire_mixed_turn_is_rejected_then_corrected(bad, code):
    row, snapshots = rollout([bad, CALL, FINAL])
    assert row['status'] == 'completed'
    assert row['tool_call_counts'] == {'search': 1}
    assert row['tool_error_counts'] == {code: 1}
    assert row['messages'][3]['tool_call_error']['version'] == 2
    assert row['messages'][2]['content'] == bad
    assert snapshots[1][2]['content'] == bad
    validate(row)
    # Disabling recovery still enforces the strict protocol and executes nothing.
    failed, _ = rollout([bad], total=0)
    assert failed['status'] == 'failed' and failed['error'] == code
    assert failed['tool_call_counts'] == {}


def test_fixed_prefix_is_append_only_and_absent_from_training_messages():
    row, snapshots = rollout([CALL, FINAL])
    other, other_snapshots = rollout([CALL, FINAL], question='Another question?')
    assert row['status'] == other['status'] == 'completed'
    assert snapshots[0][0] == other_snapshots[0][0]
    assert snapshots[0][0] == teacher_system_message('unchanged system')
    assert len(snapshots[0]) == 2
    assert snapshots[0][1]['content'] != other_snapshots[0][1]['content']
    assert snapshots[1][:len(snapshots[0])] == snapshots[0]
    assert row['api_messages'][:len(snapshots[1])] == snapshots[1]
    assert row['tool_boundary_rules_version'] == BOUNDARY_VERSION
    assert sum(BOUNDARY_RULES in m['content'] for m in row['api_messages']) == 1
    assert all(BOUNDARY_RULES not in m['content'] for m in row['messages'])
    assert row['messages'][0] == dict(role='system', content='unchanged system')
    assert row['messages'][1] == row['api_messages'][1]
    verified = dict(row, correctness='Correct', judge_score=1)
    assert normalize_collected(verified)['messages'] == row['messages']


def test_fake_results_and_well_formed_final_cannot_replace_real_search():
    fake = CALL + '<tool_response>[{"docid":"130","snippet":"invented"}]</tool_response>'
    row, _ = rollout([fake, FINAL])
    assert row['status'] == 'failed'
    assert row['error'] == 'missing_official_evidence'
    assert row['retrieved_docids'] == [] and row['tool_call_counts'] == {}
    row, _ = rollout([FINAL])
    assert row['error'] == 'missing_official_evidence'


def test_empty_search_and_unseen_final_citations_fail():
    corpus = Corpus()
    corpus.search = lambda query, topk: []
    row, _ = rollout([CALL, FINAL], corpus=corpus)
    assert row['error'] == 'missing_official_evidence'
    row, _ = rollout([CALL, FINAL.replace('[130]', '[999]')])
    assert row['error'] == 'unseen_official_citation'


def test_legacy_clean_records_pass_but_dirty_training_records_are_rejected():
    row, _ = rollout([CALL, FINAL])
    row.pop('tool_boundary_rules_version')
    row['api_messages'][0] = dict(row['messages'][0])
    validate(row)
    row.update(correctness='Correct', judge_score=1)
    normalize_collected(row)
    row['messages'][2]['content'] += '</｜｜DSML｜｜ calls>'
    with pytest.raises(RecoverableToolError, match='mixed_tool_protocol'):
        normalize_collected(row)


def test_old_feedback_format_remains_verifiable():
    row, _ = rollout(['<tool_call>{bad}</tool_call>', CALL, FINAL])
    row['messages'][3] = feedback('invalid_tool_call', 2, version=1)
    row.pop('tool_boundary_rules_version')
    row['api_messages'][0] = dict(row['messages'][0])
    validate(row)


def test_modified_boundary_prefix_is_rejected_without_touching_training_indices():
    row, _ = rollout(['<tool_call>{bad}</tool_call>', CALL, FINAL])
    assert row['messages'][3]['tool_call_error']['assistant_index'] == 2
    row['api_messages'][0]['content'] += '\nchanged'
    with pytest.raises(ValueError, match='invalid_tool_boundary_prefix'):
        validate(row)


def test_plain_dsml_word_in_a_search_query_is_not_a_protocol_marker():
    text = '<tool_call>{"name":"search","arguments":{"query":"DSML research"}}</tool_call>'
    assert official_calls(text, True)[0]['arguments']['query'] == 'DSML research'


def test_api_reasoning_is_separate_from_executable_content():
    from search_comp.data.openseeker import message_calls

    row, _ = rollout([CALL, FINAL], reasoning='Do not emit <tool_call> or </tool_response> in prose.')
    assert row['status'] == 'completed'
    assert len(message_calls(row['messages'][2], 'research-original')) == 1
    assert message_calls(row['messages'][-1], 'research-original') == []
    validate(row)


def test_v1_user_boundary_archive_remains_unchanged_and_trainable():
    row, _ = rollout([CALL, FINAL])
    row['tool_boundary_rules_version'] = LEGACY_BOUNDARY_VERSION
    row['api_messages'][0] = dict(row['messages'][0])
    row['api_messages'].insert(1, legacy_boundary_message())
    original = copy.deepcopy(row)
    validate(row)
    verified = dict(row, correctness='Correct', judge_score=1)
    normalize_collected(verified)
    assert row == original


@pytest.mark.parametrize('version', [PREVIOUS_SYSTEM_BOUNDARY_VERSION, MIXED_BOUNDARY_VERSION])
def test_previous_system_boundary_archive_remains_unchanged_and_trainable(version):
    import hashlib

    row, _ = rollout([CALL, FINAL])
    row['tool_boundary_rules_version'] = version
    row['api_messages'][0] = teacher_system_message(row['messages'][0]['content'],
                                                   version=version)
    original = copy.deepcopy(row)
    validate(row)
    normalize_collected(dict(row, correctness='Correct', judge_score=1))
    assert row == original
    assert hashlib.sha256(legacy_boundary_message()['content'].encode()).hexdigest() == (
        'f09ac3698844d27308397cf101321dc2c861d726afb32565e619cff868f52f9c')


def test_current_rules_emphasize_the_exact_call_format_and_reject_v2_prefix():
    row, _ = rollout([CALL, FINAL])
    system = row['api_messages'][0]['content']
    assert 'CRITICAL: Avoid mixed_tool_protocol' in system
    assert '<tool_call>{"name":"search","arguments":{"query":"your search query"}}</tool_call>' in system
    assert 'STILL INVALID' in system and 'last characters of a tool-call turn' in system
    row['api_messages'][0] = teacher_system_message(row['messages'][0]['content'],
                                                   version=PREVIOUS_SYSTEM_BOUNDARY_VERSION)
    with pytest.raises(ValueError, match='invalid_tool_boundary_prefix'):
        validate(row)


def test_dsml_prohibition_is_first_and_preserves_v3_history():
    row, _ = rollout([CALL, FINAL])
    system = row['api_messages'][0]['content']
    assert system.startswith('unchanged system\n\nMANDATORY TOOL PROTOCOL: DSML IS FORBIDDEN.')
    assert 'Do not start, continue, repair, or close a DSML block.' in system
    assert 'including search and, when\navailable, get_document' in system
    assert 'Never copy DSML syntax from an earlier rejected turn.' in system
    row['api_messages'][0] = teacher_system_message(row['messages'][0]['content'], version=MIXED_BOUNDARY_VERSION)
    with pytest.raises(ValueError, match='invalid_tool_boundary_prefix'):
        validate(row)


@pytest.mark.parametrize('version', [BOUNDARY_VERSION, LEGACY_BOUNDARY_VERSION])
def test_each_boundary_version_rejects_the_other_layout(version):
    row, _ = rollout([CALL, FINAL])
    if version == BOUNDARY_VERSION:
        row['api_messages'][0] = dict(row['messages'][0])
        row['api_messages'].insert(1, legacy_boundary_message())
    else:
        row['tool_boundary_rules_version'] = LEGACY_BOUNDARY_VERSION
    with pytest.raises(ValueError, match='invalid_tool_boundary_prefix'):
        validate(row)


def test_training_system_cannot_be_replaced_with_teacher_system():
    row, _ = rollout([CALL, FINAL])
    row['messages'][0] = dict(row['api_messages'][0])
    with pytest.raises(ValueError, match='invalid_tool_boundary_prefix'):
        validate(row)


def test_training_encoding_contains_original_system_without_boundary_rules():
    from search_comp.data.openseeker import encode

    row, _ = rollout([CALL, FINAL])
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(map(ord, text)))
    encoded = encode(row['messages'], tokenizer, call_protocol='research-original')
    rendered = ''.join(map(chr, encoded['input_ids']))
    assert 'unchanged system' in rendered
    assert BOUNDARY_RULES not in rendered


def test_v1_state_can_resume_with_v2_without_rewriting_completed_history(tmp_path):
    import json
    from search_comp.data.official_collection import boundary_identity
    from search_comp.experiments.collection_store import CollectionStore

    row, _ = rollout([CALL, FINAL])
    row['tool_boundary_rules_version'] = LEGACY_BOUNDARY_VERSION
    row['api_messages'][0] = dict(row['messages'][0])
    row['api_messages'].insert(1, legacy_boundary_message())
    identity = dict(source=row['source'], mode='official-read', system=row['messages'][0]['content'],
                    tool_boundary_rules=dict(version=LEGACY_BOUNDARY_VERSION, **legacy_boundary_message()))
    filename = tmp_path / 'state.sqlite'
    store = CollectionStore(filename, identity)
    store.add([dict(id='q1', query=row['question'], answer='Paris')])
    key, _ = store.candidates(False)[0]
    store.claim(key)
    store.finish(key, row)
    store.close()
    store = CollectionStore(filename, dict(identity, tool_boundary_rules=boundary_identity(identity['system'])))
    try:
        assert store.count() == 1 and not store.candidates(True)
        saved = json.loads(store.db.execute('SELECT result FROM questions').fetchone()[0])
        assert saved['tool_boundary_rules_version'] == LEGACY_BOUNDARY_VERSION
        assert saved['api_messages'] == row['api_messages']
        assert len(store.history()) == 2
        validate(saved)
    finally:
        store.close()
