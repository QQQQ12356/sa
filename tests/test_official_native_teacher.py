"""Native teacher transport, real local tools, deterministic text conversion and resume."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from search_comp.data.browsecomp_plus_official import system_prompt
from search_comp.data.collected import normalize_collected
from search_comp.data.official_native import API_HISTORY_VERSION, TEACHER_SYSTEM, api_tools, from_api
from search_comp.data.openseeker import validate
from search_comp.experiments.collection_store import CollectionStore, trajectory_fingerprint
from search_comp.experiments.trajectory_collection import collect_one
from search_comp.offline.tools import OfficialLocalTools


FINAL = 'Explanation: Paris is the capital [130].\nExact Answer: Paris\nConfidence: 99%'


def reply(name=None, arguments=None, *, call_id='call_1', content=None, finish=None):
    message = dict(content=content, reasoning_content='Check the evidence.')
    if name:
        message['tool_calls'] = [dict(id=call_id, type='function',
                                     function=dict(name=name, arguments=json.dumps(arguments)))]
    return dict(choices=[dict(message=message, finish_reason=finish or ('tool_calls' if name else 'stop'))],
                usage=dict(completion_tokens=10))


class Corpus:
    def search(self, query, topk):
        return [dict(docid='130', text='Paris is the capital of France.')]

    def get(self, docid):
        return self.search('', 5)[0]


def rollout(replies=None, *, allow_read=True, max_calls=200, total=1000, pool=None, corpus=None, **options):
    snapshots = []
    responses = iter(replies or [reply('search', {'query': 'France'}),
                                reply('get_document', {'docid': '130'}, call_id='call_2'),
                                reply(content=FINAL)])

    def teacher(messages, budget):
        snapshots.append(copy.deepcopy(messages))
        return next(responses)

    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(map(ord, text)))
    tools = OfficialLocalTools(corpus or Corpus(), tokenizer, allow_visit=allow_read,
                               max_calls=max_calls, snippet_tokenizer=tokenizer)
    tools.batch_pool = pool
    row = collect_one(dict(id='q1', query='Capital of France?', answer='Paris'), system_prompt(allow_read),
                      SimpleNamespace(prompt_profile='official', allow_visit=allow_read,
                                      teacher_protocol='native', **options,
                                      collection_mode='official-read' if allow_read else 'official'),
                      teacher, tools, max_turns=8, max_total_tokens=total, max_history_chars=100000)
    return row, snapshots, tools


@pytest.mark.parametrize('retriever,phrase', [('dpr-nq', 'semantic relevance'), ('bm25', 'lexical matching')])
@pytest.mark.parametrize('allow_read', [False, True])
@pytest.mark.parametrize('profile', ['nq-efficient-v2', 'nq-efficient-v3'])
def test_nq_prompt_only_changes_teacher_task(retriever, phrase, allow_read, profile):
    from search_comp.data.browsecomp_plus_official import task_prompt

    row, snapshots, _ = rollout([reply('search', {'query': 'France'}), reply(content=FINAL)],
                                allow_read=allow_read, benchmark='nq', retriever=retriever,
                                teacher_task_prompt=profile)
    assert row['status'] == 'completed', row
    task = snapshots[0][1]['content']
    assert phrase in task and 'Question: Capital of France?' in task
    assert row['teacher_task_prompt'] == profile
    if profile == 'nq-efficient-v3':
        assert 'no promising new approach remains' in task
        assert 'A historical record cannot establish a current ranking' in task
        assert 'Match the answer type' in task
    else:
        assert 'A single reliable passage can be sufficient.' in task
    assert row['api_messages'][1]['content'] == task
    assert row['messages'][1]['content'] == task_prompt(row['question'], allow_read)
    assert from_api(row)['messages'] == row['messages']
    row['api_messages'][1]['content'] += ' changed'
    with pytest.raises(ValueError, match='invalid_official_native_prefix'):
        from_api(row)


def test_native_rollout_converts_to_existing_student_and_preserves_raw_history():
    row, snapshots, tools = rollout()
    assert row['status'] == 'completed', row
    assert row['api_history_version'] == API_HISTORY_VERSION
    assert row['api_messages'][0]['content'] == TEACHER_SYSTEM
    assert row['messages'][0]['content'] == system_prompt(True)
    assert row['prediction'] == 'Paris'
    assert tools.visited == {'130'}
    assert len(row['tool_executions']) == 2
    assert row['api_seconds'] > 0
    assert row['tool_timing']['search_calls'] == 1
    assert row['tool_timing']['document_read_calls'] == 1
    assert row['tool_timing']['document_cache_hits'] == 1
    assert [event['tool_call_id'] for event in row['tool_timings']] == ['call_1', 'call_2']
    assert all(event['elapsed_seconds'] > 0 for event in row['tool_timings'])
    for before, after in zip(snapshots, snapshots[1:]):
        assert after[:len(before)] == before
    assert snapshots[1][2]['content'] is None
    assert snapshots[1][2]['reasoning_content'] == 'Check the evidence.'
    assert snapshots[1][3]['role'] == 'tool'
    assert snapshots[1][3]['tool_call_id'] == 'call_1'
    assert '<tool_call>' not in json.dumps(row['api_messages'])
    assert '<tool_call>' in row['messages'][2]['content']
    assert row['messages'][3]['content'].startswith('<tool_response>')
    assert 'Paris' not in json.dumps(snapshots[0])
    original = copy.deepcopy(row)
    validate(row)
    assert from_api(from_api(row)) == row == original
    judged = dict(row, correctness='Correct', judge_score=1)
    assert normalize_collected(judged)['messages'] == row['messages']


@pytest.mark.parametrize('change', ['student', 'result', 'id', 'prediction', 'tools'])
def test_archive_tampering_fails_before_judging_or_training(change):
    row, _, _ = rollout()
    if change == 'student':
        row['messages'][3]['content'] = '<tool_response>[]</tool_response>'
    elif change == 'result':
        row['api_messages'][3]['content'] = '[]'
    elif change == 'id':
        row['api_messages'][3]['tool_call_id'] = 'other'
    elif change == 'prediction':
        row['prediction'] = 'London'
    else:
        row['api_tools'] = []
    with pytest.raises(ValueError):
        validate(row)


@pytest.mark.parametrize('bad', [
    reply('unknown', {}), reply('search', {'query': ''}), reply('search', []),
    reply('get_document', {'docid': '130'}),
    reply(content='<tool_call>{}</tool_call>'),
    reply(content='<｜｜DSML｜｜function_calls>'),
    reply('search', {'query': 'France'}, finish='length'),
    reply(finish='tool_calls'),
])
def test_invalid_calls_do_not_execute_and_raw_response_is_retained(bad):
    row, _, tools = rollout([bad], allow_read=False)
    assert row['status'] == 'failed'
    assert row['api_responses'] == [bad]
    assert not sum(tools.counts.values())
    assert not row['tool_executions']


def test_duplicate_ids_in_a_batch_are_rejected_before_execution():
    bad = reply('search', {'query': 'France'})
    bad['choices'][0]['message']['tool_calls'] *= 2
    row, _, tools = rollout([bad])
    assert row['error'] == 'duplicate_official_call_id'
    assert not sum(tools.counts.values())


def test_duplicate_ids_and_tool_budget_and_token_budget_fail():
    first = reply('search', {'query': 'France'})
    row, _, tools = rollout([first, first])
    assert row['error'] == 'duplicate_official_call_id'
    assert sum(tools.counts.values()) == 1
    row, _, tools = rollout(max_calls=1)
    assert row['status'] == 'failed'
    assert sum(tools.counts.values()) == 1
    row, _, _ = rollout(total=10)
    assert row['error'] == 'generation_token_limit'


def test_search_evidence_is_required_and_intermediate_reasoning_can_continue():
    row, _, _ = rollout([reply(content=FINAL)])
    assert row['status'] == 'failed'
    row, _, _ = rollout([reply(content='I should investigate.'), reply('search', {'query': 'France'}),
                         reply(content=FINAL)], allow_read=False)
    assert row['status'] == 'completed'


def test_answer_fields_inside_reasoning_are_not_treated_as_final_answer():
    final = reply(content=FINAL)
    final['choices'][0]['message']['reasoning_content'] = 'Candidate draft:\nExact Answer: London\nI must verify this.'
    row, _, _ = rollout([reply('search', {'query': 'France'}), final])
    assert row['status'] == 'completed', row
    assert row['prediction'] == 'Paris'
    assert from_api(row) == row


def test_old_teacher_prompt_archive_remains_readable_and_versions_are_checked():
    from search_comp.data.official_native import LEGACY_TEACHER_SYSTEM, TEACHER_PROMPT_VERSION
    row, _, _ = rollout()
    assert row['teacher_prompt_version'] == TEACHER_PROMPT_VERSION
    legacy = copy.deepcopy(row)
    legacy.pop('teacher_prompt_version')
    legacy['api_messages'][0]['content'] = LEGACY_TEACHER_SYSTEM
    assert from_api(legacy)['messages'] == row['messages']
    validate(legacy)
    legacy['teacher_prompt_version'] = TEACHER_PROMPT_VERSION
    with pytest.raises(ValueError, match='invalid_official_native_prefix'):
        from_api(legacy)
    legacy['teacher_prompt_version'] = 'unknown'
    with pytest.raises(ValueError, match='unknown_official_teacher_prompt_version'):
        from_api(legacy)


def test_profile_cannot_switch_transport_and_judgments_use_raw_facts(tmp_path):
    identity = dict(mode='official-read', system=system_prompt(True))
    store = CollectionStore(tmp_path / 'state.sqlite', identity)
    store.close()
    with pytest.raises(ValueError, match='teacher_protocol'):
        CollectionStore(tmp_path / 'state.sqlite', dict(identity, teacher_protocol='native'))
    row, _, _ = rollout()
    raw_only = dict(row)
    raw_only.pop('messages')
    assert trajectory_fingerprint(row) == trajectory_fingerprint(raw_only)


def test_native_tools_are_in_request_and_original_reasoning_is_returned(monkeypatch):
    from search_comp.experiments.trajectory_collection import TeacherClient
    captured = []
    import httpx

    def post(url, **kwargs):
        captured.append(json.loads(kwargs['content']))
        return httpx.Response(200, json=reply(content=FINAL))

    client = TeacherClient('https://api.deepseek.com', 'deepseek-flash', 'test-only', thinking='enabled',
                           effort='high', temperature=1, top_p=1, max_tokens=8192, timeout=10,
                           attempts=1, tools=api_tools(True))
    monkeypatch.setattr(client.http, 'post', post)
    try:
        client([dict(role='system', content=TEACHER_SYSTEM)], 100)
    finally:
        client.close()
    assert client.http.is_closed
    assert captured[0]['tools'] == api_tools(True)
    assert captured[0]['tool_choice'] == 'auto'
    assert captured[0]['max_tokens'] == 100


def test_native_archive_is_judged_measured_and_matched_on_resume(tmp_path, monkeypatch):
    from search_comp.data.collected import SOURCE
    from search_comp.experiments import trajectory_collection as tc
    from search_comp.experiments.runtime import write_json
    from search_comp.workflows import prepare_openseeker as preparation

    multiple = reply('search', {'query': 'France'})
    multiple['choices'][0]['message']['tool_calls'].extend(
        reply('search', {'query': 'Paris'}, call_id='call_2')['choices'][0]['message']['tool_calls'])
    row, _, _ = rollout([multiple, reply(content=FINAL)])
    identity = dict(source=SOURCE, mode='official-read', system=system_prompt(True), teacher_protocol='native')
    store = CollectionStore(tmp_path / 'state.sqlite', identity)
    try:
        store.add([dict(id='q1', query=row['question'], answer=row['answer'])])
        store.claim(row['question_id'])
        store.finish(row['question_id'], row)
        store.export(tmp_path)
        write_json(tmp_path / 'collection.json', identity)

        def judge(messages, endpoint=0):
            candidate = json.loads(messages[0]['content'].split('\n', 1)[1])['candidate_answer']
            return 'A' if candidate == 'Paris' else 'B'

        client = Mock(urls=['http://127.0.0.1:8010/v1'], side_effect=judge)
        monkeypatch.setattr('search_comp.evaluation.judging.ChatJudge', lambda *a, **k: client)
        monkeypatch.setattr(tc, 'configure', lambda environment: None)
        folder = tc.judge_collection(collection_dir=str(tmp_path), run_name='test',
                    urls=client.urls[0], model='local', workers=1, attempts=1, max_tokens=100,
                    timeout=1, enable_thinking=False, environment={})
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['complete'] and manifest['correct'] == 1
        verified = json.loads((folder / 'verified.jsonl').read_text())
        assert verified['api_messages'] == row['api_messages']
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(map(ord, text)))
        monkeypatch.setattr(preparation, 'TOKENIZERS', {'student': tokenizer}, raising=False)
        measured, facts, error = preparation.measure((SOURCE, 0, verified))
        assert error is None, error
        assert measured['lengths']['student']['assistant'] > 0
        assert facts['calls'] == 2
        assert store.sync_judgments(tmp_path) == 1
        assert store.judgment_counts()['correct'] == 1
        assert store.candidates(True) == []
    finally:
        store.close()

def test_parallel_native_search_preserves_order_and_document_cache():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2, timeout=5)

    class ConcurrentCorpus(Corpus):
        concurrent_search = True

        def search(self, query, topk):
            barrier.wait()
            return [dict(docid='130' if query == 'France' else '131', text=query)]

    batch = reply('search', {'query': 'France'})
    for call in [reply('search', {'query': 'Paris'}, call_id='second'),
                 reply('get_document', {'docid': '130'}, call_id='read')]:
        batch['choices'][0]['message']['tool_calls'].extend(call['choices'][0]['message']['tool_calls'])
    with ThreadPoolExecutor(2) as pool:
        row, _, tools = rollout([batch, reply(content=FINAL)], pool=pool, corpus=ConcurrentCorpus())
    assert row['status'] == 'completed', row
    assert [item['query'] for item in tools.trace] == ['France', 'Paris']
    assert [item['tool_call_id'] for item in row['tool_timings']] == ['call_1', 'second', 'read']
    assert [item['search_calls'] for item in row['tool_timings']] == [1, 1, 0]
    assert tools.timings['document_cache_hits'] == 1
    assert tools.retrieved == {'130', '131'} and tools.visited == {'130'}
    assert tools.counts == {'search': 2, 'get_document': 1}
    validate(row)


def test_append_only_history_size_serializes_each_message_once(monkeypatch):
    from search_comp.experiments.teacher_history import TeacherHistory
    history = TeacherHistory([dict(role='user', content='abc')])
    tail = [dict(role='assistant', content=None, tool_calls=[{'id': '1'}]),
            dict(role='tool', content=chr(0x4e2d) + chr(10))]
    expected = sum(len(json.dumps(m, ensure_ascii=False)) for m in history + tail)
    dumps = Mock(wraps=json.dumps)
    monkeypatch.setattr(json, 'dumps', dumps)
    history.character_count()
    history.extend(tail)
    assert history.character_count() == history.character_count() == expected
    assert dumps.call_count == len(history)

def test_incremental_wire_encoding_is_byte_identical(monkeypatch):
    from search_comp.experiments import teacher_history as th
    history = th.TeacherHistory([])
    encoder = Mock(wraps=th.compact)
    monkeypatch.setattr(th, 'compact', encoder)
    for budget, msg in enumerate([dict(role='system', content=TEACHER_SYSTEM),
                                  reply('search', {'query': 'a"b'})['choices'][0]['message'],
                                  dict(role='tool', content=chr(0x4e2d) + chr(10))], 1):
        history.append(msg)
        options = dict(max_tokens=budget, model='fixture', tools=api_tools(True), stream=False)
        expected = json.dumps(dict(options, messages=history), sort_keys=True,
                              separators=(',', ':'), ensure_ascii=False).encode()
        assert history.payload(options) == expected
    assert [call.args[0] for call in encoder.call_args_list if isinstance(call.args[0], dict)] == history


def test_parallel_budget_rejects_before_launch_and_errors_keep_only_ordered_prefix():
    from concurrent.futures import ThreadPoolExecutor

    class Broken(Corpus):
        concurrent_search = True

        def search(self, query, topk):
            if query == 'missing':
                raise ValueError('missing')
            return super().search(query, topk)

    batch = reply('search', {'query': 'missing'})
    batch['choices'][0]['message']['tool_calls'].extend(
        reply('search', {'query': 'Paris'}, call_id='second')['choices'][0]['message']['tool_calls'])
    unused = Mock()
    row, _, tools = rollout([batch], pool=unused, corpus=Broken(), max_calls=1)
    assert row['error'] == 'tool_budget' and not tools.counts
    unused.submit.assert_not_called()
    with ThreadPoolExecutor(2) as pool:
        row, _, tools = rollout([batch], pool=pool, corpus=Broken())
    assert row['status'] == 'failed'
    assert not tools.retrieved and not tools.trace and not row['tool_executions']
    assert tools.counts == {'search': 1}
    assert [t['tool_call_id'] for t in row['tool_timings']] == ['call_1']


def test_independent_document_reads_overlap_and_repeated_read_uses_cache():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    class Documents(Corpus):
        concurrent_search = True
        barrier = Barrier(2, timeout=5)

        def get(self, docid):
            self.barrier.wait()
            return dict(docid=docid, text=docid)

    batch = reply('get_document', {'docid': '130'})
    for i, docid in enumerate(['131', '130']):
        batch['choices'][0]['message']['tool_calls'].extend(
            reply('get_document', {'docid': docid}, call_id=str(i))['choices'][0]['message']['tool_calls'])
    with ThreadPoolExecutor(2) as pool:
        row, _, tools = rollout([batch, reply(content=FINAL)], pool=pool, corpus=Documents())
    assert [json.loads(item['result'])['docid'] for item in row['tool_executions']] == ['130', '131', '130']
    assert tools.visited == {'130', '131'}
    assert tools.timings['document_cache_hits'] == 1
