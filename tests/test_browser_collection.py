"""Real cursor browser rollouts with a deterministic teacher; no API or Java required."""
from contextlib import ExitStack, closing
import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from search_comp.data.collected import normalize_collected
from search_comp.data.openseeker import encode, parse_calls, validate
from search_comp.evaluation.qwen_native_browser import system_prompt
from search_comp.experiments import trajectory_collection as tc
from search_comp.experiments.browser_teacher import api_tools
from search_comp.data.qwen_native import VERSION as NATIVE_VERSION
from search_comp.experiments.runtime import ROOT
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.experiments.trajectory_entry import BROWSER_COLLECT_SCHEMA
from search_comp.offline.native_browser import NativeBrowser, TOOLS


class Corpus:
    document = dict(docid='d1', title='France', text='Paris is the capital of France.',
                    source_url='https://corpus.example/france')

    def search(self, query, topn):
        return [self.document]

    def get_url(self, url):
        assert url == self.document['source_url']
        return self.document


def reply(content):
    return dict(choices=[dict(message=dict(content=content, reasoning_content='Check evidence.'),
                              finish_reason='stop')], usage=dict(completion_tokens=10))


def action(name, **arguments):
    return '<tool_call>' + json.dumps(dict(name=name, arguments=arguments)) + '</tool_call>'


def api_action(name, **arguments):
    value = reply(None)
    value['choices'][0].update(finish_reason='tool_calls')
    value['choices'][0]['message']['tool_calls'] = [dict(
        id='call_' + name, type='function',
        function=dict(name=name.replace('.', '_'), arguments=json.dumps(arguments)))]
    return value


def teacher():
    return Mock(side_effect=[api_action('browser.search', query='France'),
                             api_action('browser.open', id=0, cursor=0),
                             api_action('browser.find', pattern='capital', cursor=1),
                             reply('Exact Answer: Paris')])


def test_search_open_find_rollout_and_training_encoding(tmp_path):
    corpus = Corpus()
    model = teacher()
    args = SimpleNamespace(prompt_profile='qwen-native', collection_mode='qwen-native')
    with closing(NativeBrowser(corpus, corpus, lambda query, text: text)) as browser:
        row = tc.collect_one(dict(id='q1', query='Capital of France?', answer='Paris'),
                             system_prompt('2026-12-01'), args, model, browser,
                             max_turns=4, max_total_tokens=100, max_history_chars=100000)
    assert row['status'] == 'completed'
    assert row['prediction'] == 'Paris'
    assert row['call_protocol'] == 'qwen-native'
    assert row['retrieved_docids'] == row['visited_docids'] == ['d1']
    assert row['tool_call_counts'] == {'browser.search': 1, 'browser.open': 1, 'browser.find': 1}
    observations = [m['content'] for m in row['messages'][3::2]]
    assert '[0] France' in observations[0]
    assert '[1] France' in observations[1] and 'L0: Paris' in observations[1]
    assert '[2] Find results' in observations[2]
    assert row['messages'][2]['reasoning_content'] == 'Check evidence.'
    assert row['api_messages'][2]['reasoning_content'] == 'Check evidence.'
    assert row['api_messages'][2]['content'] is None
    assert row['api_messages'][2]['tool_calls'][0]['function']['name'] == 'browser_search'
    assert row['api_messages'][3]['role'] == 'tool'
    assert row['api_messages'][3]['tool_call_id'] == row['api_messages'][2]['tool_calls'][0]['id']
    assert row['api_messages'][0]['content'] == system_prompt('2026-12-01')
    assert row['messages'][0]['content'] == system_prompt('2026-12-01')
    assert row['protocol'] == NATIVE_VERSION
    with tc.collection_lock(tmp_path):
        store = tc.CollectionStore(tmp_path / 'state.sqlite', dict(mode='qwen-native'))
        try:
            store.add([dict(id='q1', query=row['question'], answer=row['answer'])])
            store.claim(row['question_id'])
            store.finish(row['question_id'], row, directory=tmp_path)
            saved = json.loads((tmp_path / 'trajectories.jsonl').read_text(encoding='utf-8'))
            assert saved['protocol'] == NATIVE_VERSION
            assert saved['api_messages'] == row['api_messages']
            validate(saved)
        finally:
            store.close()
    validate(row)
    normalize_collected(dict(row, correctness='Correct', judge_score=1))
    from test_qwen_native_data import NativeTokenizer
    tokenizer = NativeTokenizer()
    sample = encode(row['messages'], tokenizer, call_protocol='qwen-native')
    assert sample['n_searches'] == 3
    assert len(sample['regions']) == 3
    assert all(all(label == -100 for label in sample['labels'][start:end])
               for start, end in sample['regions'])


def test_native_function_syntax_and_incomplete_call_rejection():
    call = '<tool_call><function=browser.find><parameter=pattern>Paris</parameter></function></tool_call>'
    assert parse_calls(call, 'qwen-native') == [dict(name='browser.find', arguments=dict(pattern='Paris'))]
    with pytest.raises(ValueError, match='incomplete tool call'):
        parse_calls('<tool_call>{"name":"browser.search"}', 'qwen-native')


def test_native_budget_rejects_whole_batch_and_reasoning_is_not_an_answer():
    corpus = Corpus()
    args = SimpleNamespace(prompt_profile='qwen-native', collection_mode='qwen-native')
    with closing(NativeBrowser(corpus, corpus, lambda query, text: text, max_calls=1)) as browser:
        batch = api_action('browser.search', query='a')
        second = api_action('browser.open', id='https://corpus.example/france')
        batch['choices'][0]['message']['tool_calls'] += second['choices'][0]['message']['tool_calls']
        model = Mock(side_effect=[reply('I should search for evidence.'), batch])
        row = tc.collect_one(dict(id='q', query='Capital?', answer='Paris'), 'system', args, model, browser,
                             max_turns=3, max_total_tokens=100, max_history_chars=10000)
    assert row['status'] == 'failed' and row['error'] == 'tool_budget'
    assert model.call_count == 2
    assert row['tool_call_counts'] == {}


@pytest.mark.parametrize('retriever', ['bm25', 'qwen3-embedding-8b'])
def test_browser_launcher_and_resumable_collection(tmp_path, retriever):
    from search_comp.workflows import offline_benchmark as backend

    launcher = ROOT / 'scripts/data/sh/41_collect_browsecomp_plus_browser.sh'
    settings = launcher_defaults(launcher, BROWSER_COLLECT_SCHEMA)
    assert settings['TEACHER_MODEL'] == 'deepseek-flash'
    assert settings['TOPK'] == 15 and settings['TOOL_COUNT'] == 4096
    assert b'\r' not in launcher.read_bytes()
    options = {key.lower(): value for key, value in settings.items()}
    options.update(mode='qwen-native', profile='test', benchmark_dir=str(tmp_path), target_count=2,
                   workers=2, prompt_date='2026-12-01', prompt_data=None, tokenizer_path=None,
                   snippet_tokenizer_path=None, snippet_tokens=512, read_tokens=4096,
                   retriever=retriever, vector_index_dir=str(tmp_path / 'vectors'),
                   embedding_model_path=str(tmp_path / 'embedding'))
    corpus = Corpus()
    browsers = []

    def browser(*args, **kwargs):
        value = NativeBrowser(*args, **kwargs)
        browsers.append(value)
        return value

    def model(messages, budget):
        turns = sum(m['role'] == 'assistant' for m in messages)
        return [api_action('browser.search', query='France'),
                api_action('browser.open', id=0, cursor=0),
                api_action('browser.find', pattern='capital', cursor=1),
                reply('Exact Answer: Paris')][turns]

    model.options = dict(model='deepseek-flash')
    rows = [dict(id=str(i), query=f'Capital question {i}?', answer='Paris') for i in range(2)]
    with ExitStack() as stack:
        stack.enter_context(patch.object(tc, 'ROOT', tmp_path))
        stack.enter_context(patch.object(tc, 'configure'))
        stack.enter_context(patch.object(tc, 'TeacherClient', return_value=model))
        for name, value in dict(prepared_questions=(rows, {}), verify_index={},
                                open_documents=corpus, open_retrieval=corpus).items():
            stack.enter_context(patch.object(backend, name, return_value=value))
        load_tokenizer = stack.enter_context(patch.object(backend, 'load_snippet_tokenizer'))
        stack.enter_context(patch('search_comp.offline.native_browser.load_highlighter',
                                  return_value=lambda query, text: text))
        stack.enter_context(patch('search_comp.offline.native_browser.NativeBrowser', side_effect=browser))
        directory = tc.collect(**options)
        options['prompt_date'] = None
        tc.collect(**options)
        options['prompt_date'] = '2026-12-02'
        with pytest.raises(ValueError, match='incompatible'):
            tc.collect(**options)
        load_tokenizer.assert_not_called()
    saved = json.loads((directory / 'collection.json').read_text(encoding='utf-8'))
    assert saved['prompt_date'] == '2026-12-01'
    assert saved['retriever'] == retriever
    assert saved['system'] == system_prompt('2026-12-01')
    assert {t['function']['name'] for t in saved['browser_tools']} == {
        'browser.search', 'browser.open', 'browser.find'}
    assert len(browsers) == 2 and browsers[0] is not browsers[1]
    assert all(len(value.pages) == 3 and value.executor._shutdown for value in browsers)
    results = [json.loads(line) for line in (directory / 'trajectories.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(results) == 2 and all(row['status'] == 'completed' for row in results)
    assert json.loads((directory / 'summary.json').read_text())['usage_this_run']['requests'] == 0


def test_answer_inside_unclosed_think_is_not_completed():
    args = SimpleNamespace(prompt_profile='qwen-native', collection_mode='qwen-native')
    row = tc.collect_one(dict(id='q', query='Capital?', answer='Paris'), 'system', args,
                         Mock(return_value=reply('<think>\nExact Answer: Paris')),
                         Mock(retrieved=set(), visited=set(), counts={}, trace=[]),
                         max_turns=1, max_total_tokens=100, max_history_chars=10000)
    assert row['status'] == 'failed' and row['error'] == 'turn_limit'


@pytest.mark.parametrize('extra', [dict(retriever='unknown'), dict(retriever='qwen3-embedding-8b')])
def test_invalid_retrieval_configuration_fails_before_teacher_request(extra):
    settings = launcher_defaults(ROOT / 'scripts/data/sh/41_collect_browsecomp_plus_browser.sh',
                                 BROWSER_COLLECT_SCHEMA)
    options = {key.lower(): value for key, value in settings.items()}
    options.update(mode='qwen-native', prompt_data=None, tokenizer_path=None,
                   snippet_tokenizer_path=None, snippet_tokens=512, read_tokens=4096, **extra)
    with patch.object(tc, 'configure'), patch.object(tc, 'TeacherClient') as client:
        with pytest.raises(ValueError):
            tc.collect(**options)
        client.assert_not_called()


def test_native_requests_keep_tools_and_exact_history_prefixes_on_retries():
    """Inspect actual HTTP bodies, including reasoning, call IDs and parallel results."""
    schemas = api_tools()
    for native, transport in zip(TOOLS, schemas):
        assert transport['function']['name'] == native['function']['name'].replace('.', '_')
        assert transport['function']['parameters'] == native['function']['parameters']
    assert TOOLS[0]['function']['name'] == 'browser.search'
    batch = api_action('browser.search', query='France')
    batch['choices'][0]['message']['tool_calls'] += api_action(
        'browser.open', id=Corpus.document['source_url'])['choices'][0]['message']['tool_calls']
    responses = [reply('I will check the evidence.'), batch, reply('Exact Answer: Paris')]
    bodies, failed = [], False

    def send(request, **kwargs):
        nonlocal failed
        bodies.append(request.data)
        if not failed:
            failed = True
            raise tc.urllib.error.HTTPError('url', 503, 'retry', {}, None)
        value = copy.deepcopy(responses.pop(0))
        value['usage'].update(prompt_tokens=100, prompt_cache_hit_tokens=80, prompt_cache_miss_tokens=20)
        result = Mock()
        result.__enter__ = Mock(return_value=result)
        result.__exit__ = Mock(return_value=False)
        result.read.return_value = json.dumps(value).encode()
        return result

    client = tc.TeacherClient('https://api.deepseek.com', 'deepseek-flash', 'test-key',
        thinking='enabled', effort='high', temperature=1., top_p=1., max_tokens=100,
        timeout=1, attempts=2, tools=schemas)
    args = SimpleNamespace(prompt_profile='qwen-native', collection_mode='qwen-native')
    corpus = Corpus()
    with closing(NativeBrowser(corpus, corpus, lambda query, text: text)) as browser, \
            patch('urllib.request.urlopen', side_effect=send), patch.object(tc.time, 'sleep'):
        row = tc.collect_one(dict(id='q', query='Capital?', answer='SECRET_GOLD'),
            system_prompt('2026-12-01'), args, client, browser,
            max_turns=3, max_total_tokens=100, max_history_chars=100000)
    assert row['status'] == 'completed'
    assert bodies[0] == bodies[1]
    requests = [json.loads(body) for body in bodies[1:]]
    for request in requests:
        assert request['tools'] == schemas
        assert request['tool_choice'] == 'auto'
        assert request['messages'][0]['content'] == system_prompt('2026-12-01')
        assert 'SECRET_GOLD' not in json.dumps(request)
    for before, after in zip(requests, requests[1:]):
        assert after['messages'][:len(before['messages'])] == before['messages']
    assert requests[2]['messages'][2]['reasoning_content'] == 'Check evidence.'
    assert requests[2]['messages'][3]['tool_calls'] == batch['choices'][0]['message']['tool_calls']
    assert [m['tool_call_id'] for m in requests[2]['messages'] if m['role'] == 'tool'] == [
        call['id'] for call in batch['choices'][0]['message']['tool_calls']]
    assert row['usage']['cache_hit_rate'] == 0.8
    assert row['usage']['requests'] == 3


@pytest.mark.parametrize('content,error', [
    ('<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name="browser.search">', 'expected_native_browser_calls'),
    (action('browser.search', query='France'), 'expected_native_browser_calls'),
    ('Exact Answer: Paris', 'missing_browser_evidence'),
])
def test_unexecuted_calls_and_answers_without_evidence_fail(content, error):
    args = SimpleNamespace(prompt_profile='qwen-native', collection_mode='qwen-native')
    corpus = Corpus()
    with closing(NativeBrowser(corpus, corpus, lambda query, text: text)) as browser:
        model = Mock(return_value=reply(content))
        row = tc.collect_one(dict(id='q', query='Capital?', answer='Paris'), 'system', args, model, browser,
                             max_turns=4, max_total_tokens=100, max_history_chars=10000)
    assert row['status'] == 'failed' and row['error'] == error
    assert model.call_count == 1
    assert row['retrieved_docids'] == [] and row['tool_call_counts'] == {}


@pytest.mark.parametrize('change,error', [
    (dict(name='unknown_tool'), 'unknown_browser_tool'),
    (dict(arguments='broken JSON'), 'invalid_browser_arguments'),
    (dict(arguments='[]'), 'invalid_browser_arguments'),
])
def test_invalid_native_calls_never_execute(change, error):
    value = api_action('browser.search', query='France')
    value['choices'][0]['message']['tool_calls'][0]['function'].update(change)
    args = SimpleNamespace(prompt_profile='qwen-native', collection_mode='qwen-native')
    browser = Mock(retrieved=set(), visited=set(), counts={}, trace=[])
    row = tc.collect_one(dict(id='q', query='Capital?', answer='Paris'), 'system', args,
                         Mock(return_value=value), browser,
                         max_turns=1, max_total_tokens=100, max_history_chars=10000)
    assert row['status'] == 'failed' and row['error'] == error
    browser.execute.assert_not_called()


def test_legacy_dsml_and_empty_browser_trajectories_cannot_train():
    from search_comp.data.collected import SOURCE
    from search_comp.data.openseeker import VERSION, question_key

    row = dict(source=SOURCE, protocol=VERSION, call_protocol='qwen-native', status='completed',
               question='Capital?', question_id=question_key('Capital?'), answer='Paris',
               correctness='Correct', judge_score=1, retrieved_docids=[], tool_call_counts={},
               messages=[dict(role='system', content='system'), dict(role='user', content='Capital?'),
                         dict(role='assistant', content='Exact Answer: Paris')])
    with pytest.raises(ValueError, match='missing_browser_evidence'):
        normalize_collected(row)
    row['messages'].insert(2, dict(role='assistant', content='<｜｜DSML｜｜ calls>...'))
    with pytest.raises(ValueError, match='unsupported_tool_protocol'):
        normalize_collected(row)


def test_reused_call_ids_fail_before_second_execution():
    corpus = Corpus()
    args = SimpleNamespace(prompt_profile='qwen-native', collection_mode='qwen-native')
    with closing(NativeBrowser(corpus, corpus, lambda query, text: text)) as browser:
        model = Mock(return_value=api_action('browser.search', query='France'))
        row = tc.collect_one(dict(id='q', query='Capital?', answer='Paris'), 'system', args, model, browser,
                             max_turns=3, max_total_tokens=100, max_history_chars=10000)
    assert row['status'] == 'failed' and row['error'] == 'duplicate_browser_call_id'
    assert row['tool_call_counts'] == {'browser.search': 1}


def test_only_failed_tools_do_not_count_as_evidence():
    corpus = Corpus()
    args = SimpleNamespace(prompt_profile='qwen-native', collection_mode='qwen-native')
    with closing(NativeBrowser(corpus, corpus, lambda query, text: text)) as browser:
        model = Mock(side_effect=[api_action('browser.find', pattern='Paris', cursor=99),
                                  reply('Exact Answer: Paris')])
        row = tc.collect_one(dict(id='q', query='Capital?', answer='Paris'), 'system', args, model, browser,
                             max_turns=2, max_total_tokens=100, max_history_chars=10000)
    assert row['status'] == 'failed' and row['error'] == 'missing_browser_evidence'
    assert row['api_messages'][3]['role'] == 'tool'
    assert row['api_messages'][3]['content'].startswith('Error')


def test_teacher_sees_the_same_long_observation_policy_as_student():
    args = SimpleNamespace(prompt_profile='qwen-native', collection_mode='qwen-native')
    browser = Mock(retrieved={'d1'}, visited=set(), counts={'browser.search': 1}, trace=[], max_calls=10)
    browser.execute.return_value = [('e' * 15000, True)]
    snapshots, responses = [], iter([api_action('browser.search', query='France'), reply('Exact Answer: Paris')])

    def model(messages, budget):
        snapshots.append(copy.deepcopy(messages))
        return next(responses)

    row = tc.collect_one(dict(id='q', query='Capital?', answer='Paris'), system_prompt('2026-12-02'),
                         args, model, browser, max_turns=2, max_total_tokens=100, max_history_chars=100000)
    assert row['status'] == 'completed'
    assert len(row['messages'][3]['content']) == 15000
    from search_comp.evaluation.qwen_native_browser import context_messages
    assert snapshots[1][3] == context_messages([row['messages'][3]])[0]
    assert snapshots[1][:len(snapshots[0])] == snapshots[0]


def test_judge_rejects_legacy_browser_rows_before_calling_model(tmp_path):
    from search_comp.data.collected import SOURCE
    from search_comp.data.openseeker import VERSION, question_key

    row = dict(source=SOURCE, protocol=VERSION, call_protocol='qwen-native', status='completed',
               question_id=question_key('Capital?'), answer='Paris',
               messages=[dict(role='system', content='system'), dict(role='user', content='Capital?'),
                         dict(role='assistant', content='Exact Answer: Paris')])
    (tmp_path / 'collection.json').write_text(json.dumps(dict(source=SOURCE)), encoding='utf-8')
    (tmp_path / 'trajectories.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    with patch.object(tc, 'configure'), patch('search_comp.evaluation.judging.ChatJudge') as client:
        with pytest.raises(ValueError, match='v3 API tools archive'):
            tc.judge_collection(collection_dir=tmp_path, run_name='check', urls='http://127.0.0.1:8010/v1',
                                model='judge', workers=1, attempts=1, max_tokens=100, timeout=1,
                                enable_thinking=False, environment={})
        client.assert_not_called()
