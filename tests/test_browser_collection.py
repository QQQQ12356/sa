"""Real cursor browser rollouts with a deterministic teacher; no API or Java required."""
from contextlib import ExitStack, closing
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from search_comp.data.collected import normalize_collected
from search_comp.data.openseeker import encode, parse_calls, validate
from search_comp.evaluation.qwen_native_browser import system_prompt
from search_comp.experiments import trajectory_collection as tc
from search_comp.experiments.runtime import ROOT
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.experiments.trajectory_entry import BROWSER_COLLECT_SCHEMA
from search_comp.offline.native_browser import NativeBrowser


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


def teacher():
    return Mock(side_effect=[reply(action('browser.search', query='France')),
                             reply(action('browser.open', id=0, cursor=0)),
                             reply(action('browser.find', pattern='capital', cursor=1)),
                             reply('Exact Answer: Paris')])


def test_search_open_find_rollout_and_training_encoding():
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
    assert 'Check evidence.' in row['messages'][2]['content']
    assert row['api_messages'][2]['reasoning_content'] == 'Check evidence.'
    assert '<think>' not in row['api_messages'][2]['content']
    validate(row)
    normalize_collected(dict(row, correctness='Correct', judge_score=1))
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text.encode()))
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
        model = Mock(side_effect=[reply('I should search for evidence.'),
                                 reply(action('browser.search', query='a') + action('browser.search', query='b'))])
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
        return [reply(action('browser.search', query='France')),
                reply(action('browser.open', id=0, cursor=0)),
                reply(action('browser.find', pattern='capital', cursor=1)),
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
    assert saved['system'].startswith(system_prompt('2026-12-01'))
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
