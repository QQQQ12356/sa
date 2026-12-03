"""All teacher modes share ranker selection, provenance and resume rules."""
from contextlib import ExitStack
import copy
import json
from unittest.mock import Mock, patch

import pytest

from search_comp.evaluation.qwen_native_browser import system_prompt
from search_comp.experiments import trajectory_collection as tc
from search_comp.experiments.collection_store import CollectionStore
from search_comp.experiments.runtime import ROOT
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.experiments.trajectory_entry import BROWSER_COLLECT_SCHEMA, COLLECT_SCHEMA, OFFICIAL_COLLECT_SCHEMA


LAUNCHERS = {
    'original': '34_collect_browsecomp_plus_original',
    'original-read': '35_collect_browsecomp_plus_original_read',
    'official': '36_collect_browsecomp_plus_official',
    'official-read': '37_collect_browsecomp_plus_official_read',
    'openseeker': '38_collect_browsecomp_plus_openseeker',
    'qwen-native': '41_collect_browsecomp_plus_browser',
}


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


class Ranker:
    document = dict(docid='d1', title='France', text='Paris is the capital of France.',
                    raw_text='Paris is the capital of France.', sentences=[], url='local://d1',
                    source_url='https://corpus.example/france')

    def search(self, query, topk):
        return [self.document]

    def search_with_scores(self, query, topk):
        return [dict(self.document, score=1.)]

    def get(self, docid):
        assert docid == 'd1'
        return self.document

    def close(self):
        pass


def settings(mode):
    schema = BROWSER_COLLECT_SCHEMA if mode == 'qwen-native' else COLLECT_SCHEMA
    if mode.startswith('official'):
        schema = OFFICIAL_COLLECT_SCHEMA
    launcher = ROOT / 'scripts/data/sh' / (LAUNCHERS[mode] + '.sh')
    values = launcher_defaults(launcher, schema)
    assert values['RETRIEVER'] == 'bm25'
    assert values['VECTOR_INDEX_DIR'] is None
    assert values['EMBEDDING_MODEL_PATH'] is None
    assert values['EMBEDDING_DEVICE'] == 'cuda:0'
    assert values['VERIFY_INDEX'] is True
    assert b'\r' not in launcher.read_bytes()
    return {key.lower(): value for key, value in values.items()}


@pytest.mark.parametrize('mode', LAUNCHERS)
@pytest.mark.parametrize('retriever', ['bm25', 'qwen3-embedding-8b'])
def test_all_launchers_route_search_and_archive_retrieval(tmp_path, mode, retriever):
    from search_comp.workflows import offline_benchmark as backend

    options = settings(mode)
    prompt = tmp_path / 'prompt.jsonl'
    prompt.write_text('{}\n', encoding='utf-8')
    native = mode == 'qwen-native'
    options.update(mode=mode, profile='test', benchmark_dir=str(tmp_path), target_count=1, workers=1,
                   prompt_data=str(prompt) if mode.startswith('original') else None,
                   tokenizer_path=str(tmp_path), snippet_tokenizer_path=str(tmp_path),
                   snippet_tokens=512, read_tokens=4096,
                   retriever=retriever, vector_index_dir=str(tmp_path / 'vectors') if retriever != 'bm25' else None,
                   embedding_model_path=str(tmp_path / 'encoder') if retriever != 'bm25' else None,
                   embedding_device='cpu', verify_index=False)
    if native:
        options['prompt_date'] = '2026-12-02'
    requests = []

    def teacher(messages, budget):
        requests.append(copy.deepcopy(messages))
        content = 'Explanation: corpus.\nExact Answer: Paris\nConfidence: 99%'
        message = dict(content=content, reasoning_content='Check the corpus.')
        finish = 'stop'
        if len(requests) == 1:
            if native:
                message.update(content='', tool_calls=[dict(id='c1', type='function', function=dict(
                    name='browser_search', arguments=json.dumps(dict(query='France'))))])
                finish = 'tool_calls'
            elif mode.startswith('official'):
                message.update(content=None, tool_calls=[dict(id='c1', type='function', function=dict(
                    name='search', arguments=json.dumps(dict(query='France'))))])
                finish = 'tool_calls'
            else:
                query = ['France'] if mode == 'openseeker' else 'France'
                message['content'] = '<tool_call>' + json.dumps(dict(
                    name='search', arguments=dict(query=query))) + '</tool_call>'
                if mode == 'openseeker':
                    message['content'] = '<tool_calls_begin>' + message['content'] + '</tool_calls_end>'
        return dict(choices=[dict(message=message, finish_reason=finish)], usage=dict(completion_tokens=10))

    teacher.options = dict(model='fixture')
    ranker = Ranker()
    metadata = dict(retriever=retriever, ranking={'files': {'segments': 'hash'}} if retriever == 'bm25'
                    else 'faiss-index-flat-ip')
    if retriever != 'bm25':
        metadata['vector_index'] = dict(model={'commit': 'encoder'}, files={'vectors.npy': 'hash'})
    with ExitStack() as stack:
        stack.enter_context(patch.object(tc, 'ROOT', tmp_path))
        stack.enter_context(patch.object(tc, 'configure'))
        stack.enter_context(patch.object(tc, 'TeacherClient', return_value=teacher))
        verify = stack.enter_context(patch.object(backend, 'verify_index', return_value=metadata))
        stack.enter_context(patch.object(backend, 'prepared_questions', return_value=(
            [dict(id='q1', query='Capital of France?', answer='Paris')], {})))
        from search_comp.data.browsecomp_plus_official import system_prompt as official_system
        prompt = (system_prompt('2026-12-02') if native else
                  official_system(mode.endswith('-read')) if mode.startswith('official') else 'fixed system')
        stack.enter_context(patch.object(backend, 'agent_prompt', return_value=(prompt, 'fixture')))
        stack.enter_context(patch.object(backend, 'load_snippet_tokenizer', return_value=Tokenizer()))
        stack.enter_context(patch.object(backend, 'open_documents', return_value=ranker))
        dense = stack.enter_context(patch.object(backend, 'DenseIndex', return_value=ranker))
        bm25 = stack.enter_context(patch.object(backend, 'LuceneIndex', return_value=ranker))
        stack.enter_context(patch('search_comp.offline.native_browser.load_highlighter',
                                  return_value=lambda query, text: text))
        directory = tc.collect(**options)
        args = verify.call_args.args[0]
        assert args.retriever == retriever and args.embedding_device == 'cpu'
        assert args.verify_index is False
        if retriever == 'bm25':
            bm25.assert_called_once()
            dense.assert_not_called()
        else:
            dense.assert_called_once_with(ranker, tmp_path / 'vectors', tmp_path / 'encoder',
                                          'cpu', metadata['vector_index'])
            bm25.assert_not_called()
        # A second run reuses the completed question without another teacher call.
        tc.collect(**options)
    assert len(requests) == 2
    record = json.loads((directory / 'trajectories.jsonl').read_text(encoding='utf-8'))
    assert record['status'] == 'completed'
    assert record['retrieved_docids'] == ['d1']
    identity = json.loads((directory / 'collection.json').read_text(encoding='utf-8'))
    assert identity['retriever'] == retriever and identity['index'] == metadata
    assert identity['embedding_device'] == 'cpu' and identity['verify_index'] is False
    if mode in {'official', 'official-read'}:
        from search_comp.data.official_native import TEACHER_SYSTEM, api_tools

        assert identity['teacher_protocol'] == 'native'
        assert identity['native_teacher'] == dict(system=TEACHER_SYSTEM, tools=api_tools(mode.endswith('-read')))
        assert record['api_messages'][0]['content'] == TEACHER_SYSTEM
        assert record['messages'][1] == record['api_messages'][1]
    else:
        assert 'tool_boundary_rules' not in identity
    jobs = list((directory / 'jobs').glob('*/job.json'))
    assert len(jobs) == 2
    assert all(json.loads(job.read_text(encoding='utf-8'))['settings']['retriever'] == retriever for job in jobs)


@pytest.mark.parametrize('mode', LAUNCHERS)
@pytest.mark.parametrize('extra', [dict(retriever='invalid'), dict(retriever='qwen3-embedding-8b'),
                                  dict(retriever='qwen3-embedding-8b', vector_index_dir='vectors')])
def test_bad_retrieval_settings_fail_before_teacher(mode, extra):
    options = settings(mode)
    options.update(mode=mode, **extra)
    if mode == 'qwen-native':
        options.update(prompt_data=None, tokenizer_path=None, snippet_tokenizer_path=None,
                       snippet_tokens=512, read_tokens=4096)
    with patch.object(tc, 'configure'), patch.object(tc, 'TeacherClient') as teacher:
        with pytest.raises(ValueError, match='RETRIEVER|VECTOR_INDEX_DIR'):
            tc.collect(**options)
        teacher.assert_not_called()


def test_legacy_bm25_resume_and_ranker_changes_require_new_profile(tmp_path):
    identity = dict(source='fixture', mode='official-read', system='same', index={})
    filename = tmp_path / 'state.sqlite'
    store = CollectionStore(filename, identity)
    store.add([dict(id='q1', query='Capital?', answer='Paris')])
    key, _ = store.candidates(False)[0]
    store.claim(key)
    store.finish(key, dict(status='completed'))
    store.close()
    upgraded = dict(identity, retriever='bm25', vector_index_dir=None, embedding_model_path=None,
                    embedding_device='cpu', verify_index=True)
    store = CollectionStore(filename, upgraded)
    assert store.count() == 1 and not store.candidates(True)
    store.close()
    with pytest.raises(ValueError, match='retrieval.*new PROFILE'):
        CollectionStore(filename, dict(upgraded, retriever='qwen3-embedding-8b'))
    # Rejected changes must not replace the stored identity or completed rows.
    store = CollectionStore(filename, upgraded)
    assert store.count() == 1
    store.close()


@pytest.mark.parametrize('retriever,field', [('bm25', 'ranking'), ('qwen3-embedding-8b', 'vector_index')])
def test_replaced_ranker_provenance_is_rejected_even_at_same_path(tmp_path, retriever, field):
    identity = dict(source='fixture', mode='official-read', system='same', retriever=retriever,
                    index={field: {'files': {'index': 'old-hash'}}})
    filename = tmp_path / 'state.sqlite'
    CollectionStore(filename, identity).close()
    changed = dict(identity, index={field: {'files': {'index': 'new-hash'}}})
    with pytest.raises(ValueError, match='retrieval'):
        CollectionStore(filename, changed)


def test_legacy_dense_backend_is_inferred_from_index_metadata(tmp_path):
    identity = dict(source='fixture', mode='original-read', system='same', index=dict(
        retriever='qwen3-embedding-8b', vector_index={'model': {'revision': 'same'}}))
    filename = tmp_path / 'state.sqlite'
    CollectionStore(filename, identity).close()
    upgraded = dict(identity, retriever='qwen3-embedding-8b', embedding_device='cpu', verify_index=True)
    CollectionStore(filename, upgraded).close()
    CollectionStore(filename, dict(upgraded, embedding_device='cuda:0', verify_index=False)).close()
    with pytest.raises(ValueError, match='retrieval'):
        CollectionStore(filename, dict(upgraded, retriever='bm25'))
