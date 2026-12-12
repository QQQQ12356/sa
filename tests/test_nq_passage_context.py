"""NQ retrieves original passages and reads bounded, provenance-backed windows."""
import json
import sqlite3
from types import SimpleNamespace

import pytest

from search_comp.data.collected import validate_training_evidence
from search_comp.offline.assets import digest, dump
from search_comp.offline.index import LocalIndex, build_index
from search_comp.offline.passage_context import POLICY, visible_passages
from search_comp.offline.qa import wiki18_documents
from search_comp.offline.tools import OfficialLocalTools
from search_comp.workflows import offline_benchmark as backend


def environment(tmp_path, *, expanded=True):
    raw = tmp_path / 'wiki.jsonl'
    # Arbitrary text makes it easy to see accidental boundary crossing. Title
    # repeats later, and quote trimming makes two different raw titles identical.
    rows = [(10, 'Neighbor', 'outside before'), (11, 'Article', 'before'),
            (12, 'Article', 'target evidence'), (13, 'Article', 'after'),
            (14, 'Other', 'outside after'), (15, 'Article', 'separate run'),
            (17, 'Article', 'gap'), (18, '"Article"', 'different raw title')]
    raw.write_text(''.join(json.dumps(dict(id=str(i), contents=f'{title}\n{text}')) + '\n'
                           for i, title, text in rows), encoding='utf-8')
    documents = list(wiki18_documents(raw, reading_context=expanded))
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    corpus = prepared / 'corpus.jsonl'
    corpus.write_text(''.join(json.dumps(d) + '\n' for d in documents), encoding='utf-8')
    manifest = dict(benchmark='nq', canonical_corpus=True, corpus_source='wiki18_100w',
                    documents=len(documents), corpus_sha256=digest(corpus))
    if expanded:
        manifest['reading_context'] = dict(POLICY)
    dump(prepared / 'manifest.json', manifest)
    build_index(tmp_path)
    return documents, manifest


def tools(index):
    tokenizer = SimpleNamespace(encode=lambda text, **kw: text.split())
    return OfficialLocalTools(index, None, snippet_tokenizer=tokenizer)


def test_window_preserves_search_and_stops_at_article_boundaries(tmp_path):
    documents, _ = environment(tmp_path)
    assert [d['id'] for d in documents] == ['10', '11', '12', '13', '14', '15', '17', '18']
    with LocalIndex(tmp_path / 'index.sqlite') as index:
        agent = tools(index)
        assert agent.search('target') == [dict(docid='12', score=index.search_with_scores('target')[0]['score'],
                                              snippet='target evidence')]
        result = agent.get_document('12')
        assert result == dict(docid='12', text='[11]\nbefore\n\n[12]\ntarget evidence\n\n[13]\nafter',
                              context_docids=['11', '12', '13'])
        assert agent.retrieved == {'12'} and agent.visited == {'11', '12', '13'}
        assert visible_passages(result) == {'11', '12', '13'}
        for anchor, expected in [('10', ['10']), ('11', ['11', '12']), ('13', ['12', '13']),
                                 ('14', ['14']), ('15', ['15']), ('17', ['17']), ('18', ['18'])]:
            assert agent.get_document(anchor)['context_docids'] == expected


def test_legacy_index_stays_single_passage_and_search_is_identical(tmp_path):
    old, new = tmp_path / 'old', tmp_path / 'new'
    old.mkdir()
    new.mkdir()
    environment(old, expanded=False)
    # Exercise an actual pre-change schema, not just an index without a policy.
    with sqlite3.connect(old / 'index.sqlite') as connection:
        connection.execute('ALTER TABLE documents DROP COLUMN article_id')
        connection.execute('ALTER TABLE documents DROP COLUMN passage_position')
    sidecar = json.loads((old / 'index.manifest.json').read_text(encoding='utf-8'))
    sidecar['index_sha256'] = digest(old / 'index.sqlite')
    dump(old / 'index.manifest.json', sidecar)
    environment(new)
    with LocalIndex(old / 'index.sqlite', verify=True) as legacy, LocalIndex(new / 'index.sqlite') as expanded:
        assert tools(legacy).search('target Article') == tools(expanded).search('target Article')
        assert tools(legacy).get_document('12') == dict(docid='12', text='target evidence')
        assert [d['docid'] for d in legacy.get_context('12')] == ['12']


def test_neighbor_citations_and_followup_reads_are_observed(tmp_path):
    environment(tmp_path)
    with LocalIndex(tmp_path / 'index.sqlite') as index:
        agent = tools(index)
        found = agent.search('target')
        expanded = agent.get_document('12')
        followup = agent.get_document('13')
    def event(name, arguments, body):
        return dict(name=name, arguments=arguments, result=json.dumps(body))
    row = dict(source='nq-deepseek-trajectories', upstream_dataset='nq', upstream_split='train',
               system_prompt_mode='official-read', final_response='Explanation: Evidence [11, 13].\nExact Answer: target',
               tool_executions=[event('search', {'query': 'target'}, found),
                                event('get_document', {'docid': '12'}, expanded),
                                event('get_document', {'docid': '13'}, followup)])
    validate_training_evidence(row)
    row['final_response'] = 'Explanation: Unseen [14].\nExact Answer: target'
    with pytest.raises(ValueError, match='unobserved'):
        validate_training_evidence(row)
    row['final_response'] = 'Explanation: Evidence [11].\nExact Answer: target'
    row['tool_executions'][1]['result'] = json.dumps(dict(expanded, context_docids=['11', '12', '14']))
    with pytest.raises(ValueError, match='invalid_reading_context'):
        validate_training_evidence(row)


def test_collection_and_evaluation_share_factory_and_policy(tmp_path, monkeypatch):
    _, manifest = environment(tmp_path)
    monkeypatch.setattr(backend, 'load_snippet_tokenizer', lambda path: SimpleNamespace(encode=lambda s, **kw: s.split()))
    args = SimpleNamespace(topk=5, snippet_tokens=512, read_tokens=1, allow_visit=True, tool_count=10,
                           prompt_profile='official', snippet_tokenizer_path=tmp_path,
                           benchmark='nq', root=tmp_path, verify_index=True)
    assert backend.verify_sqlite(args, manifest)['reading_context'] == POLICY
    with LocalIndex(tmp_path / 'index.sqlite') as index:
        agent = backend.make_local_tools(args, index, None)
        assert agent.get_document('12')['context_docids'] == ['11', '12', '13']
    with pytest.raises(ValueError, match='reading context provenance'):
        backend.verify_sqlite(args, dict(manifest, reading_context=None))


def test_index_rejects_missing_or_reordered_mapping(tmp_path):
    raw = tmp_path / 'source.jsonl'
    raw.write_text(json.dumps(dict(id='x', contents='Article\nText')) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='numeric source'):
        list(wiki18_documents(raw, reading_context=True))
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    corpus = prepared / 'corpus.jsonl'
    corpus.write_text(json.dumps(dict(id='1', title='Article', text='Text', source_url='', sentences=[],
                                     passage_context=dict(article_id='wiki18:1', position=1))) + '\n', encoding='utf-8')
    dump(prepared / 'manifest.json', dict(benchmark='nq', corpus_source='wiki18_100w', canonical_corpus=True,
        documents=1, corpus_sha256=digest(corpus), reading_context=dict(POLICY)))
    with pytest.raises(ValueError, match='not contiguous'):
        build_index(tmp_path)
