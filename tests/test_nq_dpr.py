"""Offline DPR integration tests. Never use credentials, model weights or a remote corpus."""
from contextlib import ExitStack
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from search_comp.experiments import nq_dpr
from search_comp.experiments.collection_store import CollectionStore
from search_comp.experiments.qa_entry import NQ_COLLECT_SCHEMA
from search_comp.experiments.runtime import ROOT
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.offline import dpr
from search_comp.offline.assets import digest, dump
from search_comp.offline.index import build_index
from search_comp.workflows import offline_benchmark as backend


def test_download_selects_compressed_nq_and_text_only(tmp_path, monkeypatch):
    snapshot = Mock()
    monkeypatch.setattr('search_comp.offline.downloads.snapshot', snapshot)
    nq_dpr.download(tmp_path)
    data, model = snapshot.call_args_list
    assert data.args == (dpr.DATASET,) and data.kwargs['revision'] == dpr.REVISION
    assert data.kwargs['allow_patterns'] == [dpr.INDEX, *nq_dpr.SHARDS]
    assert len(nq_dpr.SHARDS) == 28 and all('/no_embeddings/' in s for s in nq_dpr.SHARDS)
    assert model.args == (dpr.MODEL,) and model.kwargs['revision'] == dpr.MODEL_REVISION
    assert model.kwargs['local_dir'] == tmp_path / 'model'


def test_nq_defaults_and_profile_guards(tmp_path):
    settings = launcher_defaults(ROOT / 'scripts/data/nq/sh/02_collect.sh', NQ_COLLECT_SCHEMA)
    assert settings['RETRIEVER'] == 'bm25' and settings['VECTOR_INDEX_DIR'] is None
    assert settings['TEACHER_TASK_PROMPT'] == 'nq-efficient-v3'
    assert settings['MAX_TURNS'] == 100 and settings['TOOL_COUNT'] == 200
    db = tmp_path / 'state.sqlite'
    identity = dict(retriever='dpr-nq', index=dict(vector_index=dict(database_sha256='abc')))
    CollectionStore(db, identity).close()
    CollectionStore(db, identity).close()
    with pytest.raises(ValueError, match='native_teacher'):
        CollectionStore(db, dict(identity, native_teacher={'task_prompt': 'nq-efficient-v2'}))
    for other in [{}, dict(identity, index=dict(vector_index=dict(database_sha256='xyz')))]:
        with pytest.raises(ValueError, match='retrieval'):
            CollectionStore(db, other)
    with pytest.raises(ValueError, match='NQ'):
        dpr.resolve_paths(SimpleNamespace(benchmark='musique'))


@pytest.mark.parametrize('changes', [dict(benchmark='hotpotqa'), dict(canonical_corpus=False),
                                     dict(corpus_source='official'), dict(documents=10)])
def test_reject_incompatible_corpus(changes):
    corpus = dict(benchmark='nq', canonical_corpus=True, corpus_source='wiki18_100w', documents=dpr.COUNT)
    with pytest.raises(ValueError, match='wiki18'):
        dpr.check_corpus({**corpus, **changes})


@pytest.fixture
def environment(tmp_path, monkeypatch):
    np = pytest.importorskip('numpy')
    faiss = pytest.importorskip('faiss')
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    docs = [dict(id=str(i), title='Wiki', text=f'Passage {i}', sentences=[], source_url='') for i in range(4)]
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    source = prepared / 'corpus.jsonl'
    source.write_text(''.join(json.dumps(row) + '\n' for row in docs))
    corpus = dict(benchmark='nq', canonical_corpus=True, corpus_source='wiki18_100w',
                  documents=4, corpus_sha256=digest(source))
    dump(prepared / 'manifest.json', corpus)
    build_index(tmp_path)
    directory = tmp_path / 'vector_indexes/dpr-nq'
    (directory / 'index').mkdir(parents=True)
    (directory / 'model').mkdir()
    parquet = directory / 'fixture.parquet'
    pq.write_table(pa.Table.from_pylist([dict(id=str(80 - i), title='DPR', text='DPR ' + row['text'])
                                        for i, row in enumerate(docs[:3])]), parquet)
    monkeypatch.setattr(nq_dpr, 'SHARDS', (parquet.name,))
    monkeypatch.setattr(dpr, 'SHARDS_SHA', hashlib.sha256(digest(parquet).encode()).hexdigest())
    monkeypatch.setattr(dpr, 'COUNT', 3)
    monkeypatch.setattr(dpr, 'DIMENSION', 3)
    monkeypatch.setattr(dpr, 'MODEL_FILES', {})
    index = faiss.IndexIVFPQ(faiss.IndexFlatIP(3), 3, 1, 3, 1, faiss.METRIC_INNER_PRODUCT)
    vectors = np.eye(3, dtype='float32')
    index.train(vectors)
    index.add(vectors)
    faiss.write_index(index, str(directory / dpr.INDEX))
    monkeypatch.setattr(dpr, 'INDEX_SHA', digest(directory / dpr.INDEX))
    monkeypatch.setattr(dpr, 'QuestionEncoder', lambda model, device: lambda q: vectors[2:3])
    return directory, corpus


def test_prepare_and_route_real_faiss_sqlite_and_bm25(tmp_path, environment):
    directory, corpus = environment
    before = digest(tmp_path / 'index.sqlite')
    nq_dpr.prepare(directory, corpus)
    args = SimpleNamespace(root=tmp_path, benchmark='nq', retriever='dpr-nq', verify_index=True,
                           vector_index_dir=None, embedding_model_path=None, embedding_device='cpu',
                           title_weight=1.0)
    metadata = backend.verify_index(args, corpus)
    with ExitStack() as stack:
        docs = backend.open_documents(stack, tmp_path, metadata, threaded=True)
        ranker = backend.open_retrieval(stack, args, docs, metadata)
        hits = ranker.search_with_scores('where?', 5)
        assert len(hits) == 3 and hits[0]['docid'] == '78' and hits[0]['score'] == pytest.approx(1)
        assert ranker.get('78')['text'] == 'DPR Passage 2'
        from search_comp.offline.tools import OfficialLocalTools
        tokenizer = SimpleNamespace(encode=lambda text, **kw: list(text))
        tools = OfficialLocalTools(ranker, tokenizer, snippet_tokenizer=tokenizer)
        assert tools.search('where?')[0]['docid'] == '78'
        assert tools.get_document('78') == dict(docid='78', text='DPR Passage 2')
        assert tools.timings['document_cache_hits'] == 1
        args.retriever = 'bm25'
        sparse = backend.verify_index(args, corpus)
        sql = backend.open_documents(stack, tmp_path, sparse, threaded=True)
        bm25 = backend.open_retrieval(stack, args, sql, sparse)
        assert bm25 is sql and bm25.search('3')[0]['docid'] == '3'
    assert digest(tmp_path / 'index.sqlite') == before
    with pytest.raises(ValueError, match='corpus changed'):
        dpr.read_manifest(directory, dict(corpus, corpus_sha256='other'), directory / 'model')
    (directory / 'passages.sqlite').write_bytes(bytes(24))
    with pytest.raises(ValueError, match='database'):
        dpr.read_manifest(directory, corpus, directory / 'model')


def test_bad_alignment_never_publishes(tmp_path, environment, monkeypatch):
    directory, corpus = environment
    monkeypatch.setattr(nq_dpr, 'reference_rows', lambda p: [dict(id='1', title='Wiki', text='wrong')])
    with pytest.raises(ValueError, match='incomplete Wiki-DPR'):
        nq_dpr.prepare(directory, corpus)
    assert not (directory / 'manifest.json').exists()
    assert not (directory / 'passages.sqlite').exists()


def test_phases_verify_and_no_replace(tmp_path, environment, monkeypatch):
    directory, _ = environment
    monkeypatch.setattr(nq_dpr, 'configure', lambda _: None)
    monkeypatch.setattr(nq_dpr, 'download', Mock(side_effect=AssertionError('unexpected download')))
    settings = dict(benchmark_dir=tmp_path, vector_index_dir=None, environment={})
    nq_dpr.run(phase='prepare', **settings)
    nq_dpr.run(phase='verify', **settings)
    with pytest.raises(FileExistsError):
        nq_dpr.run(phase='all', **settings)
    (directory / dpr.INDEX).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'):
        nq_dpr.run(phase='verify', **settings)


def test_collect_routes_nq_only(monkeypatch):
    from search_comp.experiments import qa_trajectories, trajectory_collection

    collect = Mock()
    monkeypatch.setattr(trajectory_collection, 'collect', collect)
    qa_trajectories.collect(dataset='nq', snippet_tokenizer_path='tok', retriever='dpr-nq')
    assert collect.call_args.kwargs['retriever'] == 'dpr-nq'
    assert collect.call_args.kwargs['question_dataset'] == 'nq'
    assert collect.call_args.kwargs['teacher_protocol'] == 'native'
