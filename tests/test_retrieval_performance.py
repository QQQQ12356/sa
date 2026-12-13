"""Ranking equivalence and independent SQLite workers under real contention."""
from concurrent.futures import ThreadPoolExecutor
import json
import random
import re
import sqlite3
import threading
from types import SimpleNamespace

import pytest

from search_comp.offline.assets import digest, dump
from search_comp.offline.index import LocalIndex, build_index
from search_comp.offline.tools import OfficialLocalTools


def environment(root, weight=1.0):
    prepared = root / 'prepared'
    prepared.mkdir()
    rng = random.Random(42)
    rows = []
    for i in range(180):
        # More than top-k identical documents exercise boundary ties; docid
        # order intentionally differs from the insertion rowid order.
        title = 'same title' if i < 30 else rng.choice(['alpha', 'beta', 'gamma'])
        text = 'same evidence' if i < 30 else ' '.join(rng.choices(
            ['alpha', 'beta', 'gamma', 'delta', 'common', 'of'], k=rng.randrange(3, 50)))
        rows.append(dict(id=str(200 - i), title=title, text=text, sentences=[], source_url=''))
    corpus = prepared / 'corpus.jsonl'
    corpus.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    dump(prepared / 'manifest.json', dict(benchmark='nq', canonical_corpus=False,
        documents=len(rows), corpus_sha256=digest(corpus)))
    build_index(root, title_weight=weight)


def original_search(index, query, topk):
    terms = list(dict.fromkeys(re.findall(r'[^\W_]+', query, flags=re.UNICODE)))[:128]
    match = ' OR '.join('"' + term + '"' for term in terms)
    rows = index.connection.execute('''
        SELECT d.docid,d.title,d.text,d.source_url,d.sentences,bm25(corpus_fts,?,1.0) AS rank
        FROM corpus_fts JOIN documents AS d ON corpus_fts.rowid=d.rowid
        WHERE corpus_fts MATCH ? ORDER BY rank,d.rowid LIMIT ?''',
        (index.manifest['title_weight'], match, topk))
    return [index._document(row) for row in rows]


@pytest.mark.parametrize('weight', [0.0, 1.0, 3.5])
def test_rank_scores_bodies_and_boundary_ties_match_original_sql(tmp_path, weight):
    environment(tmp_path, weight)
    with LocalIndex(tmp_path / 'index.sqlite') as index:
        for query in ['same', 'same title evidence', 'alpha beta', 'of common gamma',
                      'alpha alpha / beta?', 'no_such_term', '"alpha" OR beta']:
            for topk in [1, 5, 17, 250]:
                assert index.search(query, topk) == original_search(index, query, topk)
        assert index.search('!!!') == []
        assert index.search('same', 5)[0]['docid'] == '200'


def test_worker_connection_does_not_block_other_searches_or_document_reads(tmp_path):
    environment(tmp_path)
    index = LocalIndex(tmp_path / 'index.sqlite', threaded=True)
    entered, release = threading.Event(), threading.Event()
    connections = []

    def hold_sqlite_connection():
        connection = index.connection
        connections.append(connection)

        def block():
            entered.set()
            assert release.wait(10)
            return 1

        connection.create_function('block', 0, block)
        return connection.execute('SELECT block()').fetchone()[0]

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            blocked = pool.submit(hold_sqlite_connection)
            try:
                assert entered.wait(5)

                def read_and_search():
                    connections.append(index.connection)
                    return index.get('200')['text'], index.search('same', 5)

                text, found = pool.submit(read_and_search).result(timeout=5)
                assert text == 'same evidence' and len(found) == 5
                assert connections[0] is not connections[1]
            finally:
                release.set()
            assert blocked.result(timeout=5) == 1
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: index.search('alpha beta', 5), range(16)))
        assert all(result == results[0] for result in results)
    finally:
        index.close()
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            connection.execute('SELECT 1')


def test_official_sqlite_tools_bypass_shared_lock_and_reuse_searched_bodies(tmp_path):
    environment(tmp_path)
    tokenizer = SimpleNamespace(encode=lambda text, **kw: text.split())
    lock = threading.Lock()
    with LocalIndex(tmp_path / 'index.sqlite', threaded=True) as index:
        tools = OfficialLocalTools(index, None, snippet_tokenizer=tokenizer, search_lock=lock)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with lock:
                # The lock stays held until the calls finish. An outer tool
                # lock or a read lock would deadlock this worker.
                read = pool.submit(tools.get_document, '200').result(timeout=5)
                found = pool.submit(tools.search, 'same').result(timeout=5)
            assert read['text'] == 'same evidence'
            assert pool.submit(tools.get_document, found[1]['docid']).result(timeout=5)['text'] == 'same evidence'
        assert tools.timings['lock_wait_seconds'] == 0
        assert tools.timings['document_cache_hits'] == 1
        assert tools.timings['sql_rank_seconds'] > 0
        assert tools.timings['document_fetch_seconds'] > 0


def test_other_rankers_keep_search_lock_but_release_it_before_tokenizing():
    lock = threading.Lock()

    class Ranker:
        def search(self, query, topk):
            assert lock.locked()
            return [dict(docid='1', text='body')]

        def get(self, docid):
            assert lock.locked()
            return dict(docid=docid, text='body')

    def encode(text, **kw):
        assert not lock.locked()
        return text.split()

    tools = OfficialLocalTools(Ranker(), None, snippet_tokenizer=SimpleNamespace(encode=encode), search_lock=lock)
    assert tools.search('query')[0]['docid'] == '1'
    assert tools.get_document('2')['text'] == 'body'
    assert tools.timings['search_calls'] == tools.timings['document_read_calls'] == 1


def test_progress_accumulates_tool_timings_once_without_changing_api_usage(tmp_path):
    from search_comp.experiments.collection_progress import CollectionProgress

    lines = []
    progress = CollectionProgress(tmp_path, 2, 0, 1, emit=lines.append)
    progress.start('a', 'question-a')
    progress.event('a', 'tools_done', turn=1,
                   timing=dict(lock_wait_seconds=0.5, sql_rank_seconds=2.0, search_calls=1))
    progress.event('a', 'tools_done', turn=2,
                   timing=dict(lock_wait_seconds=0.2, sql_rank_seconds=1.0, search_calls=1))
    report = progress.tick(force=True)
    assert report['tool_timing'] == dict(lock_wait_seconds=0.7, sql_rank_seconds=3.0, search_calls=2)
    assert progress.tick(force=True)['tool_timing'] == report['tool_timing']
    assert report['usage']['requests'] == 0
    assert 'lock_wait=0.70s' in lines[-1] and 'sql_rank=3.00s' in lines[-1]
    assert json.loads((tmp_path / 'progress.json').read_text())['tool_timing'] == report['tool_timing']
