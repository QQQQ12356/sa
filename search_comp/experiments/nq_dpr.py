"""Prepare the pinned Wiki-DPR NQ index without changing the SQLite environment."""
from contextlib import closing
import hashlib
from itertools import islice
import json
import sqlite3
from tempfile import TemporaryDirectory

from search_comp.offline import dpr
from search_comp.offline.assets import digest, dump
from .runtime import configure, job, path, stamp

SHARDS = tuple(f'data/psgs_w100/no_embeddings/train-{n:05d}-of-00028.parquet' for n in range(28))


def download(directory):
    from search_comp.offline.downloads import snapshot

    snapshot(dpr.DATASET, repo_type='dataset', revision=dpr.REVISION, local_dir=directory,
             allow_patterns=[dpr.INDEX, *SHARDS])
    snapshot(dpr.MODEL, revision=dpr.MODEL_REVISION, local_dir=directory / 'model',
             allow_patterns=list(dpr.MODEL_FILES))


def reference_rows(directory):
    import pyarrow.parquet as pq

    hashes = ''.join(digest(directory / name) for name in SHARDS)
    if hashlib.sha256(hashes.encode()).hexdigest() != dpr.SHARDS_SHA:
        raise ValueError('Wiki-DPR reference shards changed; repeat download')
    for name in SHARDS:
        parquet = pq.ParquetFile(directory / name)
        for batch in parquet.iter_batches(batch_size=4096, columns=['id', 'title', 'text']):
            yield from batch.to_pylist()


def build_documents(file, references, count):
    """Keep the FAISS position and the original Wiki-DPR citation ID separate."""
    with closing(sqlite3.connect(file)) as db:
        db.execute("""CREATE TABLE passages (
            position INTEGER PRIMARY KEY, docid TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL, text TEXT NOT NULL)""")
        rows = iter(references)
        for start in range(0, count, 10000):
            size = min(10000, count - start)
            batch = list(islice(rows, size))
            if len(batch) != size:
                raise ValueError('incomplete Wiki-DPR passage table')
            with db:
                db.executemany('INSERT INTO passages VALUES (?,?,?,?)',
                    ((i, row['id'], row['title'], row['text']) for i, row in enumerate(batch, start)))
            if start % 500000 == 0:
                print(f'[dpr] passages={start + len(batch)}/{count}', flush=True)
        if next(rows, None) is not None:
            raise ValueError('Wiki-DPR has more passages than the FAISS index')


def prepare(directory, corpus):
    dpr.check_files(directory, directory / 'model', True)
    dpr.load_index(directory)
    with TemporaryDirectory(dir=directory) as tmp:
        database = path(tmp) / 'passages.sqlite'
        build_documents(database, reference_rows(directory), dpr.COUNT)
        manifest = path(tmp) / 'manifest.json'
        dump(manifest, dpr.identity(corpus, digest(database)))
        database.replace(directory / database.name)
        manifest.replace(directory / manifest.name)


def run(*, phase, benchmark_dir, vector_index_dir, environment):
    configure(environment)
    root = path(benchmark_dir)
    directory = path(vector_index_dir) if vector_index_dir else root / 'vector_indexes' / dpr.BACKEND
    if phase not in {'download', 'prepare', 'verify', 'all'}:
        raise ValueError('PHASE must be download, prepare, verify or all')
    corpus = json.loads((root / 'prepared/manifest.json').read_text(encoding='utf-8'))
    dpr.check_corpus(corpus)
    settings = dict(phase=phase, directory=str(directory), revision=dpr.REVISION, model=dpr.MODEL_REVISION)
    with job(root / 'jobs' / stamp('nq_dpr'), 'nq_dpr', settings):
        if phase != 'verify' and any((directory / name).exists() for name in ('manifest.json', 'passages.sqlite')):
            raise FileExistsError('DPR directory already prepared; use verify or a new VECTOR_INDEX_DIR')
        if phase in {'download', 'all'}:
            download(directory)
        if phase in {'prepare', 'all'}:
            prepare(directory, corpus)
        if phase == 'verify':
            dpr.read_manifest(directory, corpus, directory / 'model')
            with closing(dpr.Documents(directory)) as docs:
                docs.by_position(0)
                docs.by_position(dpr.COUNT - 1)
                ranker = dpr.DPRIndex(docs, directory, directory / 'model', 'cpu')
                hits = ranker.search('What is the capital of France?', topk=5)
                if not hits or docs.get(hits[0]['docid'])['text'] != hits[0]['text']:
                    raise ValueError('DPR search/read verification failed')
        print(f'[dpr] {phase} complete: {directory}', flush=True)
