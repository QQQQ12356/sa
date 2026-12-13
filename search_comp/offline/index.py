"""Disk-backed document storage, official Lucene retrieval and legacy FTS5."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import threading
import time
from urllib.parse import quote

from .assets import BCP_LUCENE_DIR, digest, dump
from .data import document, records

VERSION = "sqlite-fts5-bm25-v1"
CORPUS_VERSION = "sqlite-corpus-v1"


def parquet_corpus_metadata(root, manifest, verify=False):
    directory = root / "raw/corpus"
    files = manifest["assets"].get("raw_parquet_sha256", {}).get("corpus", {})
    actual = {file.relative_to(directory).as_posix() for file in directory.rglob("*.parquet")
              if file.is_file() and ".cache" not in file.relative_to(directory).parts}
    if not files or files != manifest["source_corpus"] or actual != files.keys():
        raise ValueError(f"official Parquet corpus files do not match the prepared snapshot: {directory}")
    if verify and any(digest(directory / name) != checksum for name, checksum in files.items()):
        raise ValueError(f"official Parquet corpus checksum changed: {directory}")
    return dict(version="parquet-corpus-v1", benchmark=manifest["benchmark"],
                count=manifest["documents"], corpus_sha256=manifest["corpus_sha256"], files=files)


class ParquetCorpus:
    """Serve documents by ID or URL directly from the official Parquet snapshot."""

    def __init__(self, root, metadata, *, preserve_raw=False):
        self.manifest = metadata
        self.by_id = {}
        self.by_url = {}
        for name in sorted(metadata["files"]):
            path = root / "raw/corpus" / name
            for row in records(path, parquet_columns=["docid", "url", "text"]):
                value = document(row, "browsecomp-plus", aligned_parquet=True)
                if preserve_raw:
                    value['raw_text'] = row['text']
                docid = value.pop("id")
                value.update(docid=docid, url="local://" + quote(docid, safe=""))
                if docid in self.by_id:
                    raise ValueError(f"duplicate Parquet corpus document ID: {docid}")
                self.by_id[docid] = value
                self.by_url[value["source_url"]] = value
        if len(self.by_id) != metadata["count"]:
            raise ValueError("Parquet document count differs from the prepared snapshot")

    def get(self, docid):
        value = self.by_id.get(str(docid))
        if value is None:
            raise ValueError(f"document not found: {docid}")
        return value

    def get_url(self, url):
        value = self.by_url.get(url)
        if value is None:
            raise ValueError(f"URL is absent from the fixed corpus: {url}")
        return value


def build_index(root, title_weight=1.0):
    root = Path(root)
    prepared = root / "prepared"
    manifest = json.loads((prepared / "manifest.json").read_text())
    context_policy = manifest.get('reading_context')
    if context_policy is not None:
        from .passage_context import POLICY
        if (context_policy != POLICY or manifest.get('benchmark') != 'nq'
                or manifest.get('corpus_source', 'wiki18_100w') != 'wiki18_100w'):
            raise ValueError('unsupported reading context provenance')
    documents_only = (manifest["canonical_corpus"] and
                      bool(manifest.get("assets", {}).get("bm25_files")))
    if documents_only:
        lucene_metadata(root, manifest["assets"])
    corpus = prepared / "corpus.jsonl"
    if digest(corpus) != manifest["corpus_sha256"]:
        raise ValueError("prepared corpus checksum changed")
    output = root / "index.sqlite"
    temporary = root / "index.building.sqlite"
    if output.exists() or temporary.exists():
        raise FileExistsError("index already exists/build was interrupted; use a new ROOT or move partial index aside")
    # Exclusive reservation avoids concurrent builds overwriting each other.
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    connection = sqlite3.connect(temporary)
    count = 0
    start = time.monotonic()
    try:
        connection.executescript("""
            PRAGMA journal_mode=DELETE;
            PRAGMA cache_size=-65536;
            CREATE TABLE documents(rowid INTEGER PRIMARY KEY, docid TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL, text TEXT NOT NULL, source_url TEXT, sentences TEXT,
                article_id TEXT, passage_position INTEGER);
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)
        if not documents_only:
            connection.execute("""CREATE VIRTUAL TABLE corpus_fts USING fts5(title, text, content='documents',
                content_rowid='rowid', tokenize='unicode61 remove_diacritics 2')""")
        previous_context = None
        with corpus.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                context = row.get('passage_context') if context_policy else None
                if context_policy:
                    if (not isinstance(context, dict) or set(context) != {'article_id', 'position'}
                            or not isinstance(context['article_id'], str) or not context['article_id']
                            or type(context['position']) is not int or context['position'] < 0):
                        raise ValueError('missing or invalid passage context')
                    if context['position']:
                        if previous_context != (context['article_id'], context['position'] - 1, row['title']):
                            raise ValueError('passage context is not contiguous in corpus order')
                    previous_context = (context['article_id'], context['position'], row['title'])
                cursor = connection.execute("INSERT INTO documents(docid,title,text,source_url,sentences,article_id,passage_position) VALUES(?,?,?,?,?,?,?)",
                    (row["id"], row["title"], row["text"], row["source_url"], json.dumps(row["sentences"], ensure_ascii=False),
                     context['article_id'] if context else None, context['position'] if context else None))
                if not documents_only:
                    connection.execute("INSERT INTO corpus_fts(rowid,title,text) VALUES(?,?,?)",
                                       (cursor.lastrowid, row["title"], row["text"]))
                count += 1
                if count % 10000 == 0:
                    connection.commit()
                    print(f"[index] documents={count}; elapsed={time.monotonic() - start:.1f}s", flush=True)
        if count != manifest["documents"]:
            raise ValueError("index document count differs from prepared manifest")
        missing_relevant = set()
        if manifest["benchmark"] == "browsecomp-plus":
            relevant = set()
            with (prepared / "questions.jsonl").open() as source:
                for line in source:
                    question = json.loads(line)
                    relevant.update(question["gold_docs"])
                    relevant.update(question["evidence_docs"])
            for docid in relevant:
                if connection.execute("SELECT 1 FROM documents WHERE docid=?", (docid,)).fetchone() is None:
                    missing_relevant.add(docid)
            if missing_relevant and manifest["canonical_corpus"]:
                raise ValueError("official corpus is missing qrel documents")
        connection.execute("CREATE INDEX document_urls ON documents(source_url)")
        if context_policy:
            connection.execute('CREATE UNIQUE INDEX passage_positions ON documents(article_id,passage_position)')
        if not documents_only:
            connection.execute("INSERT INTO corpus_fts(corpus_fts) VALUES('optimize')")
        record = dict(version=CORPUS_VERSION if documents_only else VERSION,
                      benchmark=manifest["benchmark"], count=count,
                      corpus_sha256=manifest["corpus_sha256"], sqlite_version=sqlite3.sqlite_version,
                      missing_relevant_documents=len(missing_relevant), seconds=time.monotonic() - start)
        if context_policy:
            record['reading_context'] = context_policy
        if not documents_only:
            record.update(title_weight=title_weight, text_weight=1.0, k1=1.2, b=0.75,
                          tokenizer="unicode61 remove_diacritics 2")
        connection.execute("INSERT INTO metadata VALUES('manifest',?)", (json.dumps(record),))
        connection.commit()
    finally:
        connection.close()
    temporary.rename(output)
    # A hash permits explicitly checking the complete transferable index artifact.
    record["index_sha256"] = digest(output)
    dump(root / "index.manifest.json", record)
    return record


class LocalIndex:
    def __init__(self, path, verify=False, *, threaded=False):
        self.path = Path(path).resolve()
        self._threaded = threaded
        self._local = threading.local()
        self._connections = []
        self._connection_lock = threading.Lock()
        self._closed = False
        try:
            mode = self.path.stat().st_mode
        except FileNotFoundError as error:
            partial = self.path.with_name("index.building.sqlite")
            detail = f"; found unfinished build at {partial}" if partial.is_file() else ""
            raise FileNotFoundError(f"SQLite document store is missing: {self.path}{detail}") from error
        if not stat.S_ISREG(mode):
            raise ValueError(f"SQLite document store path must be a regular file: {self.path}")
        self._main_connection = self._open_connection()
        self._local.connection = self._main_connection
        try:
            row = self.connection.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()
            if row is None:
                raise ValueError("index build is incomplete")
            self.manifest = json.loads(row[0])
            sidecar_path = self.path.with_name("index.manifest.json")
            try:
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            except FileNotFoundError as error:
                raise FileNotFoundError(f"SQLite document store manifest is missing: {sidecar_path}") from error
            if self.manifest["version"] not in {VERSION, CORPUS_VERSION}:
                raise ValueError("unsupported index version")
            for name in ("version", "benchmark", "count", "corpus_sha256", "title_weight", 'reading_context'):
                if self.manifest.get(name) != sidecar.get(name):
                    raise ValueError(f"index manifest differs: {name}")
            if verify and digest(self.path) != sidecar["index_sha256"]:
                raise ValueError("index checksum changed")
            self.manifest["index_sha256"] = sidecar["index_sha256"]
            if self.manifest.get('reading_context') is not None:
                from .passage_context import POLICY
                if self.manifest['reading_context'] != POLICY or self.manifest['benchmark'] != 'nq':
                    raise ValueError('unsupported reading context provenance')
        except BaseException:
            self.close()
            raise

    @property
    def concurrent_search(self):
        """Each worker owns its SQLite connection and can rank/read independently."""
        return self._threaded

    def _open_connection(self):
        with self._connection_lock:
            if self._closed:
                raise sqlite3.ProgrammingError('Cannot operate on a closed document store.')
            try:
                connection = sqlite3.connect(f"file:{quote(str(self.path))}?mode=ro", uri=True,
                                             check_same_thread=not self._threaded)
            except sqlite3.OperationalError as error:
                raise sqlite3.OperationalError(
                    f"Cannot open SQLite document store read-only: {self.path}: {error}. "
                    "Check file permissions, parent-directory access and the filesystem mount."
                ) from error
            connection.row_factory = sqlite3.Row
            self._connections.append(connection)
            return connection

    @property
    def connection(self):
        if self._closed:
            raise sqlite3.ProgrammingError('Cannot operate on a closed document store.')
        if not self._threaded:
            return self._main_connection
        connection = getattr(self._local, 'connection', None)
        if connection is None:
            connection = self._local.connection = self._open_connection()
        return connection

    @property
    def last_search_timing(self):
        return dict(getattr(self._local, 'search_timing', {}))

    def close(self):
        # The owner closes the index after all worker futures have finished.
        with self._connection_lock:
            self._closed = True
            for connection in self._connections:
                connection.close()
            self._connections.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def search(self, query, topk=5):
        self._local.search_timing = {}
        if self.manifest["version"] == CORPUS_VERSION:
            raise ValueError("this document store requires the official Lucene or FAISS index for search")
        if not isinstance(query, str) or not query.strip() or topk < 1:
            raise ValueError("query must be text and topk must be positive")
        # Treat every query term literally; no FTS operators, URL syntax or SQL injection.
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query, flags=re.UNICODE)))[:128]
        if not terms:
            return []
        match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        connection = self.connection
        started = time.perf_counter()
        # Rank narrow (rowid,score) rows before reading any document body.
        # Retain the exact old BM25 expression and rowid tie-break. Keeping
        # LIMIT in SQL also bounds the top-k sort, including all-equal scores.
        ranked = connection.execute('''SELECT rowid,bm25(corpus_fts,?,1.0) AS score
            FROM corpus_fts WHERE corpus_fts MATCH ? ORDER BY score,rowid LIMIT ?''',
            (self.manifest['title_weight'], match, topk)).fetchall()
        ranked_at = time.perf_counter()
        documents = []
        for rowid, score in ranked:
            row = connection.execute('''SELECT docid,title,text,source_url,sentences
                FROM documents WHERE rowid=?''', (rowid,)).fetchone()
            documents.append(dict(self._document(row), rank=score))
        self._local.search_timing = dict(sql_rank_seconds=ranked_at - started,
            document_fetch_seconds=time.perf_counter() - ranked_at)
        return documents

    @staticmethod
    def _document(row):
        value = dict(row)
        value["sentences"] = json.loads(value["sentences"])
        value["url"] = "local://" + quote(value["docid"], safe="")
        return value

    def search_with_scores(self, query, topk=5):
        """Expose descending scores while preserving SQLite BM25 result order."""
        return [dict(doc, score=-float(doc['rank'])) for doc in self.search(query, topk)]

    def get(self, docid):
        result = self.connection.execute("SELECT * FROM documents WHERE docid=?", (str(docid),)).fetchone()
        if result is None:
            raise ValueError(f"document not found: {docid}")
        return self._document(result)

    def get_context(self, docid):
        """Expand only explicit same-article positions; old indexes stay single-passage."""
        anchor = self.get(docid)
        policy = self.manifest.get('reading_context')
        if policy is None:
            return [anchor]
        article, position = anchor.get('article_id'), anchor.get('passage_position')
        if article is None or position is None:
            raise ValueError('missing indexed passage context')
        rows = self.connection.execute('''SELECT * FROM documents
            WHERE article_id=? AND passage_position BETWEEN ? AND ? ORDER BY passage_position''',
            (article, max(0, position - policy['before']), position + policy['after']))
        return [self._document(row) for row in rows]

    def get_url(self, url):
        result = self.connection.execute(
            "SELECT * FROM documents WHERE source_url=? ORDER BY rowid DESC LIMIT 1", (url,)).fetchone()
        if result is None:
            raise ValueError(f"URL is absent from the fixed corpus: {url}")
        return self._document(result)


def lucene_metadata(root, assets, verify=False):
    directory = root / BCP_LUCENE_DIR
    files = assets["bm25_files"]
    actual = {file.relative_to(directory).as_posix() for file in directory.rglob("*")
              if file.is_file() and file.name != "write.lock"}
    if actual != files.keys():
        raise ValueError(f"official Lucene BM25 files are incomplete or differ: {directory}")
    if verify and any(digest(directory / name) != checksum for name, checksum in files.items()):
        raise ValueError(f"official Lucene BM25 checksum changed: {directory}")
    return dict(backend="lucene", revision=assets["index_revision"], files=files)


class LuceneIndex:
    """Rank with the official Lucene index and look up bodies by original docid."""

    def __init__(self, documents, directory):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            # Pyserini can import optional encoders that expect a key at import time.
            os.environ["OPENAI_API_KEY"] = "local-lucene-unused"
        try:
            from pyserini.search.lucene import LuceneSearcher
        except ImportError as error:
            raise RuntimeError("official BM25 requires Pyserini and Java 21; see docs/datasets/browsecomp-plus.md#retrieval") from error
        finally:
            if api_key is None:
                os.environ.pop("OPENAI_API_KEY", None)
            elif not api_key:
                os.environ["OPENAI_API_KEY"] = api_key
        self.documents = documents
        self.searcher = LuceneSearcher(str(directory))
        if self.searcher.num_docs != documents.manifest["count"]:
            self.close()
            raise ValueError("Lucene BM25 document count differs from the prepared corpus")

    def search(self, query, topk):
        return [self.get(hit.docid) for hit in self.searcher.search(query, k=topk)]

    def search_with_scores(self, query, topk):
        return [dict(self.get(hit.docid), score=float(hit.score)) for hit in self.searcher.search(query, k=topk)]

    def get(self, docid):
        return self.documents.get(docid)

    def close(self):
        self.searcher.close()
