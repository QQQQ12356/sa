"""Read-only NQ DPR retrieval over the paired Wiki-DPR passage store."""
import json
import sqlite3
from pathlib import Path

from .assets import digest
from .qwen_embedding import validate_embedding_device

BACKEND = 'dpr-nq'
VERSION = 'wiki-dpr-nq-pq-v1'
DATASET = 'facebook/wiki_dpr'
REVISION = '0ae2454140a2d6864475c83f26e6dc9cd4ab9ce4'
MODEL = 'facebook/dpr-question_encoder-single-nq-base'
MODEL_REVISION = 'd04a52f6d2f96c60117a925e8c24c4043a75f265'
INDEX = 'index/psgs_w100.nq.IVF4096_HNSW128_PQ128-IP-train.faiss'
INDEX_SHA = '19f208323ca70619c651c260685291be2222567535fb61d336f3ed7e360b106a'
# SHA256 over the ordered text shards' concatenated Hub LFS SHA256 hex digests.
SHARDS_SHA = '01d52c53e2cb2d9b12b5ec233b6d40724bd5d7405b96b372d416e744bce56102'
MODEL_FILES = {
    'config.json': '4c5c2d59d925c26ee3cbc95e1790d84b590049c568266faccc4ea09b34fb046c',
    'tokenizer.json': 'ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98',
    'tokenizer_config.json': '53b6f42b8b8daddbdc6d3532c324187a92b46c1602bd6e8d4ad5a413b4fc90e1',
    'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
    'pytorch_model.bin': '7fd8074bf164ea506267e1894b4b7579d25c56858d4890d707272557b7c7cc00',
}
COUNT = 21_015_300
DIMENSION = 768
NPROBE = 64


def resolve_paths(args):
    if args.benchmark != 'nq':
        raise ValueError('dpr-nq requires the NQ benchmark')
    args.vector_index_dir = Path(args.vector_index_dir or args.root / 'vector_indexes' / BACKEND)
    args.embedding_model_path = Path(args.embedding_model_path or args.vector_index_dir / 'model')


def check_corpus(corpus):
    if (corpus.get('benchmark') != 'nq' or not corpus.get('canonical_corpus')
            or corpus.get('corpus_source', 'wiki18_100w') != 'wiki18_100w'
            or corpus['documents'] < COUNT):
        raise ValueError('dpr-nq requires the complete NQ wiki18_100w environment')


def check_files(directory, model, verify):
    files = {directory / INDEX: INDEX_SHA}
    files.update({model / name: sha for name, sha in MODEL_FILES.items()})
    for file, expected in files.items():
        if not file.is_file():
            raise FileNotFoundError(f'{file} missing; run NQ 00_dpr.sh download')
        if verify and digest(file) != expected:
            raise ValueError(f'DPR checksum mismatch: {file}')


def identity(corpus, database_sha):
    return dict(version=VERSION, dataset=DATASET, revision=REVISION, index=INDEX,
                index_sha256=INDEX_SHA, model=MODEL, model_revision=MODEL_REVISION,
                model_files=MODEL_FILES, count=COUNT, dimension=DIMENSION, nprobe=NPROBE,
                base_corpus_sha256=corpus['corpus_sha256'], text_shards_sha256=SHARDS_SHA,
                database_sha256=database_sha)


def read_manifest(directory, corpus, model, verify=True):
    check_corpus(corpus)
    file = directory / 'manifest.json'
    if not file.is_file():
        raise FileNotFoundError(f'{file} missing; run scripts/data/nq/sh/00_dpr.sh first')
    manifest = json.loads(file.read_text(encoding='utf-8'))
    checksum = manifest.get('database_sha256')
    if not checksum or manifest != identity(corpus, checksum):
        raise ValueError('DPR index, encoder or corpus changed; prepare a new DPR directory')
    check_files(directory, model, verify)
    database = directory / 'passages.sqlite'
    if not database.is_file() or verify and digest(database) != checksum:
        raise ValueError('DPR passage database missing or checksum mismatch')
    return manifest


def load_index(directory):
    import faiss

    index = faiss.read_index(str(directory / INDEX))
    if (not index.is_trained or index.ntotal != COUNT or index.d != DIMENSION
            or index.metric_type != faiss.METRIC_INNER_PRODUCT or not hasattr(index, 'nprobe')):
        raise ValueError('expected the pretrained Wiki-DPR NQ IVF inner-product index')
    index.nprobe = NPROBE
    return index


class Documents:
    """The ranker and get_document share this read-only store, never FlashRAG row IDs."""
    def __init__(self, directory):
        uri = (directory / 'passages.sqlite').resolve().as_uri() + '?mode=ro'
        self.db = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self.db.row_factory = sqlite3.Row

    def close(self):
        self.db.close()

    def _lookup(self, field, value):
        row = self.db.execute(f'SELECT docid,title,text FROM passages WHERE {field}=?', (value,)).fetchone()
        if row is None:
            raise ValueError(f'DPR passage not found: {field}={value}')
        return dict(row)

    def by_position(self, position):
        return self._lookup('position', int(position))

    def get(self, docid):
        return self._lookup('docid', str(docid))


class QuestionEncoder:
    def __init__(self, model, device):
        import torch
        from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizer

        self.device = validate_embedding_device(device)
        self.torch = torch
        self.tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(model, local_files_only=True)
        self.model = DPRQuestionEncoder.from_pretrained(model, local_files_only=True).to(self.device).eval()

    def __call__(self, query):
        # DPR uses raw questions and unnormalized pooled vectors for inner product.
        tokens = self.tokenizer(query, truncation=True, max_length=512, return_tensors='pt')
        with self.torch.inference_mode():
            return self.model(**tokens.to(self.device)).pooler_output.float().cpu().numpy()


class DPRIndex:
    """The shared encoder is protected by the existing non-SQLite search lock."""
    def __init__(self, documents, directory, model, device):
        self.documents = documents
        self.index = load_index(directory)
        self.encode = QuestionEncoder(model, device)

    def get(self, docid):
        return self.documents.get(docid)

    def search_with_scores(self, query, topk=5):
        import numpy as np

        if not isinstance(query, str) or not query.strip() or topk < 1:
            raise ValueError('query must be text and topk must be positive')
        vector = np.ascontiguousarray(self.encode(query), dtype=np.float32)
        if vector.shape != (1, DIMENSION) or not np.isfinite(vector).all():
            raise ValueError('invalid DPR query vector')
        scores, rows = self.index.search(vector, min(topk, self.index.ntotal))
        return [dict(self.documents.by_position(row), score=float(score))
                for score, row in zip(scores[0], rows[0]) if row != -1]

    def search(self, query, topk=5):
        return self.search_with_scores(query, topk)
