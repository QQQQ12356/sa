"""Pinned MuSiQue-Ans assets and a shared corpus of all candidate paragraphs.

The Hub repository is a mirror of the original v1.0 JSONL release. This is a
paragraph-pool retrieval environment, not a full Wikipedia or official index.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata

from .assets import digest, dump
from .data import records, required_text
from .index import LocalIndex, VERSION, build_index

REPO = 'qingfei1/R-Search_datasets'
PREFIX = 'data/corpus/musique'
FILES = {split: f'{PREFIX}/musique_ans_v1.0_{split}.jsonl' for split in ('train', 'dev', 'test')}
FORMAT = 'musique-paragraph-pool-v1'


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def paragraph(raw):
    title = normalize(required_text(raw.get('title'), 'paragraph title'))
    text = normalize(required_text(raw.get('paragraph_text'), 'paragraph text'))
    # Include the title: identically worded paragraphs on different pages remain distinct.
    key = hashlib.sha256(json.dumps([title, text], ensure_ascii=False).encode()).hexdigest()
    return dict(id='musique-' + key, title=title, text=text, source_url='', sentences=[])


def question(raw, *, labeled=True):
    qid = required_text(raw.get('id'), 'MuSiQue ID')
    match = re.match(r'^([234])hop(?:\d+)?__', qid)
    if not match:
        raise ValueError(f'invalid MuSiQue hop ID: {qid}')
    hops = int(match[1])
    if labeled and type(raw.get('answerable')) is not bool:
        raise ValueError('MuSiQue answerable must be boolean')
    required_text(raw.get('question'), 'MuSiQue question')
    if labeled and raw['answerable']:
        required_text(raw.get('answer'), 'MuSiQue answer')
    paragraphs = raw.get('paragraphs')
    if not isinstance(paragraphs, list) or not paragraphs:
        raise ValueError('MuSiQue paragraphs must be nonempty')
    by_idx = {}
    for item in paragraphs:
        idx = item.get('idx')
        if (type(idx) is not int or idx < 0 or idx in by_idx or
                labeled and type(item.get('is_supporting')) is not bool):
            raise ValueError('invalid MuSiQue paragraph index/support flag')
        by_idx[idx] = item
        paragraph(item)
    if not labeled:
        return dict(id=qid, query=raw['question'], hops=hops)
    decomposition = raw.get('question_decomposition')
    if not isinstance(decomposition, list) or len(decomposition) != hops:
        raise ValueError('MuSiQue hop/decomposition mismatch')
    support = {idx for idx, item in by_idx.items() if item['is_supporting']}
    linked = {step.get('paragraph_support_idx') for step in decomposition}
    if raw['answerable'] and (not support or linked != support or not linked <= by_idx.keys()):
        raise ValueError('MuSiQue decomposition/support mismatch')
    aliases = raw.get('answer_aliases', [])
    if not isinstance(aliases, list) or any(not isinstance(a, str) for a in aliases):
        raise ValueError('invalid MuSiQue answer aliases')
    return dict(id=qid, query=raw['question'], answer=raw.get('answer', ''),
                answer_aliases=aliases, answerable=raw['answerable'], hops=hops,
                supporting_facts=sorted({paragraph(by_idx[idx])['id'] for idx in support}))


def download(root, role, revision=None):
    """Download raw splits independently; HF cache reuses overlapping role files."""
    from huggingface_hub import HfApi
    from search_comp.offline.downloads import hub_file as hf_hub_download
    root = Path(root)
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    identity = raw / 'source.json'
    previous = json.loads(identity.read_text(encoding='utf-8')) if identity.exists() else None
    commit = (previous['revision'] if previous and not revision else
              HfApi().dataset_info(REPO, revision=revision or 'main').sha)
    if previous and (previous['repo'] != REPO or previous['revision'] != commit):
        raise ValueError('MuSiQue source changed; choose a new VERSION')
    dump(identity, dict(repo=REPO, revision=commit))
    splits = ['train'] if role == 'data' else ['train', 'dev', 'test']
    paths = {}
    for split in splits:
        name = FILES[split]
        filename = Path(hf_hub_download(REPO, name, repo_type='dataset', revision=commit, local_dir=raw))
        paths[name] = digest(filename)
    record = dict(repo=REPO, revision=commit, role=role, files=paths)
    manifest_path = raw / f'{role}.manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != record:
        raise ValueError('downloaded MuSiQue files changed; choose a new VERSION')
    dump(manifest_path, record)
    return record


def verify_download(root, role):
    raw = Path(root) / 'raw'
    result = json.loads((raw / f'{role}.manifest.json').read_text(encoding='utf-8'))
    identity = json.loads((raw / 'source.json').read_text(encoding='utf-8'))
    expected = [FILES['train']] if role == 'data' else list(FILES.values())
    if (result.get('repo') != REPO or result.get('role') != role or
            result.get('revision') != identity.get('revision') or identity.get('repo') != REPO or
            set(result.get('files', {})) != set(expected)):
        raise ValueError('invalid MuSiQue download identity')
    if any(digest(raw / name) != sha for name, sha in result['files'].items()):
        raise ValueError('MuSiQue raw files changed; restore the downloaded snapshot')
    return result


def prepare_environment(root):
    """Deduplicate every candidate, including distractors, across train/dev/test.

    Dev/test labels are retained only in held-out question records, never corpus
    documents or teacher requests. All paragraphs share a query-independent pool.
    """
    root = Path(root)
    assets = verify_download(root, 'corpus')
    output = root / 'prepared'
    if output.exists():
        raise FileExistsError('MuSiQue prepared environment exists; choose a new VERSION')
    documents, heldout = {}, []
    counts = Counter()
    for split, filename in FILES.items():
        seen = set()
        for raw in records(root / 'raw' / filename):
            row = question(raw, labeled=split != 'test')
            if row['id'] in seen:
                raise ValueError(f'duplicate MuSiQue {split} ID')
            seen.add(row['id'])
            counts[split] += 1
            for item in raw['paragraphs']:
                doc = paragraph(item)
                documents[doc['id']] = doc
            if split != 'train':
                heldout.append(dict(row, split=split))
    if not documents or not heldout or any(not counts[s] for s in FILES):
        raise ValueError('MuSiQue requires nonempty train/dev/test splits')
    if len({row['id'] for row in heldout}) != len(heldout):
        raise ValueError('overlapping MuSiQue dev/test IDs')
    output.mkdir(parents=True)
    for name, rows in [('corpus', (documents[key] for key in sorted(documents))), ('questions', heldout)]:
        with (output / f'{name}.jsonl').open('x', encoding='utf-8') as target:
            for row in rows:
                target.write(json.dumps(row, ensure_ascii=False) + '\n')
    manifest = dict(benchmark='musique', format=FORMAT, split='dev+test', canonical_corpus=False,
        corpus_scope='All MuSiQue-Ans v1.0 train/dev/test candidate paragraphs, deduplicated; not full Wikipedia',
        questions=len(heldout), documents=len(documents), raw_counts=dict(counts), assets=assets,
        corpus_sha256=digest(output / 'corpus.jsonl'), questions_sha256=digest(output / 'questions.jsonl'))
    dump(output / 'manifest.json', manifest)
    return manifest


def prepared_environment(root):
    folder = Path(root) / 'prepared'
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if (manifest.get('benchmark') != 'musique' or manifest.get('format') != FORMAT or
            digest(folder / 'questions.jsonl') != manifest['questions_sha256']):
        raise ValueError('MuSiQue prepared identity changed')
    rows = list(records(folder / 'questions.jsonl'))
    if (not rows or len(rows) != manifest['questions'] or
            len({row['id'] for row in rows}) != len(rows) or any(r['split'] not in {'dev', 'test'} for r in rows)):
        raise ValueError('invalid MuSiQue held-out questions')
    return rows, manifest


def verify_environment_index(root, title_weight=None):
    _, manifest = prepared_environment(root)
    if digest(Path(root) / 'prepared/corpus.jsonl') != manifest['corpus_sha256']:
        raise ValueError('MuSiQue prepared corpus checksum changed')
    with LocalIndex(Path(root) / 'index.sqlite', verify=True) as index:
        if (index.manifest['benchmark'] != 'musique' or index.manifest['version'] != VERSION or
                index.manifest['corpus_sha256'] != manifest['corpus_sha256'] or
                index.manifest['count'] != manifest['documents'] or
                title_weight is not None and index.manifest['title_weight'] != title_weight):
            raise ValueError('MuSiQue index/corpus/settings mismatch')
        return index.manifest


def download_index(root, repo, revision=None, title_weight=None):
    """Import a compatible project index from a user-specified Hub dataset repo.

    There is no default upstream SQLite index. Require both the sidecar and the
    embedded metadata to match the prepared corpus before publishing the files.
    """
    from huggingface_hub import HfApi
    from search_comp.offline.downloads import hub_file as hf_hub_download
    root = Path(root)
    if not repo:
        raise ValueError('INDEX_REPO is required; no official SQLite index exists. Use PHASE=index to build locally.')
    if any((root / name).exists() for name in ('index.sqlite', 'index.manifest.json')):
        raise FileExistsError('index exists; choose a new VERSION')
    _, manifest = prepared_environment(root)
    commit = HfApi().dataset_info(repo, revision=revision or 'main').sha
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='index-download-', dir=root) as temp:
        stage = Path(temp)
        for name in ('index.sqlite', 'index.manifest.json'):
            cached = hf_hub_download(repo, name, repo_type='dataset', revision=commit)
            shutil.copyfile(cached, stage / name)
        with LocalIndex(stage / 'index.sqlite', verify=True) as index:
            if (index.manifest['benchmark'] != 'musique' or index.manifest['version'] != VERSION or
                    index.manifest['corpus_sha256'] != manifest['corpus_sha256'] or
                    index.manifest['count'] != manifest['documents'] or
                    title_weight is not None and index.manifest['title_weight'] != title_weight):
                raise ValueError('downloaded index does not match MuSiQue corpus')
        for name in ('index.sqlite', 'index.manifest.json'):
            (stage / name).rename(root / name)
    dump(root / 'index.download.json', dict(repo=repo, revision=commit, corpus_sha256=manifest['corpus_sha256']))


def prepare_assets(*, version, phase, revision, title_weight, index_repo, index_revision, environment):
    from search_comp.experiments.runtime import ROOT, configure, job, slug, stamp
    configure(environment)
    if phase not in {'download-data', 'download-corpus', 'download-associations', 'prepare', 'index', 'download-index', 'verify'}:
        raise ValueError('PHASE=download-data/download-corpus/download-associations/prepare/index/download-index/verify')
    if not math.isfinite(title_weight) or title_weight <= 0:
        raise ValueError('TITLE_WEIGHT must be finite and positive')
    root = ROOT / 'artifacts/benchmarks/musique' / slug(version)
    with job(root / 'jobs' / stamp(phase), 'prepare_musique',
             dict(version=version, phase=phase, revision=revision, title_weight=title_weight,
                  index_repo=index_repo, index_revision=index_revision)):
        if phase.startswith('download-') and phase != 'download-index':
            from search_comp.data.musique_associations import download_exclusions
            if phase != 'download-associations':
                download(root, phase.removeprefix('download-'), revision)
            download_exclusions(root)
        elif phase == 'prepare':
            prepare_environment(root)
        elif phase == 'verify':
            from search_comp.data.musique_associations import load_exclusions
            load_exclusions(root, required=True)
            verify_environment_index(root, title_weight)
        elif phase == 'index':
            prepared_environment(root)
            build_index(root, title_weight)
            verify_environment_index(root, title_weight)
        else:
            download_index(root, index_repo, index_revision, title_weight)
            verify_environment_index(root, title_weight)
    print(f'BENCHMARK_DIR={root}', flush=True)
    return root
