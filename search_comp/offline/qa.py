"""Pinned FlashRAG questions and a query-independent Wikipedia passage corpus.

No remote dataset code is executed. Large corpus files stay in the Hub cache;
preparation streams ZIP members and publishes an immutable environment.
"""
from collections import Counter
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import zipfile

from search_comp.data.openseeker import question_key
from search_comp.data.qa_registry import (CORPUS_FILE, DATASETS, FORMAT, REPO, REVISION,
                                        evaluation_split)
from .assets import digest, dump
from .data import iter_jsonl, records, required_text
from .index import LocalIndex, VERSION, build_index


def question(raw, dataset, split):
    original_id = required_text(str(raw['id']), 'question ID')
    query = required_text(raw.get('question'), 'question')
    answers = raw.get('golden_answers')
    if (not isinstance(answers, list) or not answers or
            any(not isinstance(a, str) or not a.strip() for a in answers)):
        raise ValueError('golden_answers must contain nonempty strings')
    answers = list(dict.fromkeys(a.strip() for a in answers))
    return dict(id=f'{dataset}:{split}:{original_id}', upstream_id=original_id,
                query=query, answer=answers[0], answer_aliases=answers[1:],
                upstream_dataset=dataset, split=split)


def download(root, dataset, role, revision=None):
    from huggingface_hub import HfApi, hf_hub_download
    if dataset not in DATASETS or role not in {'data', 'corpus'}:
        raise ValueError('unknown QA dataset/download role')
    raw = Path(root) / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    identity = raw / 'source.json'
    previous = json.loads(identity.read_text(encoding='utf-8')) if identity.exists() else None
    requested = revision or (previous['revision'] if previous else REVISION)
    commit = HfApi().dataset_info(REPO, revision=requested).sha
    source = dict(repo=REPO, revision=commit, dataset=dataset)
    if previous and previous != source:
        raise ValueError('QA source changed; choose a new VERSION')
    dump(identity, source)
    names = ([f'{dataset}/{split}.jsonl' for split in DATASETS[dataset]]
             if role == 'data' else [CORPUS_FILE])
    files = {}
    for name in names:
        # Reuse the same immutable cached corpus for all datasets.
        filename = Path(hf_hub_download(REPO, name, repo_type='dataset', revision=commit))
        if role == 'data':
            target = raw / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(filename, target)
            filename = target
        files[name] = dict(path=str(filename.resolve()), sha256=digest(filename))
    result = dict(source, role=role, files=files)
    manifest = raw / f'{role}.manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != result:
        raise ValueError('QA downloaded assets changed; choose a new VERSION')
    dump(manifest, result)
    return result


def verify_download(root, dataset, role):
    raw = Path(root) / 'raw'
    source = json.loads((raw / 'source.json').read_text(encoding='utf-8'))
    result = json.loads((raw / f'{role}.manifest.json').read_text(encoding='utf-8'))
    expected = ({f'{dataset}/{split}.jsonl' for split in DATASETS[dataset]}
                if role == 'data' else {CORPUS_FILE})
    if (source.get('repo') != REPO or source.get('dataset') != dataset or
            not source.get('revision') or result.get('role') != role or
            any(result.get(key) != value for key, value in source.items()) or
            set(result.get('files', {})) != expected):
        raise ValueError('invalid QA download identity')
    for name, item in result['files'].items():
        filename = raw / name if role == 'data' else Path(item['path'])
        if digest(filename) != item['sha256']:
            raise ValueError('QA raw asset checksum changed')
    return result


def corpus_records(filename):
    filename = Path(filename)
    if filename.suffix == '.zip':
        with zipfile.ZipFile(filename) as archive:
            members = sorted(n for n in archive.namelist() if n.endswith('.jsonl'))
            if not members:
                raise ValueError('corpus ZIP contains no JSONL member')
            for name in members:
                # Read members directly: no archive paths are extracted to disk.
                with archive.open(name) as stream, io.TextIOWrapper(stream, encoding='utf-8') as text:
                    yield from iter_jsonl(text)
    else:
        yield from records(filename)


def document(raw):
    docid = required_text(str(raw['id']), 'document ID')
    # FlashRAG wiki18_100w stores title + newline + passage in contents.
    if 'contents' in raw:
        title, separator, text = required_text(raw['contents'], 'contents').partition('\n')
        if not separator:
            raise ValueError('wiki18 contents must contain title and passage')
        title = title.strip('" ')
    else:
        title, text = raw.get('title'), raw.get('text')
    return dict(id=docid, title=required_text(title, 'title'),
                text=required_text(text, 'text'), source_url='', sentences=[])


def write_rows(filename, rows):
    with Path(filename).open('x', encoding='utf-8') as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + '\n')


def prepare_environment(root, dataset, corpus_limit=0):
    if type(corpus_limit) is not int or corpus_limit < 0:
        raise ValueError('CORPUS_LIMIT must be nonnegative; 0 means the full corpus')
    root = Path(root)
    assets = verify_download(root, dataset, 'data')
    corpus = verify_download(root, dataset, 'corpus')
    if assets['revision'] != corpus['revision']:
        raise ValueError('question/corpus revisions differ')
    output = root / 'prepared'
    if output.exists():
        raise FileExistsError('prepared environment exists; choose a new VERSION')
    splits, counts = {}, Counter()
    for split in DATASETS[dataset]:
        rows = [question(raw, dataset, split) for raw in records(root / 'raw' / dataset / f'{split}.jsonl')]
        if not rows or len({r['id'] for r in rows}) != len(rows):
            raise ValueError(f'empty split/duplicate ID in {dataset}/{split}')
        splits[split] = rows
        counts[split] = len(rows)
    # Protect every public held-out question before selecting or limiting train.
    protected = [r for split, rows in splits.items() if split != 'train' for r in rows]
    reserved = {question_key(r['query']) for r in protected}
    seen, train = set(), []
    for row in splits['train']:
        key = question_key(row['query'])
        if key not in reserved and key not in seen:
            train.append(row)
            seen.add(key)
    if not train:
        raise ValueError('no disjoint train questions')
    split = evaluation_split(dataset)
    with tempfile.TemporaryDirectory(prefix='prepare-', dir=root) as temp:
        stage = Path(temp)
        write_rows(stage / 'train.jsonl', train)
        write_rows(stage / 'protected.jsonl', protected)
        write_rows(stage / 'questions.jsonl', splits[split])
        count = 0
        with (stage / 'corpus.jsonl').open('x', encoding='utf-8') as target:
            for raw in corpus_records(corpus['files'][CORPUS_FILE]['path']):
                if corpus_limit and count >= corpus_limit:
                    break
                target.write(json.dumps(document(raw), ensure_ascii=False) + '\n')
                count += 1
        if not count:
            raise ValueError('empty corpus')
        manifest = dict(benchmark=dataset, format=FORMAT, split=split,
            canonical_corpus=not corpus_limit, corpus_limit=corpus_limit,
            corpus_scope='FlashRAG wiki18_100w passages' + (' (SMOKE subset)' if corpus_limit else ''),
            questions=len(splits[split]), documents=count, raw_counts=dict(counts),
            train_questions=len(train), excluded_train=counts['train'] - len(train),
            assets=assets, corpus_assets=corpus,
            **{name + '_sha256': digest(stage / f'{name}.jsonl')
               for name in ('questions', 'train', 'protected', 'corpus')})
        dump(stage / 'manifest.json', manifest)
        stage.rename(output)
    return manifest


def prepared_environment(root, dataset=None, *, verify_corpus=False):
    folder = Path(root) / 'prepared'
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    benchmark = manifest.get('benchmark')
    if (manifest.get('format') != FORMAT or benchmark not in DATASETS or
            dataset is not None and benchmark != dataset or
            manifest.get('split') != evaluation_split(benchmark)):
        raise ValueError('invalid QA prepared identity')
    for name in ('questions', 'train', 'protected') + (('corpus',) if verify_corpus else ()):
        if digest(folder / f'{name}.jsonl') != manifest[name + '_sha256']:
            raise ValueError(f'QA {name} checksum changed')
    rows = list(records(folder / 'questions.jsonl'))
    if (len(rows) != manifest['questions'] or not rows or
            len({r['id'] for r in rows}) != len(rows) or
            any(r['split'] != manifest['split'] for r in rows)):
        raise ValueError('invalid QA evaluation questions')
    return rows, manifest


def verify_environment_index(root, dataset, title_weight=None):
    _, manifest = prepared_environment(root, dataset, verify_corpus=True)
    with LocalIndex(Path(root) / 'index.sqlite', verify=True) as index:
        if (index.manifest.get('benchmark') != dataset or index.manifest.get('version') != VERSION or
                index.manifest.get('corpus_sha256') != manifest['corpus_sha256'] or
                index.manifest.get('count') != manifest['documents'] or
                title_weight is not None and index.manifest.get('title_weight') != title_weight):
            raise ValueError('QA index/corpus/settings mismatch')
        return index.manifest


def download_index(root, dataset, repo, revision=None, title_weight=None):
    from huggingface_hub import HfApi, hf_hub_download
    if not repo:
        raise ValueError('INDEX_REPO required; no default compatible SQLite index. Use PHASE=index.')
    root = Path(root)
    if any((root / name).exists() for name in ('index.sqlite', 'index.manifest.json')):
        raise FileExistsError('index exists; choose a new VERSION')
    _, manifest = prepared_environment(root, dataset, verify_corpus=True)
    commit = HfApi().dataset_info(repo, revision=revision or 'main').sha
    with tempfile.TemporaryDirectory(prefix='index-download-', dir=root) as temp:
        stage = Path(temp)
        for name in ('index.sqlite', 'index.manifest.json'):
            shutil.copyfile(hf_hub_download(repo, name, repo_type='dataset', revision=commit), stage / name)
        with LocalIndex(stage / 'index.sqlite', verify=True) as index:
            if (index.manifest.get('benchmark') != dataset or index.manifest.get('version') != VERSION or
                    index.manifest.get('corpus_sha256') != manifest['corpus_sha256'] or
                    index.manifest.get('count') != manifest['documents'] or
                    title_weight is not None and index.manifest.get('title_weight') != title_weight):
                raise ValueError('downloaded QA index does not match corpus')
        for name in ('index.sqlite', 'index.manifest.json'):
            (stage / name).rename(root / name)
    dump(root / 'index.download.json', dict(repo=repo, revision=commit))


def prepare_assets(*, dataset, version, phase, revision, title_weight, index_repo,
                   index_revision, environment, corpus_limit=0):
    from search_comp.experiments.runtime import ROOT, configure, job, slug, stamp
    configure(environment)
    if dataset not in DATASETS or phase not in {'download-data', 'download-corpus', 'prepare', 'index', 'download-index'}:
        raise ValueError('invalid dataset/PHASE')
    if not math.isfinite(title_weight) or title_weight <= 0:
        raise ValueError('TITLE_WEIGHT must be finite and positive')
    root = ROOT / 'artifacts/benchmarks' / dataset / slug(version)
    with job(root / 'jobs' / stamp(phase), 'prepare_qa', dict(dataset=dataset, phase=phase,
             revision=revision, title_weight=title_weight, corpus_limit=corpus_limit)):
        if phase in {'download-data', 'download-corpus'}:
            download(root, dataset, phase.removeprefix('download-'), revision)
        elif phase == 'prepare':
            prepare_environment(root, dataset, corpus_limit)
        elif phase == 'index':
            prepared_environment(root, dataset, verify_corpus=True)
            build_index(root, title_weight)
            verify_environment_index(root, dataset, title_weight)
        else:
            download_index(root, dataset, index_repo, index_revision, title_weight)
    print(f'BENCHMARK_DIR={root}', flush=True)
    return root
