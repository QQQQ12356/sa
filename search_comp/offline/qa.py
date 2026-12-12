"""Pinned FlashRAG questions and dataset-specific or shared retrieval evidence.

No remote dataset code is executed. Large corpus files stay in the Hub cache;
preparation streams ZIP members and publishes an immutable environment.
"""
from collections import Counter
from contextlib import closing
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sqlite3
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


def download(root, dataset, role, revision=None, *, corpus_source='official',
             corpus_revision=None, corpus_path=None, with_associations=False):
    from huggingface_hub import HfApi
    from search_comp.offline.downloads import hub_file as hf_hub_download
    if dataset not in DATASETS or role not in {'data', 'corpus'}:
        raise ValueError('unknown QA dataset/download role')
    if corpus_source not in {'official', 'wiki18_100w'}:
        raise ValueError('CORPUS_SOURCE must be official or wiki18_100w')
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
    if role == 'data' and with_associations and dataset == 'nq':
        from search_comp.data.musique_associations import download_exclusions
        download_exclusions(root)
    manifest = raw / f'{role}.manifest.json'
    if role == 'corpus' and manifest.exists():
        previous_corpus = json.loads(manifest.read_text(encoding='utf-8'))
        if previous_corpus.get('corpus_source', 'wiki18_100w') != corpus_source:
            raise ValueError('QA corpus source changed; choose a new VERSION')
        if corpus_path:
            previous_path = (previous_corpus.get('resource', {}).get('local_path') if corpus_source == 'official'
                             else previous_corpus.get('files', {}).get(CORPUS_FILE, {}).get('path'))
            if previous_path != str(Path(corpus_path).resolve()):
                raise ValueError('QA local corpus path changed; choose a new VERSION')
        if corpus_revision:
            resource = previous_corpus.get('resource', {})
            if resource.get('kind') != 'hf-official':
                raise ValueError('CORPUS_REVISION only applies to the official NQ Hub snapshot')
            resolved = HfApi().dataset_info(resource['repo'], revision=corpus_revision).sha
            if resolved != resource.get('revision'):
                raise ValueError('QA corpus revision changed; choose a new VERSION')
        return verify_download(root, dataset, role)
    if role == 'corpus' and corpus_source == 'official':
        from .qa_evidence import download as download_evidence
        resource = download_evidence(root, dataset, corpus_revision, corpus_path)
        result = dict(source, role=role, corpus_source=corpus_source,
                      resource=resource, files=resource['files'])
        dump(manifest, result)
        return result
    if role == 'corpus' and corpus_revision:
        raise ValueError('wiki18_100w uses the pinned question snapshot; leave CORPUS_REVISION empty')
    if role == 'corpus' and corpus_path:
        if commit != REVISION:
            raise ValueError('local wiki18 import requires the pinned FlashRAG REVISION')
        from .wiki18 import verify
        filename = verify(Path(corpus_path).resolve())
        result = dict(source, role=role, corpus_source=corpus_source,
                      files={CORPUS_FILE: dict(path=str(filename), sha256=digest(filename))})
        dump(manifest, result)
        return result
    names = ([f'{dataset}/{split}.jsonl' for split in DATASETS[dataset]]
             if role == 'data' else [CORPUS_FILE])
    files = {}
    from .downloads import settings
    transport = settings()
    for name in names:
        # Reuse the same immutable cached corpus for all datasets.
        if role == 'corpus' and commit == REVISION and transport['engine'] in {'auto', 'aria2', 'curl'}:
            from .wiki18 import fetch
            filename = fetch(endpoint=transport['endpoint'], engine=transport['engine'],
                             connections=transport['connections'], attempts=transport['attempts'])
        else:
            filename = Path(hf_hub_download(REPO, name, repo_type='dataset', revision=commit))
        if role == 'data':
            target = raw / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(filename, target)
            filename = target
        files[name] = dict(path=str(filename.resolve()), sha256=digest(filename))
    result = dict(source, role=role, files=files)
    if role == 'corpus':
        result['corpus_source'] = corpus_source
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != result:
        raise ValueError('QA downloaded assets changed; choose a new VERSION')
    dump(manifest, result)
    return result


def verify_download(root, dataset, role):
    raw = Path(root) / 'raw'
    source = json.loads((raw / 'source.json').read_text(encoding='utf-8'))
    result = json.loads((raw / f'{role}.manifest.json').read_text(encoding='utf-8'))
    official = role == 'corpus' and result.get('corpus_source') == 'official'
    expected = ({f'{dataset}/{split}.jsonl' for split in DATASETS[dataset]}
                if role == 'data' else set(result.get('resource', {}).get('files', {})) if official else {CORPUS_FILE})
    if (source.get('repo') != REPO or source.get('dataset') != dataset or
            not source.get('revision') or result.get('role') != role or
            any(result.get(key) != value for key, value in source.items()) or
            set(result.get('files', {})) != expected):
        raise ValueError('invalid QA download identity')
    if official:
        from .qa_evidence import verify
        if result['files'] != result['resource']['files']:
            raise ValueError('QA official corpus file identity changed')
        verify(result['resource'], dataset)
        return result
    for name, item in result['files'].items():
        filename = raw / name if role == 'data' else Path(item['path'])
        if digest(filename) != item['sha256']:
            raise ValueError('QA raw asset checksum changed')
    return result


def corpus_records(filename):
    filename = Path(filename)
    # Hub snapshot symlinks resolve to extensionless blobs. Detect the archive
    # itself: its filename is not a reliable description of its contents.
    if zipfile.is_zipfile(filename):
        with zipfile.ZipFile(filename) as archive:
            members = sorted(n for n in archive.namelist() if n.endswith('.jsonl'))
            if not members:
                raise ValueError('corpus ZIP contains no JSONL member')
            for name in members:
                # Read members directly: no archive paths are extracted to disk.
                with archive.open(name) as stream, io.TextIOWrapper(stream, encoding='utf-8') as text:
                    yield from iter_jsonl(text)
    else:
        with filename.open('rb') as stream:
            signature = stream.read(4)
        if filename.suffix.lower() == '.zip' or signature.startswith(b'PK'):
            raise ValueError(f'invalid or incomplete corpus ZIP: {filename}; verify the downloaded checksum')
        try:
            yield from records(filename)
        except UnicodeDecodeError as error:
            raise ValueError(f'corpus is neither a valid ZIP nor UTF-8 text: {filename}; '
                             'check raw/corpus.manifest.json and the downloaded checksum') from error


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


def wiki18_documents(filename, *, reading_context=False):
    """Record conservative article runs in source order, never retrieval order.

    Preserve raw titles for grouping: display-title quote trimming can otherwise
    merge distinct titles. Gaps, title changes and reordered IDs start new runs.
    """
    previous_title, previous_id, article_id, position = None, None, None, 0
    for raw in corpus_records(filename):
        doc = document(raw)
        if reading_context:
            raw_title = raw['contents'].partition('\n')[0] if 'contents' in raw else raw['title']
            docid = doc['id']
            if not docid.isascii() or not docid.isdigit():
                raise ValueError('wiki18 reading context requires numeric source passage IDs')
            number = int(docid)
            if raw_title == previous_title and previous_id is not None and number == previous_id + 1:
                position += 1
            else:
                article_id, position = f'wiki18:{docid}', 0
            doc['passage_context'] = dict(article_id=article_id, position=position)
            previous_title, previous_id = raw_title, number
        yield doc


def write_rows(filename, rows):
    with Path(filename).open('x', encoding='utf-8') as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + '\n')


def prepare_environment(root, dataset, corpus_limit=0, *, require_associations=False, corpus_chunk_words=0):
    if type(corpus_limit) is not int or corpus_limit < 0:
        raise ValueError('CORPUS_LIMIT must be nonnegative; 0 means the full corpus')
    if type(corpus_chunk_words) is not int or corpus_chunk_words < 0:
        raise ValueError('CORPUS_CHUNK_WORDS must be nonnegative')
    root = Path(root)
    assets = verify_download(root, dataset, 'data')
    corpus = verify_download(root, dataset, 'corpus')
    if assets['revision'] != corpus['revision']:
        raise ValueError('question/corpus revisions differ')
    output = root / 'prepared'
    if output.exists():
        raise FileExistsError('prepared environment exists; choose a new VERSION')
    from search_comp.data.musique_associations import AssociationMatcher, association_key, load_exclusions
    guard = load_exclusions(root, required=require_associations and dataset == 'nq')
    matcher = AssociationMatcher(guard)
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
        if matcher.matches(row, dataset):
            counts['excluded_related'] += 1
            continue
        if key not in reserved and key not in seen:
            train.append(row)
            seen.add(key)
    if not train:
        raise ValueError('no disjoint train questions')
    split = evaluation_split(dataset)
    with tempfile.TemporaryDirectory(prefix='prepare-', dir=root) as temp:
        stage = Path(temp)
        write_rows(stage / 'protected.jsonl', protected)
        write_rows(stage / 'questions.jsonl', splits[split])
        count = 0
        corpus_source = corpus.get('corpus_source', 'wiki18_100w')
        nq_ids = {}
        wanted = {association_key(r['query']) for r in train} if dataset == 'nq' else set()
        resource = corpus.get('resource', {})
        if corpus_source == 'official':
            from .qa_evidence import chunk_documents, documents
            corpus_rows = chunk_documents(documents(resource, dataset), corpus_chunk_words)
        else:
            corpus_chunk_words = 0  # Preserve the shared corpus's original passage IDs.
            corpus_rows = wiki18_documents(corpus['files'][CORPUS_FILE]['path'], reading_context=dataset == 'nq')
        dedup = stage / 'corpus-dedup.sqlite'
        duplicates = 0
        with closing(corpus_rows), closing(sqlite3.connect(dedup)) as seen_docs, (stage / 'corpus.jsonl').open('x', encoding='utf-8') as target:
            seen_docs.execute('CREATE TABLE seen (id TEXT PRIMARY KEY, sha TEXT NOT NULL)')
            for doc in corpus_rows:
                if corpus_limit and count >= corpus_limit:
                    break
                upstream = doc.pop('_source_question', None)
                if upstream:
                    key = association_key(upstream['query'])
                    if key in wanted:
                        nq_ids.setdefault(key, set()).add(upstream['id'])
                if corpus_source == 'official':
                    sha = hashlib.sha256(json.dumps([doc['title'], doc['text']], ensure_ascii=False).encode()).hexdigest()
                    previous = seen_docs.execute('SELECT sha FROM seen WHERE id=?', (doc['id'],)).fetchone()
                    if previous:
                        if previous[0] != sha:
                            raise ValueError('official evidence contains conflicting document IDs')
                        duplicates += 1
                        continue
                    seen_docs.execute('INSERT INTO seen VALUES (?,?)', (doc['id'], sha))
                target.write(json.dumps(doc, ensure_ascii=False) + '\n')
                count += 1
                if count % 10000 == 0:
                    seen_docs.commit()
                    print(f'[prepare {dataset}] documents={count} duplicates={duplicates}', flush=True)
        dedup.unlink()
        if dataset == 'nq' and nq_ids:
            retained = []
            for row in train:
                original_ids = sorted(nq_ids.get(association_key(row['query']), []))
                if original_ids:
                    row['original_nq_ids'] = original_ids
                if matcher.matches(row, dataset):
                    counts['excluded_related'] += 1
                else:
                    retained.append(row)
            train = retained
        if not train:
            raise ValueError('no train questions remain after MuSiQue association exclusion')
        write_rows(stage / 'train.jsonl', train)
        if not count:
            raise ValueError('empty corpus')
        manifest = dict(benchmark=dataset, format=FORMAT, split=split,
            canonical_corpus=not corpus_limit and (corpus_source == 'wiki18_100w' or resource.get('canonical', False)),
            corpus_limit=corpus_limit, corpus_source=corpus_source, corpus_chunk_words=corpus_chunk_words,
            corpus_scope=(resource['scope'] if corpus_source == 'official' else 'FlashRAG wiki18_100w passages') +
                         (' (SMOKE subset)' if corpus_limit else ''),
            questions=len(splits[split]), documents=count, raw_counts=dict(counts),
            train_questions=len(train), excluded_train=counts['train'] - len(train),
            excluded_related=counts['excluded_related'], duplicate_documents=duplicates,
            assets=assets, corpus_assets=corpus,
            **{name + '_sha256': digest(stage / f'{name}.jsonl')
               for name in ('questions', 'train', 'protected', 'corpus')})
        if guard:
            dump(stage / 'associations.json', guard)
            manifest['association_guard_sha256'] = digest(stage / 'associations.json')
        if dataset == 'nq' and corpus_source == 'wiki18_100w':
            from .passage_context import POLICY
            manifest['reading_context'] = dict(POLICY)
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
    if manifest.get('association_guard_sha256'):
        if digest(folder / 'associations.json') != manifest['association_guard_sha256']:
            raise ValueError('QA association guard checksum changed')
        from search_comp.data.musique_associations import merge_guards
        merge_guards([json.loads((folder / 'associations.json').read_text(encoding='utf-8'))])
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
                index.manifest.get('reading_context') != manifest.get('reading_context') or
                title_weight is not None and index.manifest.get('title_weight') != title_weight):
            raise ValueError('QA index/corpus/settings mismatch')
        return index.manifest


def download_index(root, dataset, repo, revision=None, title_weight=None):
    from huggingface_hub import HfApi
    from search_comp.offline.downloads import hub_file as hf_hub_download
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
                    index.manifest.get('reading_context') != manifest.get('reading_context') or
                    title_weight is not None and index.manifest.get('title_weight') != title_weight):
                raise ValueError('downloaded QA index does not match corpus')
        for name in ('index.sqlite', 'index.manifest.json'):
            (stage / name).rename(root / name)
    dump(root / 'index.download.json', dict(repo=repo, revision=commit))


def prepare_assets(*, dataset, version, phase, revision, title_weight, index_repo,
                   index_revision, environment, corpus_limit=0, corpus_source='official',
                   corpus_revision=None, corpus_path=None, corpus_chunk_words=1024):
    from search_comp.experiments.runtime import ROOT, configure, job, slug, stamp
    configure(environment)
    if dataset not in DATASETS or phase not in {'download-data', 'download-corpus', 'download-associations', 'prepare', 'index', 'download-index', 'verify'}:
        raise ValueError('invalid dataset/PHASE')
    if corpus_source not in {'official', 'wiki18_100w'}:
        raise ValueError('CORPUS_SOURCE must be official or wiki18_100w')
    if not math.isfinite(title_weight) or title_weight <= 0:
        raise ValueError('TITLE_WEIGHT must be finite and positive')
    root = ROOT / 'artifacts/benchmarks' / dataset / slug(version)
    with job(root / 'jobs' / stamp(phase), 'prepare_qa', dict(dataset=dataset, phase=phase,
             revision=revision, title_weight=title_weight, corpus_limit=corpus_limit,
             corpus_source=corpus_source, corpus_revision=corpus_revision, corpus_path=corpus_path,
             corpus_chunk_words=corpus_chunk_words)):
        if phase in {'download-data', 'download-corpus'}:
            download(root, dataset, phase.removeprefix('download-'), revision,
                     corpus_source=corpus_source, corpus_revision=corpus_revision,
                     corpus_path=corpus_path, with_associations=True)
        elif phase == 'download-associations':
            from search_comp.data.musique_associations import download_exclusions
            download_exclusions(root)
        elif phase == 'prepare':
            downloaded = verify_download(root, dataset, 'corpus')
            if downloaded.get('corpus_source', 'wiki18_100w') != corpus_source:
                raise ValueError('CORPUS_SOURCE differs from downloaded assets')
            prepare_environment(root, dataset, corpus_limit, require_associations=True,
                                corpus_chunk_words=corpus_chunk_words)
        elif phase == 'verify':
            # Reuse an existing environment without downloading or rebuilding it.
            _, prepared = prepared_environment(root, dataset)
            if prepared.get('corpus_source', 'wiki18_100w') != corpus_source:
                raise ValueError('CORPUS_SOURCE differs from prepared environment')
            if corpus_source == 'official' and prepared.get('corpus_chunk_words', 0) != corpus_chunk_words:
                raise ValueError('CORPUS_CHUNK_WORDS differs from prepared environment; choose a new VERSION')
            from search_comp.data.musique_associations import load_exclusions
            load_exclusions(root, required=dataset == 'nq')
            verify_environment_index(root, dataset, title_weight)
            print(f'[verify {dataset}] corpus_source={prepared.get("corpus_source", "wiki18_100w")} '
                  f'documents={prepared["documents"]} train_questions={prepared["train_questions"]}', flush=True)
        elif phase == 'index':
            _, prepared = prepared_environment(root, dataset, verify_corpus=True)
            if prepared.get('corpus_source', 'wiki18_100w') != corpus_source:
                raise ValueError('CORPUS_SOURCE differs from prepared environment')
            if corpus_source == 'official' and prepared.get('corpus_chunk_words', 0) != corpus_chunk_words:
                raise ValueError('CORPUS_CHUNK_WORDS differs from prepared environment; choose a new VERSION')
            build_index(root, title_weight)
            verify_environment_index(root, dataset, title_weight)
        else:
            _, prepared = prepared_environment(root, dataset)
            if prepared.get('corpus_source', 'wiki18_100w') != corpus_source:
                raise ValueError('CORPUS_SOURCE differs from prepared environment')
            if corpus_source == 'official' and prepared.get('corpus_chunk_words', 0) != corpus_chunk_words:
                raise ValueError('CORPUS_CHUNK_WORDS differs from prepared environment; choose a new VERSION')
            download_index(root, dataset, index_repo, index_revision, title_weight)
    print(f'BENCHMARK_DIR={root}', flush=True)
    return root
