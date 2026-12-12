"""HotpotQA train questions over the existing abstracts/BM25 environment."""
from collections import Counter, defaultdict
import json
import unicodedata

from search_comp.data.collected import HOTPOT_SOURCE
from search_comp.data.openseeker import question_key
from search_comp.offline.data import hotpot_question, records, strip_html, source_fingerprint
from .runtime import ROOT, configure, digest, job, path, read_json, slug, stamp, write_json

REPO = 'hotpotqa/hotpot_qa'


def normalized(text):
    return ' '.join(unicodedata.normalize('NFC', strip_html(text)).split()).casefold()


def support_sentences(raw):
    context = raw['context']
    if isinstance(context, dict):
        context = zip(context['title'], context['sentences'])
    return {title: sentences for title, sentences in context}


def load_questions(directory, corpus_manifest):
    """Bind independent train questions to exactly the corpus audited at preparation."""
    directory = path(directory)
    manifest = read_json(directory / 'manifest.json')
    if (manifest.get('source') != HOTPOT_SOURCE or manifest.get('split') != 'train'
            or manifest.get('corpus_sha256') != corpus_manifest['corpus_sha256']
            or digest(directory / 'questions.jsonl') != manifest['questions_sha256']):
        raise ValueError('HotpotQA train questions/corpus identity changed; prepare a new version')
    rows = list(records(directory / 'questions.jsonl'))
    if (not rows or len(rows) != manifest['questions']
            or len({r['id'] for r in rows}) != len(rows)
            or len({question_key(r['query']) for r in rows}) != len(rows)):
        raise ValueError('invalid HotpotQA train questions')
    return rows, manifest


def prepare_questions(*, phase, profile, benchmark_dir, data, revision, coverage_policy,
                      protected_questions, environment):
    """Download only train; audit supporting text with one read-only corpus scan."""
    configure(environment)
    if phase not in {'download', 'prepare'} or coverage_policy not in {'complete', 'all'}:
        raise ValueError('PHASE=download/prepare; COVERAGE_POLICY=complete/all')
    base = ROOT / 'artifacts/datasets' / HOTPOT_SOURCE
    raw_dir = base / 'raw' / slug(profile)
    if phase == 'download':
        if data:
            raise ValueError('DATA is only used in prepare; download uses the pinned HF train split')
        from huggingface_hub import HfApi
        from search_comp.offline.downloads import snapshot as snapshot_download
        raw_dir.mkdir(parents=True, exist_ok=True)
        identity_file = raw_dir / 'download_manifest.json'
        previous = read_json(identity_file) if identity_file.exists() else None
        commit = previous['revision'] if previous and not revision else HfApi().dataset_info(REPO, revision=revision or 'main').sha
        if previous and previous['revision'] != commit:
            raise ValueError('download revision changed; use a new PROFILE')
        write_json(identity_file, dict(repo=REPO, revision=commit, split='train'))
        snapshot_download(REPO, repo_type='dataset', revision=commit,
                          allow_patterns=['distractor/train-*.parquet'], local_dir=raw_dir)
        files = sorted((raw_dir / 'distractor').glob('train-*.parquet'))
        if not files:
            raise ValueError('HF snapshot has no HotpotQA train shards')
        write_json(identity_file, dict(repo=REPO, revision=commit, split='train',
                   files={str(f.relative_to(raw_dir)): digest(f) for f in files}))
        return raw_dir

    from .benchmarks import offline_options
    from search_comp.workflows.offline_benchmark import prepared_questions, verify_index
    from search_comp.offline.index import LocalIndex
    root = path(benchmark_dir)
    dev, corpus = prepared_questions(root, 'hotpotqa')
    with LocalIndex(root / 'index.sqlite') as index:
        title_weight = index.manifest['title_weight']
    verify_index(offline_options('hotpotqa', root, title_weight=title_weight), corpus)
    source = path(data) if data else raw_dir / 'distractor'
    download = None
    if not data:
        download = read_json(raw_dir / 'download_manifest.json')
        actual = {str(f.relative_to(raw_dir)): digest(f) for f in sorted(source.glob('*.parquet'))}
        if (not actual or actual != download.get('files') or download.get('split') != 'train'
                or download.get('repo') != REPO):
            raise ValueError('HotpotQA train snapshot changed or incomplete; rerun download')
    output = base / 'questions' / slug(profile)
    if output.exists():
        raise FileExistsError(f'question profile exists; choose a new PROFILE: {output}')
    blocked_ids = {r['id'] for r in dev}
    blocked = {question_key(r['query']) for r in dev}
    protected = {}
    for filename in protected_questions:
        filename = path(filename)
        protected[str(filename)] = digest(filename)
        blocked.update(question_key(r.get('query', r.get('question', ''))) for r in records(filename))
    rows, wanted, seen, rejected = [], defaultdict(set), set(), Counter()
    seen_ids = set()
    for number, raw in enumerate(records(source), 1):
        if number % 10000 == 0:
            print(f'[hotpotqa train] parsed={number} eligible={len(rows)}', flush=True)
        row = hotpot_question(raw)
        if row['id'] in seen_ids:
            raise ValueError('duplicate HotpotQA train ID')
        seen_ids.add(row['id'])
        key = question_key(row['query'])
        if row['id'] in blocked_ids or key in blocked:
            rejected['protected_question'] += 1
            continue
        if key in seen:
            rejected['duplicate_question'] += 1
            continue
        seen.add(key)
        context = support_sentences(raw)
        supports = []
        for title, number in row['supporting_facts']:
            sentences = context.get(title, [])
            text = normalized(sentences[number]) if number < len(sentences) else ''
            pair = (normalized(title), text)
            supports.append(pair)
            wanted[pair[0]].add(text)
        rows.append((row, supports))
    found = defaultdict(set)
    with job(base / 'jobs' / stamp('prepare_questions'), 'prepare_hotpotqa_deepseek',
             dict(source=str(source), benchmark_dir=str(root), coverage_policy=coverage_policy)):
        with LocalIndex(root / 'index.sqlite') as index:
            for number, doc in enumerate(index.connection.execute('SELECT docid,title,text FROM documents'), 1):
                if number % 100000 == 0:
                    print(f'[hotpotqa coverage] scanned_documents={number} matched_supports={len(found)}', flush=True)
                title = normalized(doc['title'])
                if title not in wanted:
                    continue
                text = normalized(doc['text'])
                for sentence in wanted[title]:
                    if sentence and sentence in text:
                        found[(title, sentence)].add(doc['docid'])
        output.mkdir(parents=True)
        counts = Counter()
        with (output / 'questions.jsonl').open('x', encoding='utf-8') as target, \
                (output / 'coverage.jsonl').open('x', encoding='utf-8') as audit:
            for row, supports in rows:
                complete = bool(supports) and all(found[s] for s in supports)
                counts['complete' if complete else 'unconfirmed'] += 1
                gold = sorted({docid for s in supports for docid in found[s]})
                audit.write(json.dumps(dict(id=row['id'], complete=complete, gold_docids=gold,
                    matched_supports=sum(bool(found[s]) for s in supports), total_supports=len(supports)), ensure_ascii=False) + '\n')
                if not complete and coverage_policy == 'complete':
                    continue
                row.update(gold_docids=gold, coverage_complete=complete)
                target.write(json.dumps(row, ensure_ascii=False) + '\n')
                counts['selected'] += 1
        if not counts['selected']:
            raise ValueError('no eligible train questions; inspect coverage.jsonl and use a new PROFILE')
        write_json(output / 'manifest.json', dict(source=HOTPOT_SOURCE, benchmark='hotpotqa', split='train',
            questions=counts['selected'], questions_sha256=digest(output / 'questions.jsonl'),
            corpus_sha256=corpus['corpus_sha256'], benchmark_dir=str(root), title_weight=title_weight,
            source_data=str(source), source_files=source_fingerprint(source),
            download=download, coverage_policy=coverage_policy, coverage=dict(counts),
            coverage_sha256=digest(output / 'coverage.jsonl'), rejected=dict(rejected),
            protected_questions=protected, local_data_assertion=bool(data)))
    print(f'QUESTIONS_DIR={output}', flush=True)
    return output


def collect(**settings):
    """Independent launcher; share the official-read native teacher implementation."""
    from .trajectory_collection import collect as collect_trajectories
    return collect_trajectories(mode='official-read', teacher_protocol='native',
        prompt_data=None, tokenizer_path=settings['snippet_tokenizer_path'],
        topk=5, snippet_tokens=512, read_tokens=4096, retriever='bm25', **settings)
