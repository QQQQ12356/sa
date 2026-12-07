"""Select auditable MuSiQue train questions and collect native teacher traces."""
from collections import Counter
import json
import random

from search_comp.data.collected import MUSIQUE_SOURCE
from search_comp.data.openseeker import question_key
from search_comp.offline.data import records
from search_comp.offline.index import LocalIndex
from search_comp.offline.musique import (FILES, paragraph, prepared_environment, question,
    verify_download, verify_environment_index)
from .runtime import ROOT, configure, digest, job, path, read_json, slug, stamp, write_json


def load_questions(directory, corpus_manifest):
    directory = path(directory)
    manifest = read_json(directory / 'manifest.json')
    if (manifest.get('source') != MUSIQUE_SOURCE or manifest.get('benchmark') != 'musique' or
            manifest.get('split') != 'train' or
            manifest.get('corpus_sha256') != corpus_manifest['corpus_sha256'] or
            digest(directory / 'questions.jsonl') != manifest['questions_sha256']):
        raise ValueError('MuSiQue train questions/corpus identity changed; use a new PROFILE')
    rows = list(records(directory / 'questions.jsonl'))
    if (not rows or len(rows) != manifest['questions'] or len({r['id'] for r in rows}) != len(rows) or
            len({question_key(r['query']) for r in rows}) != len(rows) or
            any(r['hops'] not in manifest['hops'] or not r['answerable'] for r in rows)):
        raise ValueError('invalid MuSiQue train questions')
    return rows, manifest


def prepare_questions(*, profile, benchmark_dir, hops, coverage_policy, protected_questions,
                      selection, seed, limit, environment):
    configure(environment)
    if (not hops or any(type(h) is not int or h not in {2, 3, 4} for h in hops)
            or len(set(hops)) != len(hops)):
        raise ValueError('HOPS must be a nonempty unique list from [2,3,4]')
    if coverage_policy not in {'complete', 'all'} or selection not in {'original', 'shuffle'}:
        raise ValueError('COVERAGE_POLICY=complete/all; SELECTION=original/shuffle')
    if type(limit) is not int or limit < 0:
        raise ValueError('LIMIT must be nonnegative; 0 means all eligible questions')
    root = path(benchmark_dir)
    heldout, corpus = prepared_environment(root)
    index_manifest = verify_environment_index(root)
    downloaded = verify_download(root, 'data')
    # The corpus and questions must come from the same immutable source release.
    if downloaded['revision'] != corpus['assets']['revision']:
        raise ValueError('MuSiQue train and corpus revisions differ')
    base = ROOT / 'artifacts/datasets' / MUSIQUE_SOURCE
    output = base / 'questions' / slug(profile)
    if output.exists():
        raise FileExistsError('question profile exists; choose a new PROFILE')
    blocked_ids = {r['id'] for r in heldout}
    blocked = {question_key(r['query']) for r in heldout}
    protected = {}
    for filename in protected_questions:
        filename = path(filename)
        protected[str(filename)] = digest(filename)
        for row in records(filename):
            text = row.get('query', row.get('question'))
            if not isinstance(text, str) or not text.strip():
                raise ValueError('protected questions require nonempty query/question')
            blocked.add(question_key(text))
    rows, seen_ids, seen, rejected, counts, coverage = [], set(), set(), Counter(), Counter(), []
    with job(base / 'jobs' / stamp('prepare_questions'), 'prepare_musique_questions',
             dict(benchmark_dir=str(root), hops=hops, selection=selection, seed=seed, limit=limit,
                  coverage_policy=coverage_policy, protected_questions=protected)):
        with LocalIndex(root / 'index.sqlite') as index:
            for raw in records(root / 'raw' / FILES['train']):
                row = question(raw)
                if row['id'] in seen_ids:
                    raise ValueError('duplicate MuSiQue train ID')
                seen_ids.add(row['id'])
                if not row['answerable']:
                    rejected['unanswerable'] += 1
                    continue
                if row['hops'] not in hops:
                    rejected['hops'] += 1
                    continue
                key = question_key(row['query'])
                if row['id'] in blocked_ids or key in blocked:
                    rejected['protected_question'] += 1
                    continue
                if key in seen:
                    rejected['duplicate_question'] += 1
                    continue
                seen.add(key)
                found = []
                for item in raw['paragraphs']:
                    if not item['is_supporting']:
                        continue
                    expected = paragraph(item)
                    try:
                        doc = index.get(expected['id'])
                    except ValueError:
                        continue
                    if doc['title'] == expected['title'] and doc['text'] == expected['text']:
                        found.append(expected['id'])
                gold = sorted(set(found))
                complete = bool(row['supporting_facts']) and gold == row['supporting_facts']
                counts['complete' if complete else 'unconfirmed'] += 1
                coverage.append(dict(id=row['id'], complete=complete, gold_docids=gold,
                    matched_supports=len(gold), total_supports=len(row['supporting_facts'])))
                if not complete and coverage_policy == 'complete':
                    rejected['coverage'] += 1
                    continue
                rows.append(dict(row, gold_docids=gold, coverage_complete=complete))
        if selection == 'shuffle':
            random.Random(seed).shuffle(rows)
        available = len(rows)
        if limit:
            rows = rows[:limit]
        if not rows:
            raise ValueError('no eligible MuSiQue train questions')
        output.mkdir(parents=True)
        for name, values in [('questions', rows), ('coverage', coverage)]:
            with (output / f'{name}.jsonl').open('x', encoding='utf-8') as target:
                for row in values:
                    target.write(json.dumps(row, ensure_ascii=False) + '\n')
        write_json(output / 'manifest.json', dict(source=MUSIQUE_SOURCE, benchmark='musique', split='train',
            questions=len(rows), questions_sha256=digest(output / 'questions.jsonl'),
            corpus_sha256=corpus['corpus_sha256'], benchmark_dir=str(root),
            title_weight=index_manifest['title_weight'], download=downloaded, hops=sorted(hops),
            selection=selection, seed=seed, limit=limit, available_questions=available,
            hop_counts=dict(Counter(str(r['hops']) for r in rows)), coverage_policy=coverage_policy,
            coverage=dict(counts), coverage_sha256=digest(output / 'coverage.jsonl'),
            rejected=dict(rejected), protected_questions=protected))
    print(f'QUESTIONS_DIR={output}', flush=True)
    return output


def collect(**settings):
    from .trajectory_collection import collect as collect_trajectories
    return collect_trajectories(mode='official-read', teacher_protocol='native', question_dataset='musique',
        prompt_data=None, tokenizer_path=settings['snippet_tokenizer_path'],
        topk=5, snippet_tokens=512, read_tokens=4096, retriever='bm25', **settings)
