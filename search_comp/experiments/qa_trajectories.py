"""Train-only QA selection, shared native collection and leakage guards."""
import random
from pathlib import Path

from search_comp.data.openseeker import question_key
from search_comp.data.qa_registry import DATASETS, FORMAT, QA_SOURCES
from search_comp.offline.data import records
from search_comp.offline.qa import prepared_environment, verify_environment_index, write_rows
from .runtime import ROOT, configure, digest, job, path, read_json, slug, stamp, write_json


def load_questions(directory, corpus_manifest):
    directory = path(directory)
    manifest = read_json(directory / 'manifest.json')
    dataset = corpus_manifest['benchmark']
    if (manifest.get('format') != FORMAT or manifest.get('benchmark') != dataset or
            manifest.get('source') != QA_SOURCES[dataset] or manifest.get('split') != 'train' or
            manifest.get('corpus_sha256') != corpus_manifest['corpus_sha256'] or
            manifest.get('protected_sha256') != corpus_manifest['protected_sha256'] or
            manifest.get('train_sha256') != corpus_manifest['train_sha256'] or
            digest(directory / 'questions.jsonl') != manifest.get('questions_sha256')):
        raise ValueError('QA train profile/corpus/protected identity changed')
    if manifest.get('association_guard_sha256') != corpus_manifest.get('association_guard_sha256'):
        raise ValueError('QA association guard identity changed')
    root = path(manifest['benchmark_dir'])
    _, current = prepared_environment(root, dataset)
    if any(current[key] != corpus_manifest[key] for key in ('corpus_sha256', 'train_sha256', 'protected_sha256')):
        raise ValueError('QA profile points to a different environment')
    allowed = {r['id']: r for r in records(root / 'prepared/train.jsonl')}
    rows = list(records(directory / 'questions.jsonl'))
    if (not rows or len(rows) != manifest['questions'] or
            len({r['id'] for r in rows}) != len(rows) or
            len({question_key(r['query']) for r in rows}) != len(rows) or
            any(allowed.get(r['id']) != r for r in rows)):
        raise ValueError('QA selected questions must be unmodified train members')
    from search_comp.data.musique_associations import AssociationMatcher, load_exclusions
    matcher = AssociationMatcher(load_exclusions(root, required=dataset == 'nq'))
    if any(matcher.matches(row, dataset) for row in rows):
        raise ValueError('QA train selection contains MuSiQue held-out seed questions; select a new PROFILE')
    return rows, manifest


def prepare_questions(*, dataset, profile, benchmark_dir, protected_questions,
                      selection, seed, limit, environment):
    configure(environment)
    if dataset not in DATASETS or selection not in {'original', 'shuffle'}:
        raise ValueError('invalid QA dataset or SELECTION')
    if type(limit) is not int or limit < 0:
        raise ValueError('LIMIT must be nonnegative; 0 means all')
    root = path(benchmark_dir)
    _, manifest = prepared_environment(root, dataset)
    from search_comp.data.musique_associations import AssociationMatcher, load_exclusions
    guard = load_exclusions(root, required=dataset == 'nq')
    matcher = AssociationMatcher(guard)
    index = verify_environment_index(root, dataset)
    blocked, protected = set(), {}
    for filename in protected_questions:
        filename = path(filename)
        protected[str(filename)] = digest(filename)
        for row in records(filename):
            query = row.get('query', row.get('question'))
            if not isinstance(query, str) or not query.strip():
                raise ValueError('protected rows require query/question')
            blocked.add(question_key(query))
    rows = [r for r in records(root / 'prepared/train.jsonl')
            if question_key(r['query']) not in blocked and not matcher.matches(r, dataset)]
    if selection == 'shuffle':
        random.Random(seed).shuffle(rows)
    available = len(rows)
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError('no eligible QA train questions')
    base = ROOT / 'artifacts/datasets' / QA_SOURCES[dataset]
    output = base / 'questions' / slug(profile)
    if output.exists():
        raise FileExistsError('question profile exists; choose a new PROFILE')
    with job(base / 'jobs' / stamp('prepare_questions'), 'prepare_qa_questions',
             dict(dataset=dataset, benchmark_dir=str(root), selection=selection, seed=seed, limit=limit)):
        output.mkdir(parents=True)
        write_rows(output / 'questions.jsonl', rows)
        write_json(output / 'manifest.json', dict(format=FORMAT, source=QA_SOURCES[dataset],
            benchmark=dataset, benchmark_dir=str(root), split='train', questions=len(rows),
            questions_sha256=digest(output / 'questions.jsonl'), corpus_sha256=manifest['corpus_sha256'],
            train_sha256=manifest['train_sha256'], protected_sha256=manifest['protected_sha256'],
            title_weight=index['title_weight'], selection=selection, seed=seed, limit=limit,
            available_questions=available, protected_questions=protected,
            **({'association_guard_sha256': manifest['association_guard_sha256']}
               if manifest.get('association_guard_sha256') else {})))
    print(f'QUESTIONS_DIR={output}', flush=True)
    return output


def collect(*, dataset, allow_visit=True, **settings):
    from .trajectory_collection import collect as collect_trajectories
    return collect_trajectories(mode='official', allow_visit=allow_visit,
        teacher_protocol='native', question_dataset=dataset,
        prompt_data=None, tokenizer_path=settings['snippet_tokenizer_path'],
        topk=5, snippet_tokens=512, read_tokens=4096, **settings)


def collection_isolation(inputs, source):
    """Recheck membership before tokenization; freeze every held-out question key."""
    from search_comp.data.musique_associations import load_exclusions, merge_guards
    protected, snapshots, guards = set(), [], []
    for filename in inputs:
        filename = path(filename)
        verified = read_json(filename.parent / 'manifest.json')
        identity = verified['collection_identity']
        selected = identity.get('question_manifest', {})
        if selected.get('format') != FORMAT:
            if source in {QA_SOURCES[n] for n in DATASETS if n != 'hotpotqa'}:
                raise ValueError('QA source requires a verified train selection')
            if selected.get('split') == 'train' and source in {QA_SOURCES['hotpotqa'], QA_SOURCES['musique']}:
                root = path(identity['benchmark_dir'])
                if source == QA_SOURCES['musique']:
                    from search_comp.offline.musique import prepared_environment as legacy_environment
                    heldout, legacy = legacy_environment(root)
                else:
                    from search_comp.workflows.offline_benchmark import prepared_questions
                    heldout, legacy = prepared_questions(root, 'hotpotqa')
                protected.update(question_key(r['query']) for r in heldout)
                guard = load_exclusions(root)
                if guard:
                    guards.append(guard)
                for extra, checksum in selected.get('protected_questions', {}).items():
                    if digest(path(extra)) != checksum:
                        raise ValueError('additional protected questions changed')
                    protected.update(question_key(r.get('query', r.get('question'))) for r in records(path(extra)))
                snapshots.append(dict(benchmark=legacy['benchmark'], split=legacy['split'],
                                      questions_sha256=legacy['questions_sha256']))
            continue
        root = path(identity['benchmark_dir'])
        dataset = selected['benchmark']
        guard = load_exclusions(root, required=dataset == 'nq')
        if guard:
            guards.append(guard)
        _, manifest = prepared_environment(root, dataset)
        if source != QA_SOURCES[dataset]:
            raise ValueError('QA collection dataset/source mismatch')
        rows, current = load_questions(identity['questions_dir'], manifest)
        if current != selected:
            raise ValueError('collection train profile changed')
        allowed = {r['id']: r for r in rows}
        for row in records(filename):
            original = allowed.get(row.get('benchmark_question_id'))
            if (not original or row.get('upstream_split') != 'train' or
                    row.get('question') != original['query'] or row.get('answer') != original['answer']):
                raise ValueError('verified QA trajectory is not a selected train question')
            if row.get('original_nq_ids', []) != original.get('original_nq_ids', []):
                raise ValueError('verified NQ original source IDs changed')
        protected.update(question_key(r['query']) for r in records(root / 'prepared/protected.jsonl'))
        for extra, checksum in selected['protected_questions'].items():
            if digest(path(extra)) != checksum:
                raise ValueError('additional protected questions changed')
            protected.update(question_key(r.get('query', r.get('question'))) for r in records(path(extra)))
        snapshots.append(dict(benchmark=dataset, split=manifest['split'],
                              protected_sha256=manifest['protected_sha256'],
                              questions_sha256=manifest['questions_sha256']))
    if not snapshots:
        return None
    isolation = dict(version='qa-isolation-v1', protected_question_keys=sorted(protected), snapshots=snapshots)
    if guards:
        isolation['association_guard'] = merge_guards(guards)
        protected.update(isolation['association_guard']['protected_question_keys'])
        isolation['protected_question_keys'] = sorted(protected)
    return isolation


def validate_isolation(directory, manifest):
    isolation = manifest.get('isolation')
    if not isolation:
        return
    blocked = set(isolation['protected_question_keys'])
    from search_comp.data.musique_associations import AssociationMatcher, merge_guards
    guard = merge_guards([isolation.get('association_guard')])
    matcher = AssociationMatcher(guard)
    dataset = 'nq' if manifest.get('arguments', {}).get('source') == QA_SOURCES['nq'] else None
    for row in records(path(directory) / 'train.jsonl'):
        if question_key(row['question']) in blocked:
            raise ValueError('training question overlaps protected benchmark questions')
        if matcher.matches(row, dataset):
            raise ValueError('training question overlaps MuSiQue held-out single-hop associations')


def score_answers(questions, predictions, output, *, benchmark=None, judge=None, nq_judge=None, attempts=3, preflight=True):
    """Answer-only EM/F1, best matching accepted alias, all questions in denominator."""
    from search_comp.evaluation.em_f1 import compute_em, compute_f1
    from search_comp.offline.browsecomp_plus import extract_exact_answer
    details = []
    if not questions or any(not r.get('answer') for r in questions):
        raise ValueError('QA scoring requires a nonempty labeled held-out split')
    for row in questions:
        prediction = predictions.get(row['id'], {})
        completed = prediction.get('status') == 'completed'
        text = prediction.get('final_response', '') if completed else ''
        try:
            answer = extract_exact_answer(text) if text.strip() else ''
        except ValueError:
            answer = ''
        aliases = [row['answer'], *row.get('answer_aliases', [])]
        details.append(dict(id=row['id'], prediction=answer, completed=completed,
            em=max(compute_em(answer, a) for a in aliases) if answer else 0.0,
            f1=max(compute_f1(answer, a) for a in aliases) if answer else 0.0))
    summary = dict(metric='answer-only alias-max EM/F1 (fractions 0..1)',
                em=sum(r['em'] for r in details) / len(details),
                f1=sum(r['f1'] for r in details) / len(details), count=len(details), complete=True)

    if nq_judge is not None:
        if judge is not None or benchmark not in (None, 'nq'):
            raise ValueError('nq_judge requires NQ and cannot be combined with judge')
        benchmark, judge = 'nq', nq_judge
    if judge is not None:
        from search_comp.data.qa_registry import ALIAS_JUDGE_DATASETS
        if benchmark not in ALIAS_JUDGE_DATASETS:
            raise ValueError('Answer judging requires NQ or TriviaQA')
        from search_comp.offline.scoring import score_answer_equivalence
        summary.update(score_answer_equivalence(
            questions, {r['id']: r for r in details}, Path(output), judge,
            attempts, preflight, benchmark=benchmark))
    write_json(Path(output) / 'per_question.json', details)
    return summary
