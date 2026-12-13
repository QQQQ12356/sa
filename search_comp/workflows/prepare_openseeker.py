#!/usr/bin/env python
"""Stream raw JSONL/Parquet into normalized, grouped, length-filtered JSONL.
No GPU or model weights are loaded. Run from the project root.
"""
from collections import Counter, defaultdict
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from search_comp.data.openseeker import normalize, encode, message_calls, VERSION
from search_comp.data.research import normalize_research, ADAPTER_VERSION
from search_comp.data.browsecomp_sft import REPO, SOURCE, SYSTEM_PROMPT_MODES, normalize_browsecomp_sft
from search_comp.data.question_overlap import QuestionIndex

MODELS = ['Qwen/Qwen3-4B-Thinking-2507', 'Qwen/Qwen3.5-4B']

from search_comp.data.selection import selection_from_args


def rows(path):
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            yield from batch.to_pylist()
    else:
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def stats(values):
    import numpy as np
    if not values:
        return {'n': 0}
    x = np.asarray(values)
    return dict(n=len(x), min=int(x.min()), max=int(x.max()), mean=float(x.mean()),
                **{f'p{p}': float(np.percentile(x, p)) for p in (50, 90, 95, 99)},
                **{f'over_{n}': int((x > n).sum()) for n in (8192, 16384, 32768, 65536)})


def prepared_length_statistics(directory, models):
    """Summarize saved lengths after all filtering, deduplication and sampling."""
    keys = [f'{model}/{kind}' for model in models for kind in ('total', 'observations', 'assistant')]
    combined = {key: [] for key in keys}
    splits = {}
    for split in ('train', 'validation', 'test'):
        values = {key: [] for key in keys}
        count = 0
        for row in rows(Path(directory) / f'{split}.jsonl'):
            count += 1
            for model in models:
                for kind in ('total', 'observations', 'assistant'):
                    values[f'{model}/{kind}'].append(row['lengths'][model][kind])
        splits[split] = dict(count=count, distributions={key: stats(v) for key, v in values.items()})
        for key, lengths in values.items():
            combined[key].extend(lengths)
    return dict(unit='tokens', scope='final retained trajectories after filtering, deduplication and sampling',
                all=dict(count=sum(s['count'] for s in splits.values()),
                         distributions={key: stats(v) for key, v in combined.items()}), splits=splits)


def initialize(models, offline, system_prompt_mode='normalized', recovery_policy='exclude'):
    global TOKENIZERS, SYSTEM_PROMPT_MODE, RECOVERY_POLICY
    SYSTEM_PROMPT_MODE = system_prompt_mode
    RECOVERY_POLICY = recovery_policy
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from transformers import AutoTokenizer
    TOKENIZERS = {m: AutoTokenizer.from_pretrained(m, local_files_only=offline) for m in models}


def measure(item):
    source, index, raw = item
    try:
        adapter = row_adapter(source.split('/')[0], globals().get('SYSTEM_PROMPT_MODE', 'normalized'))
        row = adapter(raw, source, index)
        lengths = {}
        for name, tok in TOKENIZERS.items():
            encoded = encode(row['messages'], tok, tools=row.get('tools'),
                             call_protocol=row.get('call_protocol', 'openseeker'),
                             recovery_supervision=row.get('recovery_supervision'),
                             system_prompt_mode=row.get('system_prompt_mode'))
            lengths[name] = dict(total=len(encoded['input_ids']),
                                 observations=sum(b-a for a,b in encoded['regions']),
                                 assistant=sum(v != -100 for v in encoded['labels']))
        row['lengths'] = lengths
        from search_comp.data.qwen_native import VERSION as NATIVE_VERSION
        from search_comp.data.tool_recovery import recovery_indices
        skipped = recovery_indices(row)
        calls = [c['function'] for m in row['messages'] for c in m.get('tool_calls', [])] if row.get(
            'protocol') == NATIVE_VERSION else [c for j, m in enumerate(row['messages']) if m['role'] == 'assistant' and j not in skipped
                 for c in message_calls(m, row.get('call_protocol', 'openseeker'))]
        facts = dict(roles=Counter(m['role'] for m in row['messages']),
                     tools=Counter(c['name'] for c in calls),
                     calls=len(calls), messages=len(row['messages']),
                     cjk=any('\u4e00' <= c <= '\u9fff' for c in row['question']),
                     sft_shard=row.get('sft_shard'), system_prompt_mode=row.get('system_prompt_mode'),
                     correctness=row['correctness'] or 'unspecified')
        return row, facts, None
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as e:
        from search_comp.data.trajectory_quality import METRICS, error_counts
        try:
            counts = error_counts(raw)
        except (ValueError, TypeError, KeyError, AttributeError):
            counts = dict.fromkeys(METRICS)
        return None, None, dict(source=source, index=index, id=raw.get('id'),
                                question_id=raw.get('question_id'), error_counts=counts, reason=str(e))


def dump(f, obj):
    f.write(json.dumps(obj, ensure_ascii=False) + '\n')

def row_adapter(source, system_prompt_mode='normalized'):
    from search_comp.data.collected import SOURCES as COLLECTED_SOURCES, normalize_collected
    if source in COLLECTED_SOURCES:
        return partial(normalize_collected, recovery_policy=globals().get('RECOVERY_POLICY', 'exclude'))
    if source == SOURCE:
        if isinstance(system_prompt_mode, dict):
            return partial(normalize_browsecomp_sft, **system_prompt_mode)
        return partial(normalize_browsecomp_sft, system_prompt_mode=system_prompt_mode)
    return {'research': normalize_research}.get(source, normalize)


def prepare_sft_input(raw, canonical, protected):
    messages = json.loads(raw['messages']) if isinstance(raw['messages'], str) else raw['messages']
    question = messages[1]['content']
    if protected.matches(question):
        return 'protected_question'
    if 'data_source' in raw:
        return None
    if canonical is None:
        raise ValueError('data.parquet requires SA_CANONICAL_QUESTIONS')
    matches = canonical.matches(question)
    if not matches or (len(matches) > 1 and matches[0][1] - matches[1][1] < 0.10):
        return 'unresolved_benchmark_question'
    match = matches[0][0]
    if protected.matches(match['query']):
        return 'protected_question'
    raw.update(canonical_question=match['query'], benchmark_question_id=match['id'])
    return None

def run(args):
    from search_comp.experiments.validation import ConfigError
    p = ConfigError()
    if args.workers < 1 or args.max_length < 1:
        p.error('workers and max-length must be positive')
    system_prompt_mode = getattr(args, 'system_prompt_mode', 'normalized')
    if system_prompt_mode not in SYSTEM_PROMPT_MODES or system_prompt_mode != 'normalized' and args.source != SOURCE:
        p.error('invalid SYSTEM_PROMPT_MODE for this source')
    prompt_options = system_prompt_mode
    if system_prompt_mode == 'by-shard':
        prompt_options = dict(system_prompt_mode=system_prompt_mode,
            main_prompt_mode=getattr(args, 'main_prompt_mode', 'official'),
            planner_prompt_mode=getattr(args, 'planner_prompt_mode', 'normalized'))
        if (prompt_options['main_prompt_mode'] not in SYSTEM_PROMPT_MODES - {'by-shard'}
                or prompt_options['planner_prompt_mode'] not in {'normalized', 'original'}):
            p.error('invalid MAIN_PROMPT_MODE/PLANNER_PROMPT_MODE')
    selection = selection_from_args(args)
    from search_comp.data.collected import SOURCES as COLLECTED_SOURCES
    from search_comp.data.trajectory_quality import sampling_from_args
    quality = sampling_from_args(args) if args.source in COLLECTED_SOURCES else None
    if not 0 <= args.val_fraction + args.test_fraction < 1 or min(args.val_fraction, args.test_fraction) < 0:
        p.error('invalid split fractions')
    # Validate tokenizer availability before creating output artifacts.
    if args.source == SOURCE:
        initialize(args.models, args.offline, prompt_options)
    else:
        if quality:
            initialize(args.models, args.offline, prompt_options, quality.recovery_policy)
        else:
            initialize(args.models, args.offline)
    if args.tokenizer and args.tokenizer not in args.models:
        p.error('requested tokenizer was not measured')
    if args.source == SOURCE:
        from search_comp.evaluation.benchmark_data import read_questions, sha256
        references = [*args.protected_questions]
        if args.canonical_questions:
            references.append(args.canonical_questions)
        reference_digests = {file: sha256(file) for file in references}
        canonical = (QuestionIndex(read_questions(args.canonical_questions), args.overlap_threshold)
                     if args.canonical_questions else None)
        protected = QuestionIndex(
            (row for file in args.protected_questions for row in read_questions(file)),
            args.overlap_threshold)
        if canonical is None and any(file.stem == 'data' for file in args.input):
            p.error('data.parquet requires SA_CANONICAL_QUESTIONS')
    args.output.mkdir(parents=True, exist_ok=False)
    counters = Counter(); roles = Counter(); tools = Counter(); correctness = Counter()
    sft_shards = Counter(); prompt_modes = Counter()
    protocols, native_systems, native_revisions = set(), set(), set()
    metrics = defaultdict(list); seen = set(); known_splits = {}
    # Preserve published validation questions, even if duplicated in train.
    for path in args.input:
        if path.stem in ('val', 'validation', 'test'):
            for i, raw in enumerate(rows(path)):
                try:
                    adapter = row_adapter(args.source, prompt_options)
                    key = adapter(raw, args.source, i)['question_id']
                    known_splits[key] = 'test' if path.stem == 'test' else 'validation'
                except (ValueError, KeyError, TypeError):
                    pass
    def items():
        n = 0
        for path in args.input:
            for i, raw in enumerate(rows(path)):
                if args.limit is not None and n >= args.limit:
                    return
                source = f'{args.source}/{path.name}'
                if args.source == SOURCE:
                    try:
                        reason = prepare_sft_input(raw, canonical, protected)
                    except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError) as error:
                        reason = f'invalid_source_row: {error}'
                    if reason:
                        counters['input'] += 1
                        counters[reason.split(':', 1)[0]] += 1
                        dump(handles['rejected'], dict(source=source, index=i, reason=reason))
                        n += 1
                        continue
                yield source, i, raw
                n += 1
    from search_comp.workflows.trajectory_sampling import TrajectorySampling
    staging = TrajectorySampling(args.output, quality, args) if quality else None
    handles = {n: (args.output / f'{n}.jsonl').open('w', encoding='utf-8') for n in
               ('normalized', 'train', 'validation', 'test', 'rejected', 'measurements')}
    try:
        with ProcessPoolExecutor(args.workers, initializer=initialize,
                                 initargs=(args.models, args.offline, prompt_options, quality.recovery_policy) if quality
                                 else (args.models, args.offline, prompt_options)) as pool:
            # Bounded chunks keep memory stable for multi-GB input.
            from itertools import islice
            stream = iter(items())
            while chunk := list(islice(stream, args.workers * 8)):
                for row, facts, error in pool.map(measure, chunk, chunksize=2):
                    counters['input'] += 1
                    if error:
                        counters['invalid'] += 1
                        if staging:
                            staging.observe(error['error_counts'], error['reason'])
                            error.update(error_metric=quality.metric,
                                         error_bucket=quality.bucket(error['error_counts'].get(quality.metric)))
                        dump(handles['rejected'], error)
                        dump(handles['measurements'], dict(error, rejection=error['reason']))
                        continue
                    dump(handles['normalized'], row)
                    protocols.add(row['protocol'])
                    if row.get('call_protocol') == 'qwen-native':
                        native_systems.add(row['messages'][0]['content'])
                        native_revisions.add(row.get('collection_revision'))
                    roles.update(facts['roles']); tools.update(facts['tools'])
                    correctness[facts['correctness']] += 1
                    if facts.get('sft_shard'):
                        sft_shards[facts['sft_shard']] += 1
                        prompt_modes[facts['system_prompt_mode']] += 1
                    counters['questions_with_cjk'] += facts['cjk']
                    for k in ('calls', 'messages'):
                        metrics[k].append(facts[k])
                    for model, lengths in row['lengths'].items():
                        for kind, count in lengths.items():
                            metrics[f'{model}/{kind}'].append(count)
                    key = row['question_id']
                    reason = selection.rejection(row)
                    if staging:
                        staging.observe(row['error_counts'])
                        staging.add(row, facts, reason)
                        continue
                    if not reason and key in seen:
                        reason = 'duplicate_question'
                    if reason:
                        counters[reason] += 1
                        dump(handles['rejected'], dict(id=row['id'], reason=reason, lengths=row['lengths']))
                    else:
                        seen.add(key)
                        u = int(hashlib.sha256(f'{args.seed}:{key}'.encode()).hexdigest()[:12], 16) / 16**12
                        split = known_splits.get(key) or ('test' if u < args.test_fraction else
                            'validation' if u < args.test_fraction + args.val_fraction else 'train')
                        counters[split] += 1; dump(handles[split], row)
                    dump(handles['measurements'], dict(id=row['id'], question_id=key,
                         lengths=row['lengths'], tools=facts['tools'], calls=facts['calls'], rejection=reason))
                if counters['input'] % 256 == 0:
                    print(dict(counters), flush=True)
        if staging:
            bucket_summary = staging.finish(handles, counters, dump)
            (args.output / 'error_buckets.json').write_text(
                json.dumps(bucket_summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    finally:
        if staging:
            staging.close()
        for f in handles.values():
            f.close()
    if len(protocols) > 1 or len(native_systems) > 1:
        raise ValueError('prepare one protocol and one native system/date per dataset version')
    manifest = dict(protocol=next(iter(protocols), VERSION), arguments={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                    counts=dict(counters), roles=dict(roles), tools=dict(tools), correctness=dict(correctness),
                    distributions={k:stats(v) for k,v in metrics.items()},
                    prepared_lengths=prepared_length_statistics(args.output, args.models), inputs=[])
    manifest['arguments']['input'] = [str(p.resolve()) for p in args.input]
    if args.source == 'research':
        manifest.update(adapter_version=ADAPTER_VERSION, training_only=True,
                        dataset_id='AmanPriyanshu/tool-reasoning-sft-RESEARCH-OpenSeeker-v1-Data',
                        note='Held-out demonstrations are not independent benchmark gold answers.')
    elif args.source == SOURCE:
        manifest.update(adapter_version='browsecomp-sft-v3', training_only=True,
                        system_prompt_mode=system_prompt_mode, dataset_id=REPO,
                        sft_shards=dict(sft_shards), prompt_modes=dict(prompt_modes),
                        question_references=reference_digests)
    from search_comp.data.collected import SOURCES as COLLECTED_SOURCES
    if args.source in COLLECTED_SOURCES:
        evidence = [json.loads((file.parent / 'manifest.json').read_text(encoding='utf-8')) for file in args.input]
        if staging.quality_filter:
            report = staging.quality_filter.summary()
            manifest['trajectory_quality_filter'] = report
            (args.output / 'trajectory_quality.json').write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        manifest.update(training_only=True, adapter_version='collected-teacher-v1',
                        error_sampling=quality.record(), error_buckets=bucket_summary,
                        prompt_modes=dict(Counter(e['collection_identity']['mode'] for e in evidence)),
                        collection_evidence=evidence,
                        note='Collected teacher demonstrations; exclude training-question overlaps in independent evaluation.')
    if native_systems:
        from search_comp.data.qwen_native import collection_environment, encoding_contract
        if args.source not in COLLECTED_SOURCES:
            raise ValueError('native browser preparation requires verified collected trajectories')
        manifest.update(native_system=next(iter(native_systems)),
                        adapter_version='collected-teacher-v2-native',
                        native_encoding={name: encoding_contract(tok) for name, tok in TOKENIZERS.items()},
                        native_environment=collection_environment(evidence, native_revisions))
    for path in args.input:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024), b''):
                h.update(block)
        manifest['inputs'].append(dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=h.hexdigest()))
    manifest['tokenizers'] = {m:dict(name=t.name_or_path, vocab_size=len(t),
        backend_sha256=hashlib.sha256(t.backend_tokenizer.to_str().encode()).hexdigest()) for m,t in TOKENIZERS.items()}
    (args.output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
