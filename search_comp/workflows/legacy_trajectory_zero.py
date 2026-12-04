"""Versioned, offline migration of unknown legacy history counts to assumed zeros."""
from collections import Counter, defaultdict
import json
import shutil

from search_comp.data.collected import SOURCE
from search_comp.data.trajectory_quality import HISTORY_METRICS, LEGACY_ZERO_VERSION, error_counts
from search_comp.experiments.collection_history import fingerprint
from search_comp.experiments.runtime import digest, job, path, read_json, slug, write_json

PREPARED_FILES = ('train', 'validation', 'test', 'normalized', 'measurements', 'rejected')


def source_files(directory):
    if (directory / 'manifest.json').is_file():
        manifest = read_json(directory / 'manifest.json')
        if (directory / 'train.jsonl').is_file():
            if manifest.get('arguments', {}).get('source') != SOURCE:
                raise ValueError('prepared source must be locally collected BrowseComp-Plus trajectories')
            return 'prepared', manifest, 'manifest.json', PREPARED_FILES
        if (directory / 'verified.jsonl').is_file():
            if manifest.get('source') != SOURCE or not manifest.get('complete'):
                raise ValueError('judgment must be complete and have the collected source identity')
            for name in ('verified', 'scored'):
                filename = directory / f'{name}.jsonl'
                if filename.is_file() and digest(filename) != manifest.get(f'{name}_sha256'):
                    raise ValueError('judgment file fingerprint differs: ' + name)
            return 'judgment', manifest, 'manifest.json', ('verified', 'scored')
    if (directory / 'collection.json').is_file() and (directory / 'trajectories.jsonl').is_file():
        identity = read_json(directory / 'collection.json')
        if identity.get('source') != SOURCE:
            raise ValueError('collection source must be locally collected BrowseComp-Plus trajectories')
        return 'collection_snapshot', identity, 'collection.json', ('trajectories', 'failures')
    raise ValueError('DATASET_DIR requires a prepared, complete judgment, or collection directory')


def annotate_row(row, *, reason, source_sha256, line):
    """Fill the three unknown history counts together; retain measured errors and tokens."""
    cached = row.get('error_counts')
    full = 'protocol' in row or 'messages' in row or 'error_history' in row
    counts = error_counts(row) if full or not isinstance(cached, dict) else dict(cached)
    if (any(counts.get(name) is not None for name in HISTORY_METRICS)
            or isinstance(cached, dict) and any(cached.get(name) is not None for name in HISTORY_METRICS)):
        return row, False
    result = dict(row)
    result['legacy_error_assumption'] = dict(
        version=LEGACY_ZERO_VERSION, metrics=list(HISTORY_METRICS), reason=reason,
        source_sha256=source_sha256, source_line=line, history_sha256=fingerprint(row.get('error_history')))
    result['error_counts'] = dict(counts, **dict.fromkeys(HISTORY_METRICS, 0))
    sampling = row.get('error_sampling')
    if isinstance(sampling, dict) and sampling.get('metric') in HISTORY_METRICS:
        result['error_sampling'] = dict(sampling, bucket='0')
    if row.get('error_metric') in HISTORY_METRICS:
        result['error_bucket'] = '0'
    return result, True


def transform_file(source, target, reason, checksum):
    counts = Counter()
    with source.open('rb') as incoming, target.open('xb') as outgoing:
        for number, line in enumerate(incoming, 1):
            if not line.strip():
                outgoing.write(line)
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{source}:{number}: expected a JSON object')
            updated, changed = annotate_row(row, reason=reason, source_sha256=checksum, line=number)
            counts['rows'] += 1
            counts['annotated' if changed else 'unchanged'] += 1
            outgoing.write((json.dumps(updated, ensure_ascii=False) + '\n').encode() if changed else line)
    return dict(rows=counts['rows'], annotated=counts['annotated'], unchanged=counts['unchanged'])


def preparation_summary(directory, manifest):
    """Recount existing decisions; annotation never replays the original sampling recipe."""
    measurements = directory / 'measurements.jsonl'
    if not measurements.is_file():
        return None
    from search_comp.data.trajectory_quality import ErrorSampling
    policy = manifest.get('error_sampling') or ErrorSampling(metric='incorrect_count').record()
    metric = policy['metric']
    inputs, invalid = Counter(), Counter()
    groups = defaultdict(Counter)
    membership = {}
    for split in ('train', 'validation', 'test'):
        filename = directory / f'{split}.jsonl'
        if filename.is_file():
            with filename.open(encoding='utf-8-sig') as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        membership[(row.get('id'), row.get('question_id'))] = split
    bucket_policy = ErrorSampling(metric=metric, ratios=policy.get('ratios', {}))
    with measurements.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            bucket = bucket_policy.bucket(row.get('error_counts', {}).get(metric))
            inputs[bucket] += 1
            rejection = row.get('rejection', row.get('reason'))
            split = row.get('split') or membership.get((row.get('id'), row.get('question_id')))
            if not split and row.get('question_id') and rejection:
                arguments = manifest.get('arguments', {})
                if all(name in arguments for name in ('seed', 'val_fraction', 'test_fraction')):
                    from .trajectory_sampling import grouped_split
                    split = grouped_split(row['question_id'], arguments['seed'],
                                          arguments['val_fraction'], arguments['test_fraction'])
            if split not in {'train', 'validation', 'test'}:
                invalid[(bucket, rejection or 'missing_split')] += 1
                continue
            group = groups[(split, bucket)]
            group['input'] += 1
            if rejection is None:
                group['eligible'] += 1
                group['kept'] += 1
            elif rejection == 'error_bucket_sampled_out':
                group['eligible'] += 1
                group[rejection] += 1
            else:
                group[rejection] += 1
    return dict(policy=policy, selection_preserved=True,
                note='Counts relabeled with legacy zero assumptions; original selection was not resampled.',
                input_buckets=dict(sorted(inputs.items())),
                invalid=[dict(bucket=bucket, reason=reason, count=count)
                         for (bucket, reason), count in sorted(invalid.items())],
                splits=[dict(split=split, bucket=bucket, ratio=None, input=counts['input'],
                             eligible=counts['eligible'], kept=counts['kept'],
                             rejections={name: count for name, count in counts.items()
                                         if name not in {'input', 'eligible', 'kept'}})
                        for (split, bucket), counts in sorted(groups.items())])


def assume_legacy_zero(*, dataset_dir, profile, reason):
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('REASON must describe the user-supplied legacy zero assumption')
    source = path(dataset_dir)
    if source.is_file():
        if source.suffix != '.jsonl':
            raise ValueError('DATASET_DIR must be a dataset directory or its JSONL file')
        source = source.parent
    kind, manifest, manifest_name, names = source_files(source)
    output = source.parent / slug(profile)
    if output == source:
        raise ValueError('PROFILE must name a new sibling directory')
    files = [source / f'{name}.jsonl' for name in names if (source / f'{name}.jsonl').is_file()]
    inputs = {file.name: digest(file) for file in files}
    manifest_sha256 = digest(source / manifest_name)
    settings = dict(dataset_dir=str(source), profile=profile, reason=reason, kind=kind,
                    source_manifest_sha256=manifest_sha256, inputs=inputs)
    with job(output, 'assume_legacy_error_zero', settings):
        changes = {file.name: transform_file(file, output / file.name, reason, inputs[file.name]) for file in files}
        for file in files:
            if digest(file) != inputs[file.name]:
                raise ValueError('source changed during annotation: ' + str(file))
        if digest(source / manifest_name) != manifest_sha256:
            raise ValueError('source manifest changed during annotation')
        provenance = dict(version=LEGACY_ZERO_VERSION, source=str(source), kind=kind, reason=reason,
                          source_manifest_sha256=manifest_sha256, inputs=inputs, files=changes,
                          outputs={file.name: digest(output / file.name) for file in files},
                          selection_preserved=kind == 'prepared')
        result = dict(manifest, legacy_error_zero=provenance)
        if kind == 'judgment':
            for file in files:
                result[file.stem + '_sha256'] = digest(output / file.name)
        elif kind == 'prepared':
            result['arguments'] = dict(manifest.get('arguments', {}), output=str(output))
            previous = source / 'error_buckets.json'
            if previous.is_file():
                shutil.copyfile(previous, output / 'original_error_buckets.json')
            result.pop('error_buckets', None)
            summary = preparation_summary(output, result)
            provenance['preparation_summary_rebuilt'] = summary is not None
            if summary is not None:
                result['error_buckets'] = summary
                write_json(output / 'error_buckets.json', summary)
        else:
            # collection.json is hashed as the generation identity. Keep it exact.
            result = dict(manifest)
            previous = source / 'identity_history.json'
            if previous.is_file():
                shutil.copyfile(previous, output / previous.name)
        write_json(output / 'legacy_zero.json', provenance)
        write_json(output / manifest_name, result)
        for filename, counts in changes.items():
            print(f'{filename}: rows={counts["rows"]}; assumed_zero={counts["annotated"]}; unchanged={counts["unchanged"]}', flush=True)
        print(f'OUTPUT: {output}', flush=True)
    return output
