"""Read-only error bucket reports for collection, preparation and saved model scores."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from search_comp.data.trajectory_quality import ErrorSampling, HISTORY_METRICS, LEGACY_ZERO_VERSION, error_counts
from search_comp.evaluation.group_metrics import ScoreSummary
from search_comp.experiments.runtime import digest
from .render_dataset_html import resolve_sources


def records(filename):
    with filename.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_scores(directory):
    directory = Path(directory)
    folder = directory / 'results' if (directory / 'results').is_dir() else directory
    if (folder / 'per_question.json').is_file():
        filename = folder / 'per_question.json'
        rows = json.loads(filename.read_text(encoding='utf-8'))
    elif (folder / 'judge.jsonl').is_file():
        filename = folder / 'judge.jsonl'
        rows = list(records(filename))
    else:
        raise ValueError('SCORE_DIR requires per_question.json or judge.jsonl; point to a score/results directory')
    ids = [str(row['id']) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate score question IDs')
    summary = folder / 'summary.metrics.json'
    answer_scored = not (summary.is_file() and json.loads(summary.read_text(encoding='utf-8')).get(
        'score_mode') == 'retrieval-only')
    return rows, filename, answer_scored


def bucket_report(dataset, *, split='all', metric='tool_recovery', buckets=('0', '1', '2', '3+', 'unknown'),
                  score_dir=None):
    dataset = Path(dataset)
    if (not isinstance(buckets, (list, tuple)) or not buckets
            or any(not isinstance(name, str) for name in buckets) or len(set(buckets)) != len(buckets)):
        raise ValueError('BUCKETS must be a nonempty list of unique bucket names')
    policy = ErrorSampling(metric=metric, ratios=dict.fromkeys(buckets, 1.0))
    sources = resolve_sources(dataset, split)
    groups = defaultdict(lambda: ScoreSummary(answer_scored=None))
    by_id = {}
    assumed = Counter()
    conflicts = set()
    for filename in sources:
        for bucket in buckets:
            groups[(filename.stem, bucket)]
        for row in records(filename):
            counts = {}
            annotation = row.get('legacy_error_assumption') or {}
            try:
                recompute = annotation and any(name in row for name in ('protocol', 'messages', 'error_history'))
                counts = error_counts(row) if recompute else row.get('error_counts') or error_counts(row)
                bucket = policy.bucket(counts.get(metric))
            except (ValueError, TypeError, KeyError, AttributeError):
                bucket = 'unknown'
            groups[(filename.stem, bucket)].add(row)
            legacy = (metric in HISTORY_METRICS and counts.get(metric) == 0
                      and isinstance(annotation, dict) and annotation.get('version') == LEGACY_ZERO_VERSION
                      and not (row.get('error_history') or {}).get('complete'))
            assumed[(filename.stem, bucket)] += bool(legacy)
            qid = str(row.get('benchmark_question_id', row.get('id', '')))
            if qid in by_id and by_id[qid][0] != bucket:
                conflicts.add(qid)
            by_id[qid] = bucket, row.get('question', row.get('query')), bool(legacy)
    report = dict(version='error-bucket-report-v1', metric=metric, split=split,
                  sources=[dict(path=str(p.resolve()), sha256=digest(p)) for p in sources],
                  dataset=[dict(split=name, bucket=bucket, legacy_assumed_count=assumed[(name, bucket)], **summary.record())
                           for (name, bucket), summary in sorted(groups.items())])
    folder = dataset if dataset.is_dir() else dataset.parent
    prepared = folder / 'error_buckets.json'
    annotation_file = folder / 'legacy_zero.json'
    if annotation_file.is_file():
        report['legacy_zero_annotation'] = json.loads(annotation_file.read_text(encoding='utf-8'))
    if prepared.is_file():
        report['preparation'] = json.loads(prepared.read_text(encoding='utf-8'))
    if score_dir:
        scores, filename, answer_scored = load_scores(score_dir)
        scored = defaultdict(lambda: ScoreSummary(answer_scored=answer_scored))
        for bucket in buckets:
            scored[bucket]
        unmatched = 0
        assumed_scores = Counter()
        for row in scores:
            qid = str(row['id'])
            if qid in conflicts:
                raise ValueError('question has conflicting error buckets; choose one trajectory per question: ' + qid)
            bucket, question, legacy = by_id.get(qid, ('unknown', None, False))
            assumed_scores[bucket] += legacy
            unmatched += qid not in by_id
            if question and row.get('query') and question != row['query']:
                raise ValueError('score question text differs from dataset: ' + qid)
            scored[bucket].add(row)
        report.update(scores=[dict(bucket=bucket, legacy_assumed_count=assumed_scores[bucket], **summary.record())
                              for bucket, summary in sorted(scored.items())],
                      score_source=dict(path=str(filename.resolve()), sha256=digest(filename)),
                      unmatched_score_questions=unmatched, score_count=len(scores))
    return report


def write_report(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'error_buckets.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    columns = ('stage', 'split', 'bucket', 'input', 'eligible', 'kept', 'ratio', 'count',
               'correct', 'judged', 'unknown', 'accuracy', 'complete', 'reason', 'em', 'f1',
               'evidence_recall', 'gold_recall', 'metric', 'rejections', 'legacy_assumed_count')
    with (output / 'error_buckets.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in report['dataset']:
            writer.writerow(dict(stage='dataset', metric=report['metric'], **row))
        for row in report.get('scores', []):
            writer.writerow(dict(stage='model_score', metric=report['metric'], **row))
        preparation = report.get('preparation', {})
        metric = preparation.get('policy', {}).get('metric', 'unknown')
        for bucket, count in preparation.get('input_buckets', {}).items():
            writer.writerow(dict(stage='prepare_input', metric=metric, bucket=bucket, input=count))
        for row in preparation.get('splits', []):
            writer.writerow(dict(row, stage='prepare_split', metric=metric,
                                 rejections=json.dumps(row.get('rejections', {}), ensure_ascii=False)))
        for row in preparation.get('invalid', []):
            writer.writerow(dict(stage='prepare_invalid', metric=metric, **row))
    return output / 'error_buckets.json'
