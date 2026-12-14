"""Deterministic QA preparation rules, independent of judge and error sampling."""
from collections import Counter
import json

from .collected import explanation_citations
from .qa_registry import QA_SOURCES

LIMITS = ('search_calls', 'search_rounds', 'generated_tokens', 'duplicate_doc_ratio',
          'post_citation_search_calls', 'exact_answer_words')


def validate_filter(config, source):
    if not isinstance(config, dict):
        raise ValueError('TRAJECTORY_QUALITY_FILTER requires a JSON object')
    if not config:
        return
    if source not in {QA_SOURCES['nq'], QA_SOURCES['triviaqa']} or config.get('mode') not in ('audit', 'filter'):
        raise ValueError('TRAJECTORY_QUALITY_FILTER requires NQ or TriviaQA and mode audit or filter')
    unknown = config.keys() - {'mode', 'splits', 'exclude_ids'} - {'max_' + k for k in LIMITS}
    if unknown:
        raise ValueError(f'unknown trajectory filter fields: {sorted(unknown)}')
    for key in ('splits', 'exclude_ids'):
        values = config.get(key, [])
        if (not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f'{key} must be a list of unique nonempty strings')
    splits = config.get('splits', ['train'])
    if not splits or set(splits) - {'train', 'validation', 'test'}:
        raise ValueError('invalid trajectory filter splits')
    for key, value in config.items():
        if key == 'max_duplicate_doc_ratio':
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f'{key} must be in [0, 1]')
        elif key.startswith('max_') and (type(value) is not int or value < 0):
            raise ValueError(f'{key} must be a nonnegative integer')
    if config['mode'] == 'filter' and not (config.get('exclude_ids') or any(k.startswith('max_') for k in config)):
        raise ValueError('filter requires a limit or exclude_ids')


def trajectory_metrics(row):
    """Use native call batches. A teacher can only stop after the entire batch."""
    remaining = explanation_citations(row)
    executions = {e['tool_call_id']: e for e in row['tool_executions']}
    seen = set()
    calls = rounds = hits = 0
    complete_at = None
    for message in row['api_messages']:
        if message['role'] != 'assistant':
            continue
        before = calls
        for call in message.get('tool_calls') or []:
            execution = executions[call['id']]
            body = json.loads(execution['result'])
            if execution['name'] == 'search':
                calls += 1
                hits += len(body)
                for doc in body:
                    docid = str(doc['docid'])
                    seen.add(docid)
                    if doc.get('snippet', '').strip():
                        remaining.discard(docid)
            elif execution['name'] == 'get_document':
                remaining.discard(str(body['docid']))
                remaining.difference_update(body.get('context_docids', []))
        rounds += calls > before
        if not remaining and complete_at is None:
            complete_at = calls
    if complete_at is None or not hits:
        raise ValueError('expected validated native QA observations and citations')
    return dict(search_calls=calls, search_rounds=rounds, unique_doc_count=len(seen),
                duplicate_doc_ratio=(hits - len(seen)) / hits,
                post_citation_search_calls=calls - complete_at,
                generated_tokens=row.get('generated_tokens'),
                exact_answer_words=len(row['prediction'].split()))


class TrajectoryFilter:
    def __init__(self, config, source):
        validate_filter(config, source)
        self.config = config
        self.splits = set(config.get('splits', ['train']))
        self.excluded = set(config.get('exclude_ids', []))
        self.counts = Counter()
        self.matches = Counter()

    def evaluate(self, row, split, prior_reason):
        metrics = trajectory_metrics(row)
        flags = ['exclude_ids'] if row['id'] in self.excluded else []
        for key in LIMITS:
            limit = self.config.get('max_' + key)
            if limit is not None:
                value = metrics[key]
                if value is None:
                    flags.append('missing_' + key)
                elif value > limit:
                    flags.append('max_' + key)
        eligible = split in self.splits and not prior_reason
        reject = eligible and bool(flags) and self.config['mode'] == 'filter'
        self.counts['measured'] += 1
        self.counts['in_scope'] += int(eligible)
        self.counts['flagged'] += int(eligible and bool(flags))
        self.counts['rejected'] += int(reject)
        if eligible:
            self.matches.update(flags)
        return dict(metrics=metrics, flags=flags, in_scope=eligible, rejected=reject)

    def summary(self):
        return dict(version=1, config=self.config, counts=dict(self.counts), matches=dict(self.matches))
