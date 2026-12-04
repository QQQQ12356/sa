"""Reproducible error counts, bucket retention and recovery supervision contracts."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR
import hashlib
import math
import re

METRICS = ('tool_recovery', 'incorrect_count', 'collection_fail_count', 'failure_count')
SPLITS = ('train', 'validation', 'test')
SUPERVISION_VERSION = 'mask-invalid-tool-calls-v1'
LEGACY_ZERO_VERSION = 'legacy-assumed-zero-v1'
HISTORY_METRICS = METRICS[1:]


def error_counts(row):
    """Unknown history stays unknown; tool recovery is validated from real feedback."""
    messages = row.get('messages', [])
    feedback = [m for m in messages if 'tool_call_error' in m]
    tool_count = None
    if feedback:
        from .tool_recovery import recovery_indices
        recovery_indices(row)
        tool_count = len(feedback)
    elif row.get('protocol') or row.get('api_history_version'):
        # This metric counts recovery feedback, not arbitrary browser error text.
        tool_count = 0
    declared = row.get('recovered_tool_errors')
    if declared is not None and (type(declared) is not int or declared != tool_count):
        raise ValueError('tool recovery count differs from validated feedback')
    result = dict.fromkeys(METRICS)
    result['tool_recovery'] = tool_count
    history = row.get('error_history') or {}
    if history.get('version') == 'attempt-history-v1' and history.get('complete'):
        from search_comp.experiments.collection_history import fingerprint
        outcomes = history.get('outcomes', [])
        attempt = history.get('before_attempt')
        if (type(attempt) is not int or attempt < 1 or row.get('collection_attempt') != attempt
                or [item.get('attempt') for item in outcomes] != list(range(1, attempt))
                or history.get('outcomes_sha256') != fingerprint(outcomes)
                or any(not item.get('failed') and item.get('verdict') not in (0, 1) for item in outcomes)):
            raise ValueError('invalid frozen error history')
        counts = history.get('counts', {})
        for name in METRICS[1:]:
            value = counts.get(name)
            if type(value) is not int or value < 0:
                raise ValueError('invalid error history count: ' + name)
            result[name] = value
        if (result['incorrect_count'] != sum(item.get('verdict') == 0 for item in outcomes)
                or result['collection_fail_count'] != sum(bool(item.get('failed')) for item in outcomes)
                or result['failure_count'] != result['incorrect_count'] + result['collection_fail_count']):
            raise ValueError('inconsistent failure_count')
    assumption = row.get('legacy_error_assumption')
    if assumption is not None and any(result[name] is None for name in HISTORY_METRICS):
        from search_comp.experiments.collection_history import fingerprint
        if (not isinstance(assumption, dict) or assumption.get('version') != LEGACY_ZERO_VERSION
                or assumption.get('metrics') != list(HISTORY_METRICS)
                or not isinstance(assumption.get('reason'), str) or not assumption['reason'].strip()
                or assumption.get('history_sha256') != fingerprint(row.get('error_history'))):
            raise ValueError('invalid or stale legacy zero assumption')
        # User-supplied compatibility values never replace a complete real history.
        for name in HISTORY_METRICS:
            if result[name] is None:
                result[name] = 0
    return result


@dataclass
class ErrorSampling:
    metric: str = 'tool_recovery'
    ratios: dict | None = None
    seed: int = 42
    splits: tuple = ('train',)
    recovery_policy: str = 'exclude'

    def __post_init__(self):
        if self.metric not in METRICS:
            raise ValueError('ERROR_METRIC must be one of ' + ', '.join(METRICS))
        if self.recovery_policy not in {'exclude', 'mask'}:
            raise ValueError('RECOVERY_POLICY must be exclude or mask')
        if type(self.seed) is not int:
            raise ValueError('SAMPLE_SEED must be an integer')
        if (not isinstance(self.splits, (tuple, list)) or not self.splits
                or any(not isinstance(name, str) for name in self.splits)
                or len(set(self.splits)) != len(self.splits) or set(self.splits) - set(SPLITS)):
            raise ValueError('ERROR_SAMPLE_SPLITS must contain unique train/validation/test names')
        if self.ratios is None:
            self.ratios = {}  # Empty means no bucket sampling; recovery exclusion still applies.
        if not isinstance(self.ratios, dict):
            raise ValueError('ERROR_KEEP_RATIOS must be a JSON object')
        tails = []
        exact = []
        for name, ratio in self.ratios.items():
            if (not isinstance(name, str) or not re.fullmatch(r'unknown|(?:0|[1-9][0-9]*)[+]?', name)
                    or type(ratio) not in (int, float) or not math.isfinite(ratio) or not 0 <= ratio <= 1):
                raise ValueError('invalid error bucket or retention ratio: ' + str(name))
            if name.endswith('+'):
                tails.append(int(name[:-1]))
            elif name != 'unknown':
                exact.append(int(name))
        if len(tails) > 1 or tails and any(value >= tails[0] for value in exact):
            raise ValueError('overlapping error buckets')

    def bucket(self, count):
        if count is None:
            return 'unknown'
        if type(count) is not int or count < 0:
            raise ValueError('error count must be a nonnegative integer or null')
        for key in self.ratios:
            if key.endswith('+') and count >= int(key[:-1]):
                return key
        return str(count)

    def ratio(self, bucket, split):
        if not self.ratios or split not in self.splits:
            return 1.0
        return self.ratios.get(bucket, 0.0)

    def quota(self, bucket, split, size):
        return int((Decimal(str(self.ratio(bucket, split))) * size).to_integral_value(rounding=ROUND_FLOOR))

    def rank(self, question_id):
        return hashlib.sha256(f'{self.seed}:{question_id}'.encode()).hexdigest()

    def record(self):
        return dict(version='error-sampling-v1', metric=self.metric, ratios=self.ratios,
                    seed=self.seed, splits=list(self.splits), recovery_policy=self.recovery_policy,
                    supervision=SUPERVISION_VERSION if self.recovery_policy == 'mask' else 'exclude-recovery-v1')


def sampling_from_args(args):
    return ErrorSampling(getattr(args, 'error_metric', 'tool_recovery'),
                         getattr(args, 'error_keep_ratios', None), getattr(args, 'sample_seed', 42),
                         getattr(args, 'error_sample_splits', ('train',)), getattr(args, 'recovery_policy', 'exclude'))


def validate_quality_manifest(manifest):
    """Reject unknown supervision versions before loading model weights."""
    record = manifest.get('error_sampling')
    if record is None:
        return  # Legacy prepared datasets exclude all recovery rows.
    if not isinstance(record, dict):
        raise ValueError('invalid prepared error sampling contract')
    policy = ErrorSampling(record.get('metric'), record.get('ratios'), record.get('seed'),
                           record.get('splits'), record.get('recovery_policy'))
    if record != policy.record():
        raise ValueError('prepared error sampling/supervision contract changed; rerun 40')
