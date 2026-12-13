"""Disk-backed staging keeps exact bucket quotas independent of input order and workers."""
from collections import Counter, defaultdict
import hashlib
import json
import sqlite3


def grouped_split(key, seed, val_fraction, test_fraction):
    u = int(hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest()[:12], 16) / 16**12
    return 'test' if u < test_fraction else 'validation' if u < test_fraction + val_fraction else 'train'


class TrajectorySampling:
    def __init__(self, output, policy, args):
        from search_comp.data.trajectory_filter import TrajectoryFilter
        config = getattr(args, 'trajectory_quality_filter', None)
        self.quality_filter = TrajectoryFilter(config, args.source) if config else None
        self.filename = output / '.sampling.sqlite'
        self.db = sqlite3.connect(self.filename)
        self.db.execute('CREATE TABLE candidates (qid TEXT, priority TEXT, payload TEXT, facts TEXT, reason TEXT)')
        self.policy, self.args = policy, args
        self.inputs = Counter()
        self.invalid = Counter()

    def observe(self, counts, reason=None):
        bucket = self.policy.bucket(counts.get(self.policy.metric))
        self.inputs[bucket] += 1
        if reason:
            self.invalid[(bucket, reason)] += 1

    def add(self, row, facts, reason):
        if self.quality_filter:
            split = grouped_split(row['question_id'], self.args.seed, self.args.val_fraction, self.args.test_fraction)
            decision = self.quality_filter.evaluate(row, split, reason)
            facts = dict(facts, trajectory_quality=decision)
            if decision['rejected']:
                reason = 'trajectory_quality_filtered'
        # Native templates may render argument dictionaries in insertion order.
        # Preserve that order so staging cannot change the measured input tokens.
        payload = json.dumps(row, ensure_ascii=False)
        count = row['error_counts']['tool_recovery']
        # Prefer fewer recovered calls, then immutable content; input paths never break ties.
        priority = f'{count if count is not None else 10**12:012d}:' + hashlib.sha256(payload.encode()).hexdigest()
        self.db.execute('INSERT INTO candidates VALUES (?,?,?,?,?)',
                        (row['question_id'], priority, payload, json.dumps(facts), reason))

    def finish(self, handles, counters, dump):
        self.db.execute('CREATE INDEX candidate_order ON candidates(qid,priority)')
        self.db.commit()
        groups = defaultdict(list)
        summaries = defaultdict(Counter)
        decisions = {}
        seen = set()
        for number, key, payload, facts, reason in self.db.execute(
                'SELECT rowid,qid,payload,facts,reason FROM candidates ORDER BY qid,priority'):
            row = json.loads(payload)
            split = grouped_split(key, self.args.seed, self.args.val_fraction, self.args.test_fraction)
            count = row['error_counts'][self.policy.metric]
            bucket = self.policy.bucket(count)
            summary = summaries[(split, bucket)]
            summary['input'] += 1
            if not reason and key in seen:
                reason = 'duplicate_question'
            if reason:
                summary[reason] += 1
                decisions[number] = (split, bucket, reason)
            else:
                seen.add(key)
                summary['eligible'] += 1
                groups[(split, bucket)].append((self.policy.rank(key), key, number))
        for (split, bucket), group in groups.items():
            quota = self.policy.quota(bucket, split, len(group))
            for index, (_, key, number) in enumerate(sorted(group)):
                reason = None if index < quota else 'error_bucket_sampled_out'
                decisions[number] = (split, bucket, reason)
                summaries[(split, bucket)]['kept' if reason is None else reason] += 1
        # Stable question order also stabilizes output file fingerprints.
        for number, payload, facts in self.db.execute(
                'SELECT rowid,payload,facts FROM candidates ORDER BY qid,priority'):
            row, facts = json.loads(payload), json.loads(facts)
            split, bucket, reason = decisions[number]
            detail = dict(id=row['id'], question_id=row['question_id'], split=split,
                          error_counts=row['error_counts'], error_bucket=bucket,
                          error_metric=self.policy.metric, rejection=reason, lengths=row['lengths'],
                          tools=facts['tools'], calls=facts['calls'])
            if self.quality_filter:
                detail['trajectory_quality'] = facts['trajectory_quality']
            dump(handles['measurements'], detail)
            if reason:
                counters[reason] += 1
                dump(handles['rejected'], detail)
            else:
                row['error_sampling'] = dict(metric=self.policy.metric, bucket=bucket, split=split)
                counters[split] += 1
                dump(handles[split], row)
        split_summary = []
        for (split, bucket), counts in sorted(summaries.items()):
            rejections = {name: count for name, count in counts.items() if name not in {'input', 'eligible', 'kept'}}
            split_summary.append(dict(split=split, bucket=bucket, ratio=self.policy.ratio(bucket, split),
                                      input=counts['input'], eligible=counts['eligible'], kept=counts['kept'],
                                      rejections=rejections))
        return dict(policy=self.policy.record(), input_buckets=dict(sorted(self.inputs.items())),
                    invalid=[dict(bucket=bucket, reason=reason, count=count)
                             for (bucket, reason), count in sorted(self.invalid.items())],
                    splits=split_summary)

    def close(self):
        self.db.close()
        self.filename.unlink(missing_ok=True)
