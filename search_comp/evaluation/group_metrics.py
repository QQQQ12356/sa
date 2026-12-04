"""Group existing per-question scores without rerunning generation or judging."""
from collections import Counter
import json
import math


def score_label(row):
    if row.get('judge_error') or row.get('score_source') == 'judge_error':
        return None
    for name in ('judge_score', 'score', 'correct'):
        value = row.get(name)
        if type(value) is bool:
            return int(value)
        if type(value) in (int, float) and value in (0, 1):
            return int(value)
    return None


class ScoreSummary:
    """Constant-memory counts and means; missing judgments stay in the denominator."""
    def __init__(self, *, answer_scored=True):
        self.answer_scored = answer_scored
        self.count = self.correct = self.judged = 0
        self.has_score = False
        self.totals, self.measured = Counter(), Counter()

    def add(self, row):
        self.count += 1
        self.has_score |= any(name in row for name in ('judge_score', 'score', 'correct', 'judge_error'))
        label = score_label(row) if self.answer_scored is not False else None
        self.judged += label is not None
        self.correct += label == 1
        for name in ('em', 'f1', 'evidence_recall', 'gold_recall'):
            value = row.get(name)
            if type(value) in (int, float) and math.isfinite(value):
                self.totals[name] += value
                self.measured[name] += 1

    def record(self):
        scored = self.has_score if self.answer_scored is None else self.answer_scored
        return dict(count=self.count, correct=self.correct, judged=self.judged,
                    unknown=self.count - self.judged,
                    accuracy=self.correct / self.count if self.count and scored else None,
                    complete=bool(scored and self.judged == self.count),
                    **{name: total / self.measured[name] for name, total in self.totals.items()})


def summarize_scores(rows, *, answer_scored=True):
    summary = ScoreSummary(answer_scored=answer_scored)
    for row in rows:
        summary.add(row)
    return summary.record()


def training_groups(rows, report, *, answer_scored=True):
    trained = set(report.get('train_ids', [key for key, match in report.get('matches', {}).items()
                                          if match.get('method') == 'exact']))
    groups = {name: ScoreSummary(answer_scored=answer_scored) for name in ('all', 'train', 'non_train')}
    for row in rows:
        groups['all'].add(row)
        groups['train' if str(row['id']) in trained else 'non_train'].add(row)
    return dict(mode=report.get('mode', 'filter'), membership='exact training question identity',
                groups={name: summary.record() for name, summary in groups.items()})


def add_training_groups(summary, details, report_path, *, answer_scored=True):
    if report_path:
        report = json.loads(report_path.read_text(encoding='utf-8'))
        summary['training_overlap'] = training_groups(details, report, answer_scored=answer_scored)
