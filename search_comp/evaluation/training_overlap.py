"""Audit the actual training split before generating benchmark predictions."""
import hashlib
import json

from search_comp.data.openseeker import question_key
from search_comp.data.question_overlap import QuestionIndex
from search_comp.evaluation.benchmark_data import read_questions
from search_comp.experiments.runtime import digest


def audit_training_overlap(questions_file, train_file, expected_digest, threshold):
    index = QuestionIndex(read_questions(questions_file), threshold)
    question_ids = {question_key(row['query']): str(row['id']) for row in index.questions}
    matches = {}
    train_ids = set()
    rows = 0
    fingerprint = hashlib.sha256()
    with train_file.open("rb") as stream:
        for line in stream:
            fingerprint.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            if row.get('question_id') in question_ids:
                target_id = question_ids[row['question_id']]
                train_ids.add(target_id)
                matches.setdefault(target_id, dict(train_id=row['id'], score=1.0, method='question_id'))
            for question in dict.fromkeys((row["question"], row.get("original_question"))):
                if not question:
                    continue
                for target, score, method in index.matches(question):
                    key = str(target["id"])
                    if method == "exact":
                        train_ids.add(key)
                    if key not in matches or score > matches[key]["score"]:
                        matches[key] = dict(train_id=row["id"], score=score, method=method)
    actual_digest = fingerprint.hexdigest()
    if actual_digest != expected_digest:
        raise ValueError("训练 JSONL 与实验指纹不一致；请恢复训练时的文件")
    return dict(train_file=str(train_file), train_sha256=actual_digest, train_rows=rows,
                questions_file=str(questions_file), questions_sha256=digest(questions_file),
                threshold=threshold, benchmark_questions=len(index.questions),
                excluded_ids=sorted(matches), train_ids=sorted(train_ids), matches=matches)


def select_questions(rows, limit, overlap_report=None, *, question_selection=None,
                     benchmark=None, questions_sha256=None):
    excluded = set()
    mode = 'off'
    if overlap_report:
        with overlap_report.open(encoding="utf-8") as stream:
            report = json.load(stream)
        mode = report.get('mode', 'filter')  # Legacy reports always excluded overlaps.
        if mode not in {'filter', 'off', 'train'}:
            raise ValueError('invalid overlap report mode')
        if mode == 'filter':
            excluded = set(report['excluded_ids'])
        elif mode == 'train':
            trained = set(report.get('train_ids', ()))
            excluded = {str(row['id']) for row in rows} - trained
    if question_selection:
        from .question_selection import select_fixed_questions

        return select_fixed_questions(rows, question_selection, benchmark=benchmark,
                                      questions_sha256=questions_sha256, limit=limit, excluded=excluded, scope=mode)
    if overlap_report:
        rows = [row for row in rows if str(row["id"]) not in excluded]
        if not rows:
            raise ValueError("选题后无可评测题目；请检查 OVERLAP 和 overlap.json")
    return rows[:limit] if limit > 0 else rows
