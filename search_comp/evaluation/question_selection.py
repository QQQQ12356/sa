"""Portable ordered question selections, independent of model and training ownership."""
import json
import re

from search_comp.data.qa_registry import QA_BENCHMARKS
from search_comp.experiments.runtime import digest, path, read_json

SELECTION_BENCHMARKS = {"browsecomp-plus"} | QA_BENCHMARKS
VERSION = "question-selection-v1"


def checked_ids(values):
    if not isinstance(values, list) or not values:
        raise ValueError("selected_ids must be a nonempty list")
    if any(type(value) not in (str, int) or not str(value).strip() for value in values):
        raise ValueError("selected_ids must contain nonempty string or integer IDs")
    ids = [str(value) for value in values]
    if len(set(ids)) != len(ids):
        raise ValueError("selected_ids contains duplicate IDs")
    return ids


def load_selection(filename, benchmark=None, questions_sha256=None):
    record = read_json(filename)
    if (not isinstance(record, dict) or record.get("version") != VERSION
            or not isinstance(record.get("benchmark"), str)
            or record["benchmark"] not in SELECTION_BENCHMARKS):
        raise ValueError("unsupported question selection version or benchmark")
    record["selected_ids"] = checked_ids(record.get("selected_ids"))
    for name in ("questions_sha256", "source_manifest_sha256"):
        if not isinstance(record.get(name), str) or not re.fullmatch("[0-9a-f]{64}", record[name]):
            raise ValueError("invalid question selection fingerprint: " + name)
    if benchmark is not None and record["benchmark"] != benchmark:
        raise ValueError("question selection benchmark differs")
    if questions_sha256 is not None and record["questions_sha256"] != questions_sha256:
        raise ValueError("question selection questions_sha256 differs from benchmark")
    return record


def selection_prefix(ids, limit):
    if limit == -1:
        return ids
    if limit <= 0:
        raise ValueError("QUESTION_SELECTION requires LIMIT=-1 or a positive total")
    return ids[:limit]


def extend_selection(selection, previous_ids):
    """Append unseen IDs in file order, retaining only the completed old prefix."""
    previous = checked_ids(previous_ids)
    seen = set(previous)
    return previous + [key for key in selection["selected_ids"] if key not in seen]


def autofill_selection(previous_dir, previous, benchmark_dir, limit):
    """Freeze completed IDs followed by eligible unseen rows in dataset order."""
    from search_comp.evaluation.training_overlap import select_questions
    from search_comp.workflows.offline_benchmark import prepared_questions

    manifest = read_json(previous_dir / "results/manifest.json")
    benchmark = previous["benchmark"]
    rows, prepared = prepared_questions(path(benchmark_dir), benchmark)
    if prepared["questions_sha256"] != manifest["questions_sha256"]:
        raise ValueError("自动补题的题库指纹与原评测不一致")
    report = previous_dir / "overlap.json" if "overlap_report_sha256" in previous else None
    eligible = select_questions(rows, -1, report)
    candidates = checked_ids([row["id"] for row in eligible])
    completed = checked_ids(manifest["selected_ids"])
    if not set(completed).issubset(candidates):
        raise ValueError("原评测题目不在当前可评测范围内")
    ids = extend_selection({"selected_ids": candidates}, completed)
    selected = selection_prefix(ids, limit)
    if len(selected) <= len(completed):
        raise ValueError("没有新增题目；请调高 LIMIT 或检查可用题目是否已用完")
    return dict(version=VERSION, benchmark=benchmark, selected_ids=selected,
                questions_sha256=prepared["questions_sha256"],
                source_evaluation_dir=str(previous_dir),
                source_manifest_sha256=previous["engine_manifest_sha256"],
                selection_mode="autofill")


def select_fixed_questions(rows, filename, *, benchmark, questions_sha256, limit, excluded=(), scope='filter'):
    selection = load_selection(filename, benchmark, questions_sha256)
    ids = selection_prefix(selection["selected_ids"], limit)
    by_id = {}
    for row in rows:
        key = str(row["id"])
        if key in by_id:
            raise ValueError("benchmark contains duplicate question ID: " + key)
        by_id[key] = row
    missing = [key for key in ids if key not in by_id]
    if missing:
        raise ValueError("question selection IDs missing from benchmark: " + ", ".join(missing))
    excluded = {str(value) for value in excluded}
    conflicts = [key for key in ids if key in excluded]
    if conflicts:
        reason = "question selection overlaps training" if scope == "filter" else "question selection outside OVERLAP=" + scope
        raise ValueError(reason + ": " + ", ".join(conflicts))
    return [by_id[key] for key in ids]


def completed_manifest(directory, method=None):
    # Import lazily: benchmarks also uses this module when archiving a selection.
    from search_comp.experiments.benchmarks import resolve_evaluation

    directory = path(directory)
    metadata = read_json(directory / "evaluation.json")
    benchmark = metadata.get("benchmark")
    if not isinstance(benchmark, str) or benchmark not in SELECTION_BENCHMARKS:
        raise ValueError(f"unsupported question selection benchmark: {benchmark}")
    directory, evaluation = resolve_evaluation(method or metadata["method"], benchmark, directory)
    manifest_file = directory / "results/manifest.json"
    manifest = read_json(manifest_file)
    if manifest.get("status") != "complete" or manifest.get("benchmark") != benchmark:
        raise ValueError(f"source requires a completed {benchmark} manifest")
    ids = checked_ids(manifest.get("selected_ids"))
    predictions = path(evaluation["predictions"])
    if manifest.get("predictions_sha256") != digest(predictions):
        raise ValueError("manifest predictions checksum differs")
    with predictions.open(encoding="utf-8") as stream:
        actual = [str(json.loads(line)["id"]) for line in stream if line.strip()]
    if actual != ids:
        raise ValueError("prediction IDs/order differ from selected_ids; missing or duplicate results")
    return directory, manifest_file, manifest


def export_selection(source_evaluation_dir, output_file):
    method = read_json(path(source_evaluation_dir) / "evaluation.json").get("method")
    if method not in ("plain", "baseline"):
        raise ValueError("question selection export supports only plain or baseline evaluations")
    directory, manifest_file, manifest = completed_manifest(source_evaluation_dir, method)
    record = dict(version=VERSION, benchmark=manifest["benchmark"],
                  source_evaluation_dir=str(directory), source_manifest_sha256=digest(manifest_file),
                  questions_sha256=manifest["questions_sha256"], selected_ids=checked_ids(manifest["selected_ids"]))
    # Validate before creating any output. Never replace an existing frozen selection.
    for name in ("questions_sha256", "source_manifest_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", record[name]):
            raise ValueError("invalid source fingerprint: " + name)
    output_file = path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return dict(selection=str(output_file), sha256=digest(output_file), questions=len(record["selected_ids"]))


def compare_selections(source_evaluation_dir, target_evaluation_dir):
    _, _, source = completed_manifest(source_evaluation_dir, "plain")
    _, _, target = completed_manifest(target_evaluation_dir)
    for name in ("benchmark", "questions_sha256", "selected_ids"):
        if source[name] != target[name]:
            raise ValueError("evaluation alignment differs: " + name)
    # Alignment is independent of accuracy: failed/empty answers remain in the denominator.
    return dict(aligned=True, questions=len(source["selected_ids"]), selected_ids=source["selected_ids"],
                scope="question IDs, order and question-set fingerprint; check generation budgets separately")
