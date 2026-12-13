#!/usr/bin/env bash
# 固定同题对照：从 Plain 或 baseline 导出题目清单，或检查两次评测的题目身份与顺序。
# 操作与参数见 docs/40_evaluation.md，自动识别 BrowseComp-Plus 和已注册 QA 数据集；无需模型、GPU、Java。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
(( $# == 0 )) || { echo '请编辑本脚本参数，不接受附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# export：首次导出不可覆盖的清单；compare：生成完成后检查两次运行同题同序。
export SA_ACTION=export
# export 必填：Plain 或 baseline 的评测根目录；compare 源仍须为 Plain。
# 包含 job.json、evaluation.json、results/manifest.json。
# 使用原始评测产物；不是训练根目录、HTML 报告或 scores/judge_* 目录。
export SA_SOURCE_EVALUATION_DIR=artifacts/experiments/plain/REPLACE_WITH_TRAINING_RUN/evaluation/browsecomp-plus/REPLACE_WITH_EVALUATION
# export 输出；已存在时拒绝覆盖。无需复制模型、题库或预测答案。
export SA_OUTPUT_FILE=artifacts/evaluation_sets/browsecomp-plus/plain-official-read-10/selection.json
# compare 必填：baseline 或其他方法已完成的评测根目录；export 时忽略。
export SA_TARGET_EVALUATION_DIR=''

export SA_ENTRY=tools/86_question_selection
export SA_LAUNCHER="$SCRIPT_DIR/86_question_selection.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/tools/py/86_question_selection.py"
