#!/usr/bin/env bash
# 独立数据集入口；参数说明：docs/datasets/README.md、docs/datasets/parameters.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '正式运行请使用 Linux；Windows 可运行 CPU 检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

export HF_HUB_OFFLINE=1

export SA_PROFILE=2wikimultihopqa_flashrag_train_v1

export SA_BENCHMARK_DIR=artifacts/benchmarks/2wikimultihopqa/flashrag_v1

export SA_PROTECTED_QUESTIONS='[]'

export SA_SELECTION=shuffle

export SA_SEED=42

export SA_LIMIT=0

export SA_ENTRY=data/2wikimultihopqa/01_questions
export SA_LAUNCHER="$SCRIPT_DIR/01_questions.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/2wikimultihopqa/py/01_questions.py"
