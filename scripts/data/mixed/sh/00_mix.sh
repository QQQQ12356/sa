#!/usr/bin/env bash
# 独立数据集入口；参数说明：docs/datasets/README.md、docs/datasets/parameters.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '正式运行请使用 Linux；Windows 可运行 CPU 检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

export SA_DATASETS='{"hotpotqa-deepseek-trajectories":"artifacts/datasets/hotpotqa-deepseek-trajectories/prepared/hotpotqa_flashrag_official_read_qwen35_L16384_s42","nq-deepseek-trajectories":"artifacts/datasets/nq-deepseek-trajectories/prepared/nq_flashrag_official_read_qwen35_L16384_s42"}'

export SA_PROFILE=qa_mix_v1

export SA_TOKENIZER=/models/Qwen3.5-4B

export SA_MAX_LENGTH=16384

export SA_RATIO=1:1

export SA_SEED=42

export SA_ENTRY=data/mixed/00_mix
export SA_LAUNCHER="$SCRIPT_DIR/00_mix.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/mixed/py/00_mix.py"
