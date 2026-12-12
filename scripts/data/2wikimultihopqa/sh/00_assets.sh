#!/usr/bin/env bash
# 独立数据集入口；参数说明：docs/datasets/README.md、docs/datasets/parameters.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '正式运行请使用 Linux；Windows 可运行 CPU 检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

export HF_HUB_OFFLINE=0

export SA_PHASE=download-data

export SA_VERSION=flashrag_v1

export SA_REVISION='bcafb8dd07d453be3cbeeeb3f78be1841bddf92c'

export SA_TITLE_WEIGHT=1.0

export SA_INDEX_REPO=''

export SA_INDEX_REVISION=''

export SA_CORPUS_LIMIT=0

export SA_ENTRY=data/2wikimultihopqa/00_assets
export SA_LAUNCHER="$SCRIPT_DIR/00_assets.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/2wikimultihopqa/py/00_assets.py"
