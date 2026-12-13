#!/usr/bin/env bash
# 参数只在本文件修改；完整说明：docs/datasets/README.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux；Windows 可编辑及运行单元检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# 先完成 00_assets 的 wiki18_100w 环境。详见 docs/datasets/nq.md#dpr。
# all = download + prepare。已有下载可离线 prepare，已有成品可 verify。
export SA_PHASE=all
export SA_BENCHMARK_DIR='artifacts/benchmarks/nq/flashrag_v1'
# 留空使用 BENCHMARK_DIR/vector_indexes/dpr-nq。
export SA_VECTOR_INDEX_DIR=''
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HUB_OFFLINE=0
if [[ "$SA_PHASE" == prepare || "$SA_PHASE" == verify ]]; then
  export HF_HUB_OFFLINE=1
fi

export SA_ENTRY=data/nq/00_dpr
export SA_LAUNCHER="$SCRIPT_DIR/00_dpr.sh"
source "$PROJECT_ROOT/scripts/lib/download.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/nq/py/00_dpr.py"
