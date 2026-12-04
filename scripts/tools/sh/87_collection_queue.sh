#!/usr/bin/env bash
# 旧库迁移及候选预览；不加载模型/索引，不调用教师或裁判。详见 docs/25_collection_scheduling.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
(( $# == 0 )) || { echo '请编辑本脚本参数，不接受附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# 包含 state.sqlite 和 judgments/ 的原采集目录；沿用实际模式和 PROFILE。
export SA_COLLECTION_DIR='artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/qwen-native/flash_browser_tools'
# failure-count：累计采集失败 + 答案判错次数升序；original：原入库顺序，本轮失败重试排队尾。
export SA_CANDIDATE_ORDER='failure-count'
# false 时不将采集失败/已判错题列为候选；正确及完整未校验题始终复用。
export SA_RETRY_FAILED='true'
# false：仅在内存副本迁移和同步，原数据库/轨迹不变；true：备份旧库后落库迁移和同步。
export SA_APPLY_MIGRATION='false'
# 0：读取最近 summary.json 的 target；正数：仅预览该累计目标，不修改实际采集配置。
export SA_TARGET_COUNT='0'

export SA_ENTRY=tools/87_collection_queue
export SA_LAUNCHER="$SCRIPT_DIR/87_collection_queue.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/tools/py/87_collection_queue.py"
