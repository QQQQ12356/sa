#!/usr/bin/env bash
# 错误桶统计：只读 JSONL/评分，不加载模型，不调用 API。见 docs/26_trajectory_quality.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux；Windows 可运行单元检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# DATASET_DIR：prepared、采集、检验目录或单个 JSONL；报告写入 reports/<新版本>/。
export SA_DATASET_DIR=artifacts/datasets/browsecomp-plus-deepseek-trajectories/prepared/REPLACE_WITH_PROFILE
# SPLIT：all 合并当前阶段，避免 scored/verified 双计数；也可选 train/validation/test/normalized 等。
export SA_SPLIT=all
# ERROR_METRIC：tool_recovery / incorrect_count / collection_fail_count / failure_count。
export SA_ERROR_METRIC=tool_recovery
# BUCKETS：只控制报告分桶，非抽样比例；最多一个尾桶，桶之间不可重叠。
export SA_BUCKETS='["0","1","2","3+","unknown"]'
# SCORE_DIR：可选，填写 scores/<run>、其 results/ 或恢复评分目录，按原 benchmark ID 汇总模型分数。
# 空值只统计数据；不在所选数据中的评分题仍进入 unknown 桶，并单列 unmatched 数。
export SA_SCORE_DIR=''

export SA_ENTRY=tools/88_trajectory_bucket_report
export SA_LAUNCHER="$SCRIPT_DIR/88_trajectory_bucket_report.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/tools/py/88_trajectory_bucket_report.py"
