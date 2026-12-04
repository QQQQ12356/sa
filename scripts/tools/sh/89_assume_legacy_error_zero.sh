#!/usr/bin/env bash
# 旧轨迹 unknown 历史计数按 0 兼容；输出新版本，不加载模型、不调用 API。见 docs/26_trajectory_quality.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux；Windows 可运行单元检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# DATASET_DIR：必改；旧 prepared、完整 judgments/<run> 或采集目录，也可填其中的 JSONL。
# 采集输入只导出供 39 使用的新快照，不复制或修改 state.sqlite；继续采集仍使用原 PROFILE。
export SA_DATASET_DIR=artifacts/datasets/browsecomp-plus-deepseek-trajectories/prepared/REPLACE_WITH_PROFILE
# PROFILE：新输出目录名，位于输入目录旁边；已有目录拒绝覆盖。
export SA_PROFILE=legacy_assumed_zero_v1
# REASON：此次人为约定的原因，保存到每条被标注记录及 legacy_zero.json。
export SA_REASON='旧轨迹缺少完整历史错误标注，按用户指定统一将未知历史计数视为 0。'

export SA_ENTRY=tools/89_assume_legacy_error_zero
export SA_LAUNCHER="$SCRIPT_DIR/89_assume_legacy_error_zero.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/tools/py/89_assume_legacy_error_zero.py"
