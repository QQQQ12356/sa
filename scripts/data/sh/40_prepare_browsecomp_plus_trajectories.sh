#!/usr/bin/env bash
# 参数只在本文件修改；完整说明：docs/22_trajectory_collection.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux；Windows 可编辑及运行单元检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# 本地 tokenizer 与索引均预先准备；API 调用不受此开关影响。
export HF_HUB_OFFLINE=1

# INPUTS：必改：完整检验任务的 verified.jsonl 路径列表；SHA256 必须匹配，禁止混合模式。
export SA_INPUTS='["artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/qwen-native/flash_browser_tools/judgments/REPLACE_WITH_RUN/verified.jsonl"]'

# PROFILE：新训练数据版本名；包含模式、模型、长度、种子；禁止覆盖。
export SA_PROFILE='qwen_native_v1_flash_qwen35_L16384_s42'

# MODELS：必改：与训练 MODEL_PATH 完全相同的本地 tokenizer 路径。
export SA_MODELS='["/models/Qwen3.5-4B"]'

# MIN_LENGTH：完整轨迹 token 下限。
export SA_MIN_LENGTH='1'

# MAX_LENGTH：完整轨迹 token 上限；超长过滤，不截断。
export SA_MAX_LENGTH='16384'

# WORKERS：CPU tokenizer 计长进程数。
export SA_WORKERS='4'

# SEED：按原题哈希分组划分种子；不同模式使用相同种子可对齐划分。
export SA_SEED='42'

# VAL_FRACTION：验证集哈希区间比例；允许 0。
export SA_VAL_FRACTION='0.02'

# TEST_FRACTION：轨迹测试集比例；与验证比例之和 < 1；不作为独立 benchmark。
export SA_TEST_FRACTION='0.02'

# 内部入口身份，无需修改。
export SA_ENTRY=data/40_prepare_browsecomp_plus_trajectories
export SA_LAUNCHER="$SCRIPT_DIR/40_prepare_browsecomp_plus_trajectories.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/py/40_prepare_browsecomp_plus_trajectories.py"
