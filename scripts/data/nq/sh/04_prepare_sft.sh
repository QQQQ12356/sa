#!/usr/bin/env bash
# 参数只在本文件修改；完整说明：docs/datasets/README.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux；Windows 可编辑及运行单元检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# 本地 tokenizer 与索引均预先准备；API 调用不受此开关影响。
export HF_HUB_OFFLINE=1

# INPUTS：必改：完整检验任务的 verified.jsonl 路径列表；SHA256 必须匹配，禁止混合模式。
export SA_INPUTS='["artifacts/datasets/nq-deepseek-trajectories/collections/official-read/nq_wiki18_efficient_v2/judgments/REPLACE_WITH_RUN/verified.jsonl"]'

# PROFILE：新训练数据版本名；包含模式、模型、长度、种子；禁止覆盖。
export SA_PROFILE='nq_wiki18_efficient_v2_read_qwen35_L16384_s42'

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

# 轨迹质量：仅在准备阶段生效。{} 关闭，audit 只报告，filter 按规则排除。
# 默认仅过滤 train 中搜索超过 20 次的轨迹。其余阈值与人工排除示例见 docs/datasets/nq.md#trajectory-quality。
export SA_TRAJECTORY_QUALITY_FILTER='{"mode":"filter","splits":["train"],"max_search_calls":20}'

# 错误桶筛选：完整说明及示例见 docs/20_data.md#quality。
# ERROR_METRIC：tool_recovery / incorrect_count / collection_fail_count / failure_count。
export SA_ERROR_METRIC=tool_recovery
# ERROR_KEEP_RATIOS：桶内保留比例；{} 关闭抽样。显式配置时未列出的桶保留 0。
# 例如 {"0":1.0,"1":0.5,"2":0.2,"3+":0.0,"unknown":0.0}。
export SA_ERROR_KEEP_RATIOS='{}'
# ERROR_SAMPLE_SPLITS：仅影响列出的 split；默认保留全部合格 validation/test。
export SA_ERROR_SAMPLE_SPLITS='["train"]'
# SAMPLE_SEED：桶内抽样种子；独立于上面的 SEED（题目划分）。
export SA_SAMPLE_SEED=42
# RECOVERY_POLICY：exclude 沿用旧行为，排除带恢复反馈的轨迹；mask 接纳并屏蔽非法调用损失。
export SA_RECOVERY_POLICY=exclude

# 内部入口身份，无需修改。
export SA_ENTRY=data/nq/04_prepare_sft
export SA_LAUNCHER="$SCRIPT_DIR/04_prepare_sft.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/nq/py/04_prepare_sft.py"
