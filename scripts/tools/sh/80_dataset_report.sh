#!/usr/bin/env bash
# 独立入口：只修改本文件参数；对应 py 文件负责执行。完整说明：docs/60_parameters.md。
set -euo pipefail

# Python 解释器；先激活 Linux 环境，或填写其 bin/python 绝对路径。
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此运行入口仅支持 Linux；Windows 仅修改代码。' >&2; exit 2; }
(( $# == 0 )) || { echo '请直接编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# ===== 可编辑参数：该字段控制 ===== 可编辑参数；约束及推荐值见 docs/60_parameters.md 对应参数表。
# ENVIRONMENT.HF_ENDPOINT：Hugging Face 来源；可改为 https://hf-mirror.com。
export HF_ENDPOINT=https://huggingface.co

# ENVIRONMENT.HF_HUB_OFFLINE：作用及修改约束见 docs/60_parameters.md。
export HF_HUB_OFFLINE=1

# DATASET_DIR：prepared、采集、检验目录，或单个 JSONL 文件；报告写入该目录/文件父目录的 reports/。
# DS 采集示例：artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/qwen-native/flash_browser_tools
# DS 检验示例：上述目录/judgments/<run>；也可直接填写 verified.jsonl 或 scored.jsonl。
export SA_DATASET_DIR=artifacts/datasets/openseeker/prepared/qwen35_L16384_s42

# SPLIT：auto 自动选 prepared 的首个可用划分、采集的 trajectories、检验的 scored。
# 可指定 train/validation/test/normalized/rejected/trajectories/failures/scored/verified。
# all：prepared 合并 train/validation/test；采集合并 trajectories/failures；检验只读 scored，避免重复计入 verified。
# DATASET_DIR 指向单个 JSONL 时，直接读取该文件。
export SA_SPLIT=auto

# LIMIT：-1 或 0 全量，正数取源顺序前 N 条；大规模报告建议先用 100 检查。
export SA_LIMIT=100

# OFFSET：跳过的记录条数
export SA_OFFSET=0

# TITLE：HTML 标题
export SA_TITLE='训练数据轨迹检查'

# ===== 内部身份与单次 Python 调用；无需修改 =====
export SA_ENTRY=tools/80_dataset_report
export SA_LAUNCHER="$SCRIPT_DIR/80_dataset_report.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/tools/py/80_dataset_report.py"
