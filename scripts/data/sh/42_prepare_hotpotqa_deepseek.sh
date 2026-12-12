#!/usr/bin/env bash
# 参数只在本文件修改；完整说明：docs/datasets/hotpotqa.md#legacy。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux；Windows 可编辑及运行单元检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# HotpotQA train 准备；参数详见 docs/datasets/hotpotqa.md#legacy。
# download 需要联网，prepare 可改为 1。
export HF_HUB_OFFLINE=0
# PHASE：download 下载训练题；prepare 绑定现有语料并核查证据覆盖。
export SA_PHASE=download
# PROFILE：题目版本；prepare 禁止覆盖已存在版本。
export SA_PROFILE=hotpotqa_train_v1
# BENCHMARK_DIR：32 已完成 download/prepare/index 的本地 HotpotQA 环境。
export SA_BENCHMARK_DIR=artifacts/benchmarks/hotpotqa/v1
# DATA：prepare 可指定原始 train JSON/Parquet；空使用本 PROFILE 下载的 train。
export SA_DATA=''
# REVISION：download 的 HF commit/tag；空首次解析 main，续下载复用已存 commit。
export SA_REVISION=''
# COVERAGE_POLICY：complete 只选全部支持句已匹配语料的题；all 保留覆盖未确认题。
export SA_COVERAGE_POLICY=complete
# PROTECTED_QUESTIONS：额外排除的评测题 JSONL 路径数组；已有 HotpotQA dev 自动排除。
export SA_PROTECTED_QUESTIONS='[]'

# 内部入口身份，无需修改。
export SA_ENTRY=data/42_prepare_hotpotqa_deepseek
export SA_LAUNCHER="$SCRIPT_DIR/42_prepare_hotpotqa_deepseek.sh"
# 统一加速/续传参数：scripts/lib/download.sh；可在运行前 export 覆盖。
source "$PROJECT_ROOT/scripts/lib/download.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/py/42_prepare_hotpotqa_deepseek.py"
