#!/usr/bin/env bash
# 参数只在本文件修改；完整说明：docs/28_musique_deepseek.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux；Windows 可编辑及运行单元检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

export HF_HUB_OFFLINE=1
# PROFILE：不可覆盖的选题版本；修改筛选条件时换名。
export SA_PROFILE=musique_train_v1
# BENCHMARK_DIR：46 prepare/index（或 download-index）完成的语料环境。
export SA_BENCHMARK_DIR=artifacts/benchmarks/musique/v1
# HOPS：允许跳数，默认 3/4-hop；全部题用 [2,3,4]。仅选 answerable train。
export SA_HOPS='[3,4]'
# COVERAGE_POLICY：complete 仅保留支持段落全部核验通过的题；all 保留并标记未确认题。
export SA_COVERAGE_POLICY=complete
# PROTECTED_QUESTIONS：额外排除的 JSONL 路径数组；行含 query/question。dev/test 自动排除。
export SA_PROTECTED_QUESTIONS='[]'
# SELECTION：original 原题顺序；shuffle 使用 SEED 打乱后再取 LIMIT。
export SA_SELECTION=shuffle
export SA_SEED=42
# LIMIT：准备时选题上限，0=全部；采集另有 MAX_QUESTIONS 限定运行范围。
export SA_LIMIT=0

# 内部入口身份，无需修改。
export SA_ENTRY=data/47_prepare_musique_deepseek
export SA_LAUNCHER="$SCRIPT_DIR/47_prepare_musique_deepseek.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/py/47_prepare_musique_deepseek.py"
