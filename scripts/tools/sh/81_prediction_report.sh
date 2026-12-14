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

# METHOD：plain / beacon / baseline；必须匹配测试清单
export SA_METHOD=plain

# BENCHMARK：nq / hotpotqa / triviaqa / musique / 2wikimultihopqa / browsecomp / browsecomp-plus。
# 必须匹配 evaluation.json 中的 benchmark；每次导出一个测试任务的全部预测及 messages 轨迹。
export SA_BENCHMARK=hotpotqa

# EVALUATION_DIR 可填常规测试根目录或已完成的 BrowseComp-Plus recovery/<运行标签> 目录。
# 路径中的测试集名称随 SA_BENCHMARK 切换；其余部分须替换为实际测试任务路径。
# baseline 位于 artifacts/experiments/baseline/untrained/evaluation/<测试集>/<测试标签>。
export SA_EVALUATION_DIR="artifacts/experiments/plain/openseeker/REPLACE_WITH_RUN/evaluation/${SA_BENCHMARK}/REPLACE_WITH_EVALUATION"

# SCORE_DIR 留空时选择最新匹配的 EM/F1 或 Judge 评分（含已写完汇总但有 judge 错误的任务）。
# 也可指定 scores 下的评分根目录。查看 recovery 时留空。
export SA_SCORE_DIR=''

# TITLE：HTML 标题
export SA_TITLE='测试轨迹检查'

# 输出：EVALUATION_DIR/reports/html_<时间戳>_<唯一后缀>/predictions.html，可离线打开。
# 无 LLM Judge 评分也可导出；已有 EM/F1、答案别名、工具调用和检索记录均保留。

# ===== 内部身份与单次 Python 调用；无需修改 =====
export SA_ENTRY=tools/81_prediction_report
export SA_LAUNCHER="$SCRIPT_DIR/81_prediction_report.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/tools/py/81_prediction_report.py"
