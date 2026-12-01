#!/usr/bin/env bash
# baseline 独立协议与方法隔离检查；无需 GPU、Java、模型或索引。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
(( $# == 0 )) || { echo '请编辑本脚本参数，不接受附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"
# 待修改：测试文件列表。需要当前 Python 安装 pytest、json5。
# 默认检查入口路由、official 工具、方法身份、续测配置和 Shell 参数。
export SA_TEST_PATTERNS='["tests/test_question_selection.py", "tests/test_baseline_protocols.py", "tests/test_browsecomp_official_task.py", "tests/test_original_sft_inference.py", "tests/test_experiment_contracts.py", "tests/test_shell_config.py", "tests/test_benchmark_resume.py", "tests/test_vllm_browsecomp_plus.py"]'
export SA_ENTRY=baseline/90_validate_browsecomp_plus
export SA_LAUNCHER="$SCRIPT_DIR/90_validate_browsecomp_plus.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/baseline/py/90_validate_browsecomp_plus.py"
