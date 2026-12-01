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

# COLLECTION_DIR：待检验采集目录；必须已有完整轨迹。
export SA_COLLECTION_DIR='artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/qwen-native/flash_browser_tools'

# RUN_NAME：检验名称；每次生成独立时间戳目录，可重复检验。
export SA_RUN_NAME='local_judge'

# URLS：本地 OpenAI 兼容模型服务；多个端口用逗号分隔，禁止远程地址。
export SA_URLS='http://127.0.0.1:8010/v1'

# MODEL：vLLM --served-model-name；所有端口必须服务同一模型。
export SA_MODEL='sa-trajectory-judge'

# WORKERS：并行校验请求数；题目轮流分配给本地端口。
export SA_WORKERS='8'

# ATTEMPTS：网络或无效格式最多尝试次数；有效的错误判定不重试。
export SA_ATTEMPTS='3'

# MAX_TOKENS：每次校验输出 token 上限；触限记未知，不当成错误答案。
export SA_MAX_TOKENS='2048'

# TIMEOUT：单次本地校验请求超时秒数。
export SA_TIMEOUT='120'

# ENABLE_THINKING：本地模板的 enable_thinking 开关；默认关闭以稳定输出 A/B。
export SA_ENABLE_THINKING='false'

# 内部入口身份，无需修改。
export SA_ENTRY=data/39_judge_browsecomp_plus_trajectories
export SA_LAUNCHER="$SCRIPT_DIR/39_judge_browsecomp_plus_trajectories.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/py/39_judge_browsecomp_plus_trajectories.py"
