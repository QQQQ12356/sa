#!/usr/bin/env bash
# DeepSeek search/open/find 教师轨迹；参数与流程见 docs/22_trajectory_collection.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux；Windows 可编辑及运行单元检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"
export HF_HUB_OFFLINE=1

# 版本与题集。沿用 PROFILE 续收；更换题集、语料、system 或检索来源时新建 PROFILE。
export SA_PROFILE='flash_browser_tools'
export SA_BENCHMARK_DIR='artifacts/benchmarks/browsecomp-plus/v2'
# 与 46 的 PROMPT_DATE 一致；空值首次取运行日期，续收沿用归档日期。
export SA_PROMPT_DATE=''
# 累计可复用完整轨迹目标（已正确 + 未校验，不含已判错），不是本次新增数。
export SA_TARGET_COUNT='100'
# 可参与采集的不同问题上限；0=全部，200=按题集顺序去重后的前200题。
# TARGET_COUNT 为当前范围内累计目标，不得超过所选题数；同一 PROFILE 可调整范围并复用旧轨迹。
# 范围外历史保留但不计入目标、不调度；失败重试不会扩展范围。
# 允许终端预先 export；未设置时使用默认 0。
export SA_MAX_QUESTIONS="${SA_MAX_QUESTIONS:-0}"
export SA_WORKERS='8'                  # 同时采集题数；每题独立浏览器，共享检索锁。
export SA_PROGRESS_INTERVAL='10'       # 进度心跳秒数。
export SA_RETRY_FAILED='true'          # 允许重试失败/已判错题；跳过已正确/完整未校验题。
# 候选排序：failure-count 按累计采集失败+判错次数升序；original 沿用入库顺序。
# 本轮重试使用同一策略；次数相同按入队顺序。续收与迁移见 docs/25_collection_scheduling.md。
export SA_CANDIDATE_ORDER='failure-count'
export SA_QUESTION_RETRIES='0'         # 本次每题失败后的额外完整 rollout 次数。

# 工具调用恢复仅 official/official-read 支持；浏览器模式保持 0。
export SA_MAX_RECOVERABLE_TOOL_ERRORS='0'
export SA_MAX_CONSECUTIVE_TOOL_ERRORS='2'

# 原生 function calling；固定工具定义，逐轮追加原始推理/调用/tool 结果以复用输入缓存。
# 密钥仅从外部 DEEPSEEK_API_KEY 读取；旧文本采集目录请保留，使用新 PROFILE。
export SA_TEACHER_URL='https://api.deepseek.com'
export SA_TEACHER_MODEL='deepseek-flash'
export SA_THINKING='enabled'
export SA_EFFORT='high'                # low/high/max，仅思考开启时有效。
export SA_TEMPERATURE='1.0'            # 0..2，思考模式下服务端忽略。
export SA_TOP_P='1.0'
export SA_MAX_TOKENS='8192'            # 单次输出上限，包含 reasoning；截断记失败。
export SA_MAX_TOTAL_TOKENS='65536'     # 单题累计输出 token 预算，不含输入。
export SA_MAX_TURNS='200'              # assistant 生成轮数上限，与 46 默认一致。
export SA_MAX_HISTORY_CHARS='1000000'  # 历史字符上限，触限失败，不静默裁剪。
export SA_TIMEOUT='180'               # 单次 HTTP 超时秒数。
export SA_ATTEMPTS='3'                # 同一次 HTTP 请求的最多传输尝试次数。

# 与 46 使用同一检索器和 NativeBrowser；切换检索器后使用新 PROFILE。
# 片段、滚动和查找长度由浏览器控制。
export SA_RETRIEVER='bm25'            # bm25 或 qwen3-embedding-8b。
export SA_VECTOR_INDEX_DIR=''         # 向量模式填写 33 输出目录。
export SA_EMBEDDING_MODEL_PATH=''     # 与向量索引 commit 匹配的本地 Qwen3-Embedding-8B。
export SA_EMBEDDING_DEVICE='cuda:0'
export SA_VERIFY_INDEX='true'         # 启动时核对索引/高亮资源指纹。
export SA_TOPK='15'                   # search 未提供 topn 时的默认结果数，与 46 一致。
export SA_TOOL_COUNT='4096'           # 每题调用上限；并行调用逐个计数，超额整批拒绝。

export SA_ENTRY=data/41_collect_browsecomp_plus_browser
export SA_LAUNCHER="$SCRIPT_DIR/41_collect_browsecomp_plus_browser.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/py/41_collect_browsecomp_plus_browser.py"
