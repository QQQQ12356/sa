#!/usr/bin/env bash
# 参数只在本文件修改；完整说明：docs/20_data.md#teacher。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux；Windows 可编辑及运行单元检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# 本地 tokenizer 与索引均预先准备；API 调用不受此开关影响。
export HF_HUB_OFFLINE=1

# true 允许 search + get_document，false 仅 search。切换后同步修改 Judge 和 SFT 输入目录。
export SA_ALLOW_VISIT=true

# PROFILE：采集版本名；原目录自动续收。代码/采样/预算变化记录历史；模式、system、题集/语料或检索来源变化需新版本。
# v3 允许同轮多个独立工具调用；保留旧 v1/v2 目录，新提示词不能混入旧库。
export SA_PROFILE='flash_native_tools_v3'

# BENCHMARK_DIR：31 脚本准备的题集与本地 BM25 索引根目录。
export SA_BENCHMARK_DIR='artifacts/benchmarks/browsecomp-plus/v1'

# PROMPT_DATA：original 两模式必填：SYSTEM_PROMPT_MODE=original 预处理后的单一系统 JSONL；仅提取 system/tools。
export SA_PROMPT_DATA=''

# TOKENIZER_PATH：本地 tokenizer：限制工具观测长度；不是远端 DeepSeek 的精确分词器。
export SA_TOKENIZER_PATH='/models/Qwen3-0.6B'

# SNIPPET_TOKENIZER_PATH：official 两模式必须使用本地 Qwen3-0.6B tokenizer。
export SA_SNIPPET_TOKENIZER_PATH='/models/Qwen3-0.6B'

# TARGET_COUNT：累计可复用完整轨迹数（已正确 + 未校验，不含已判错）；不是纯正确数；增大可续收。
export SA_TARGET_COUNT='100'
# 可参与采集的不同问题上限；0=全部，200=按题集顺序去重后的前200题。
# TARGET_COUNT 为当前范围内累计目标，不得超过所选题数；同一 PROFILE 可调整范围并复用旧轨迹。
# 范围外历史保留但不计入目标、不调度；失败重试不会扩展范围。
# 允许终端预先 export；未设置时使用默认 0。
export SA_MAX_QUESTIONS="${SA_MAX_QUESTIONS:-0}"

# WORKERS：并发问题数；每题独立工具状态；SQLite 使用每线程只读连接并行检索/读取，其他检索后端保留查询锁。
export SA_WORKERS='8'

# PROGRESS_INTERVAL：进度心跳秒数；API 等待时也显示完成数、在途题目、耗时、ETA 和缓存用量。
export SA_PROGRESS_INTERVAL='10'

# 教师使用原生 tools；学生保持原有文本协议。详细契约见 docs/20_data.md#teacher。
# native：结构化 tool_calls + role=tool；text：兼容旧采集。切换必须新建 PROFILE。
export SA_TEACHER_PROTOCOL='native'
# API 原始历史与执行记录独立保留；共享转换器生成学生 messages，转换结果不回传教师。

# RETRY_FAILED：是否重试采集失败及已判错题；正确和完整未校验题始终跳过。false 也禁用本轮整题重试。
export SA_RETRY_FAILED='true'
# 候选排序：failure-count 按累计采集失败+判错次数升序；original 沿用入库顺序。
# 本轮重试使用同一策略；次数相同按入队顺序。续收与迁移见 docs/20_data.md#scheduling。
export SA_CANDIDATE_ORDER='failure-count'

# QUESTION_RETRIES：本次运行每题失败后额外完整 rollout 的次数，非负整数；0 不额外重试，2 表示最多共尝试 3 次。
# 每次重试从该题初始提示词开始，重新执行工具；与下方单次 HTTP 请求的 ATTEMPTS 独立，会增加 API 消耗。
export SA_QUESTION_RETRIES='0'

# native 必须为 0：协议/参数错误直接保存失败；text 可设置非零以启用旧恢复。
export SA_MAX_RECOVERABLE_TOOL_ERRORS='0'
# 连续错误反馈上限；成功执行工具后清零，仅恢复开启时生效。
export SA_MAX_CONSECUTIVE_TOOL_ERRORS='2'

# TEACHER_URL：HTTPS OpenAI 兼容 API 基址；鉴权读取外部 DEEPSEEK_API_KEY，禁止把密钥写入脚本。
export SA_TEACHER_URL='https://api.deepseek.com'

# TEACHER_MODEL：远端模型 ID；不将远端模型与本地训练模型混用。
export SA_TEACHER_MODEL='deepseek-flash'

# THINKING：enabled/disabled；思考模式下温度参数不生效。
export SA_THINKING='enabled'

# EFFORT：low/high/max；仅思考开启时有效。
export SA_EFFORT='high'

# TEMPERATURE：0..2；仅非思考模式生效，思考开启时服务端忽略。
export SA_TEMPERATURE='1.0'

# TOP_P：(0,1]；Flash 思考模式有效范围 0.95..1；非思考固定为 1。
export SA_TOP_P='1.0'

# MAX_TOKENS：单次 API 输出 token 上限，包含 reasoning；length 输出视为失败。
export SA_MAX_TOKENS='8192'

# MAX_TOTAL_TOKENS：单题所有 API 输出累计 token 预算；不是输入上下文窗口。
export SA_MAX_TOTAL_TOKENS='65536'

# MAX_TURNS：单题最大 assistant 生成轮数。
export SA_MAX_TURNS='100'

# MAX_HISTORY_CHARS：单题请求历史字符上限；触限记失败，不截断；远端仍自行校验真实 token 上下文。
export SA_MAX_HISTORY_CHARS='1000000'

# TIMEOUT：单次 API 请求超时秒数。
export SA_TIMEOUT='180'

# ATTEMPTS：单次请求对限流/服务端/网络故障的最多尝试次数；400/401 等立即失败。
export SA_ATTEMPTS='3'

# 检索器：bm25 或 qwen3-embedding-8b；切换后使用新 PROFILE。
export SA_RETRIEVER='bm25'
export SA_VECTOR_INDEX_DIR=''          # 向量模式必填：33 下载的官方快照或转换索引目录。
export SA_EMBEDDING_MODEL_PATH=''      # 向量模式必填：与索引匹配的本地模型 commit 目录。
export SA_EMBEDDING_DEVICE='cuda:0'    # 查询编码设备；cpu 或逻辑 CUDA 设备，不控制远端教师。
export SA_VERIFY_INDEX='true'         # 校验索引/语料哈希；false 仍检查必要文件和来源。

# TOPK：每次搜索返回文档数；official 固定为 5。
export SA_TOPK='5'

# SNIPPET_TOKENS：搜索观测 token 上限；official 固定为 512。
export SA_SNIPPET_TOKENS='512'

# READ_TOKENS：original-read/openseeker 文档读取上限；official-read 按既有官方工具返回全文。
export SA_READ_TOKENS='4096'

# TOOL_COUNT：单题累计调用对象数；同轮 N 个计 N 次，无单调用限制，超额整批拒绝。
export SA_TOOL_COUNT='200'

# 内部入口身份，无需修改。
export SA_ENTRY=data/37_collect_browsecomp_plus_official_read
export SA_LAUNCHER="$SCRIPT_DIR/37_collect_browsecomp_plus_official_read.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/py/37_collect_browsecomp_plus_official_read.py"
