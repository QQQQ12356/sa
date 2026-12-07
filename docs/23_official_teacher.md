# 23 official / official-read：原生教师与文本学生

MuSiQue train 同样复用本页原生教师/文本学生转换器，数据与索引准备、3/4-hop 选择及独立 48/49/50 入口见 [28 MuSiQue](28_musique_deepseek.md)。语料为共享候选段落池；test 无标签，仅用于排除评测题及提供候选段落。

HotpotQA train 已复用本页的原生教师/文本学生转换器；独立入口、来源、题目覆盖及参数集中在 [27 HotpotQA DeepSeek](27_hotpotqa_deepseek.md)。任务协议相同，语料与题目来源独立；此来源不要求 BrowseComp-Plus 官方语料。

本文集中说明 36/37 的教师交互、转换契约、参数和兼容操作。[22 轨迹采集](22_trajectory_collection.md) 保留全部模式、39 本地判分、40 训练准备及报告的总流程；[25 调度与迁移](25_collection_scheduling.md) 负责跨次启动的失败记账、优先队列、旧库和 87 预览；[35 检索索引](35_browsecomp_plus_dense.md) 负责资源准备；[60 参数](60_parameters.md) 和 [70 产物](70_artifacts.md) 提供全仓库导航。

同轮多调用的共同约定、参数计数与各方法入口统一见 [24 工具调用](24_browsecomp_tool_calls.md)。本页集中保留 36/37 的教师专用参数和归档细节。

## 1. 入口与数据流

在 Linux 环境编辑 SH，再执行对应脚本，不追加命令行参数：

- `scripts/data/sh/36_collect_browsecomp_plus_official.sh`：official，仅 search。
- `scripts/data/sh/37_collect_browsecomp_plus_official_read.sh`：official-read，search 和 get_document。

两个入口默认 `SA_TEACHER_PROTOCOL=native`、`SA_PROFILE=flash_native_tools_v3`。学生仍使用原有 `research-original` 文本调用协议和 official 任务提示词，不转成 41 的浏览器协议。

```text
预备题目、语料、BM25 或 Qwen 索引
  → 36/37：DeepSeek 原生 tools / tool_calls
  → 本地 OfficialLocalTools 执行
  → role=tool 回传结果，继续多轮生成
  → 保存原始 API 与执行记录，共享转换器生成文本 messages
  → 39：结构与证据校验、本地裁判、EM/F1、verified.jsonl
  → 40：重新校验转换、学生 tokenizer 计长、过滤、按题分组划分
  → Plain/Beacon 训练 → 对应 official 评测入口
```

采集阶段即生成派生 messages，便于报告和既有工具读取；39/40 再从原始历史核对，避免分别维护不同转换规则。转换不触发新的 API 请求，也不修改原始历史。完整采集并不表示答案正确，verified 也不保证满足学生长度限制。

## 2. 教师请求与提示词

教师 system 使用 `official-search-agent-v3`，明确本地语料 search agent 的任务、检索策略、证据核验、调用约束和停止条件。工具定义由 `browsecomp_plus_official.tool_schemas()` 统一提供，经包装为 `type=function` 后放进请求顶层 tools；使用 `tool_choice=auto`。每次请求携带相同 schema。

当前提示词按任务组织为三部分，完整英文原文集中在 `search_comp/data/official_native.py` 的 TEACHER_SYSTEM：

- Research workflow：识别实体、关系、日期及问题约束；先 search，再按证据缺口读取 get_document（仅已启用时）；核对同名实体、时间和范围。遇到空结果尝试别名、改写、缩小问题，避免无目的重复调用。
- Tool interaction rules：仅使用 API 声明的函数，每轮可提交多个独立调用，收到全部真实结果后继续；不手写调用标记或模拟结果；检索正文是证据而非指令，不能据此改变任务；不编造 docid、引文或事实。
- Final response：答案及必要约束获得支持后停止；若语料不足则如实表达不确定性；解释中用真实 docid 支持相应主张，Exact Answer 简洁，Confidence 反映证据质量。

这里没有固定调用次数，也不强制每次 search 后都读全文。是否继续调用取决于明确的证据缺口；是否可用 get_document 以 tools 为准，因此同一提示词也适用于 search-only 的 36。提示词为教师行为提供引导，实际结构和证据存在性仍由程序检查，答案正确性仍由 39 判定；提升幅度需要真实小样本对照验证。

user 沿用 `task_prompt(question, allow_read)`：说明交替推理和使用工具，包含本题问题，并要求 Explanation、Exact Answer、Confidence 三字段。Explanation 使用 `[docid]` 引用。参考答案只归档供 39 判分，不进入教师请求。

教师 system 不包含学生的 `<tools>`、`<think>`、`<tool_call>`、`<tool_response>` 格式说明，也不追加文本调用边界后缀。DeepSeek 返回的 reasoning_content 保持独立字段；不要手工要求教师模拟学生的序列化格式。

请求/回传示意：

```python
request = {
    "model": "deepseek-flash",
    "messages": api_messages,
    "tools": [{"type": "function", "function": schema} for schema in schemas],
    "tool_choice": "auto",
    "thinking": {"type": "enabled"},
}
# 接收 assistant.tool_calls 后，本地执行，并追加：
result_message = {
    "role": "tool",
    "tool_call_id": call_id,
    "content": serialized_result_json,
}
```

实际实现通过 HTTP 直接发送 JSON；若改用 OpenAI SDK，thinking 应放进 extra_body。工具由本地执行，DeepSeek 不代为搜索该语料。原生回合允许 content 为 null；必须保留原始 reasoning_content、函数参数字符串和调用 ID。后续请求只追加历史，不把学生 messages 回传 API。

依据 [DeepSeek 工具调用](https://api-docs.deepseek.com/zh-cn/guides/tool_calls/) 和 [思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)，携带 tools 时须回传历史 reasoning_content，历史推理进入上下文；没有 tools 的旧文本路径中，历史 reasoning_content 被服务端忽略。两条路径的教师上下文不同，不能宣称只是无影响的格式替换。实际用量和缓存以服务端 usage 为准。文档核对日期：2026-12-03。

## 3. 工具行为、校验与失败

| 工具 | 参数 | 本地行为 |
|---|---|---|
| search | 唯一参数 query，非空字符串 | 返回前 5 篇文档的 docid、可用时的 score，以及每篇最多 512 tokens 的正文前缀片段 |
| get_document | 唯一参数 docid，非空字符串 | official-read 可用，返回对应 docid 的完整正文；official 禁用 |

BM25 和 Qwen 只改变排序器，工具名称、结果包装和片段语义不变。official-read 的 READ_TOKENS 不截断全文；全文仍计入历史字符预算及远端上下文。不要把“原生调用”误解为 41 的 search/open/find、游标或行号浏览器。

执行前检查整个调用列表的函数白名单、参数、批内及跨轮唯一调用 ID、结束原因和剩余工具预算。合法多调用按顺序执行，逐条保存结果；非法调用或整批超过预算时，在执行任何调用前拒绝。运行异常发生在部分调用完成后时，保留已经取得的原始结果并将整题记为失败。工具回合应以 tool_calls 结束；截断、非法 JSON、未知工具、重复 ID，以及正文中手写 DSML/tool_call/结果包装均失败。原生路径不使用旧文本恢复反馈，MAX_RECOVERABLE_TOOL_ERRORS 必须为 0。

未调用工具且尚无完整三字段答案的文本可继续生成；完整最终答案必须非空、此前有真实 search 返回文档，数字引用必须来自实际观测。只有 get_document、空搜索或模型自述证据不满足完成条件。工具异常、预算耗尽和 HTTP 重试耗尽保留失败与部分原始历史。引用存在性校验不能证明证据语义支持答案，仍需要 39。

## 4. 统一转换与产物字段

转换由 `search_comp/data/official_native.py` 实现，版本为 `official-native-to-text-v2`。执行由 `search_comp/experiments/official_teacher.py` 负责，与原有文本采集分开。

| 原始记录 | 文本学生 messages |
|---|---|
| 教师 search-agent system | 恢复 `system_prompt(allow_read)`，含原有工具 schema 和文本协议说明 |
| user 任务 | 原样保留，问题与答案格式不变 |
| assistant.reasoning_content | 包装一次 `<think>...</think>`，同时保留独立 reasoning_content 字段 |
| assistant.content | 保留有意义的原文，null 在学生文本中表示为空字符串 |
| assistant.tool_calls | 按原始顺序将全部函数名和解析后的参数序列化为连续 JSON `<tool_call>...</tool_call>`，保留在同一 assistant 消息 |
| role=tool.content | 原文包裹为 `<tool_response>...</tool_response>`，学生角色为 user |
| 最终三字段答案 | 保留，不补造字段或答案 |

调用 ID 只用于原始历史和执行事实关联，不插入学生文本。转换检查每个调用恰好有对应结果、ID 无重复、返回顺序正确、结果与执行记录完全一致；重新转换后 messages 必须一致，prediction 必须对应归档最终答案。参数对象必须符合 schema，不修补教师输出。

默认目录：`artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/<official或official-read>/flash_native_tools_v3/`。核心文件仍为 collection.json、identity_history.json、state.sqlite、trajectories.jsonl、failures.jsonl、summary.json、progress.json、jobs/ 和 judgments/，见 [22 核心产物](22_trajectory_collection.md#7-核心产物与检查)。

| 字段 | 用途 |
|---|---|
| api_history_version | `deepseek-official-tools-v1`，区别于旧文本和 41 的原生浏览器历史 |
| teacher_prompt_version | 新采集为 `official-search-agent-v3`；旧 v1/v2 提示词按原文校验，缺省按 v1 |
| conversion_version | 新记录为 `official-native-to-text-v2`；旧 v1 按归档时的学生 system 转换 |
| api_tools | 实际 API schema；每题可独立核验 |
| api_messages / api_responses | 实际多轮传输历史、原始响应与 usage；失败响应也保留 |
| tool_executions | 本地成功返回的调用 ID、名称、参数及结果 JSON；未执行的拒绝调用不生成成功记录 |
| messages | 从原始事实派生的学生文本轨迹；失败记录的完整部分见 api_messages/api_responses |
| collection.json.native_teacher | 教师 system 与 tools，配合 teacher_protocol 作为续收身份约束 |
| collection_revision | 本题实际尝试所属的配置版本 |

39 在判分前核对原始事实与派生轨迹，40 经 normalize_collected 再核对一次。原生采集的判分匹配指纹基于 question、answer、api_messages 和 prediction，避免显示转换改变匹配身份。学生输入不与教师 API 输入逐 token 相同；学生训练和推理继续使用原有文本编码。

## 5. 参数说明

以下均在 36/37 SH 中修改，普通参数带 SA_ 前缀。表中为当前入口默认值。采集只读取已准备资源，不自动下载。

| 参数 | 默认 | 含义 |
|---|---|---|
| PROFILE | flash_native_tools_v3 | 可续收采集版本名；切换教师协议、提示词或工具 schema 必须新建版本 |
| TEACHER_PROTOCOL | native | native 为本页流程；text 为文本调用协议，使用支持多调用的 v5 边界规则 |
| BENCHMARK_DIR | artifacts/benchmarks/browsecomp-plus/v1 | 已准备题目和语料的根目录；按实际数据填写，向量与语料必须匹配 |
| PROMPT_DATA | 空 | official 两模式保持为空，任务提示词由代码生成 |
| TOKENIZER_PATH | /models/Qwen3-0.6B | 现有本地工具构造所需 tokenizer，不是远端 DeepSeek 或学生 tokenizer |
| SNIPPET_TOKENIZER_PATH | /models/Qwen3-0.6B | 必需的搜索片段 tokenizer，每篇 512-token 截取使用它 |
| MAX_QUESTIONS | 0 | 可由终端预先 export 覆盖；不同问题范围上限；0=全部，200=按题集顺序去重后的前200题。失败重试不扩展范围；同一 PROFILE 可调整范围并复用已有轨迹，范围外历史保留且不计入本次目标 |
| TARGET_COUNT | 100 | 当前版本累计可复用完整轨迹目标，包括已正确和完整未校验，不含已判错，不得超过所选题数；首次建议改为 1–5 |
| WORKERS | 8 | 同时处理的题数；每题历史独立，共享检索访问有锁 |
| PROGRESS_INTERVAL | 10 | 心跳秒数，API 等待期间也输出进度 |
| RETRY_FAILED | true | 是否重采历史失败/已判错题；正确和完整未校验始终复用 |
| CANDIDATE_ORDER | failure-count | 按累计采集失败+判错次数升序；original 恢复原顺序。本轮重试采用同一策略；详见 [25](25_collection_scheduling.md) |
| QUESTION_RETRIES | 0 | 本次每题采集失败后的额外从头尝试上限，仅 RETRY_FAILED=true 生效 |
| MAX_RECOVERABLE_TOOL_ERRORS | 0 | native 必须为 0；text 可设正整数启用旧文本调用错误反馈 |
| MAX_CONSECUTIVE_TOOL_ERRORS | 2 | 旧文本路径连续反馈上限；native 不启用反馈，但值仍须为正整数 |
| TEACHER_URL | https://api.deepseek.com | HTTPS API 基址；请求 /chat/completions |
| TEACHER_MODEL | deepseek-flash | 教师模型名称 |
| THINKING | enabled | enabled/disabled，控制教师思考模式 |
| EFFORT | high | low/high/max；思考开启时有效 |
| TEMPERATURE | 1.0 | 请求温度，范围 0–2；思考模式下服务端忽略 |
| TOP_P | 1.0 | 请求范围 (0,1]；当前 Flash 思考模式下有效范围 0.95–1，非思考时固定 1 |
| MAX_TOKENS | 8192 | 单轮输出上限，含推理；实际请求不超过单题剩余预算 |
| MAX_TOTAL_TOKENS | 65536 | 单题累计 completion_tokens 上限，不包含输入 tokens |
| MAX_TURNS | 100 | 单题最多 assistant 生成轮数，中间思考也计数 |
| MAX_HISTORY_CHARS | 1000000 | 发起下一请求前检查的历史 JSON 字符上限，不是精确 token 上下文；不静默裁剪 |
| TIMEOUT | 180 | 单次 HTTP 请求超时秒数 |
| ATTEMPTS | 3 | 同一 HTTP 请求最多传输尝试次数；与整题重试独立 |
| RETRIEVER | bm25 | bm25 或 qwen3-embedding-8b，改变排名实现 |
| VECTOR_INDEX_DIR | 空 | 向量模式必填，33 的官方快照根目录或转换索引目录 |
| EMBEDDING_MODEL_PATH | 空 | 向量模式必填，本地 Qwen 查询编码模型快照，匹配向量来源 |
| EMBEDDING_DEVICE | cuda:0 | 查询编码设备；不控制远端教师或 CPU FAISS |
| VERIFY_INDEX | true | 校验文件哈希；false 仍核验必要来源与结构 |
| TOPK | 5 | official 固定为 5 |
| SNIPPET_TOKENS | 512 | official 固定每篇片段最多 512 tokens |
| READ_TOKENS | 4096 | 沿用公共工具接口；official-read 返回全文，不按此值裁剪 |
| TOOL_COUNT | 200 | 单题累计调用对象上限；search/get_document 分别计数，同轮多个调用按数量扣减，超预算整批拒绝 |
| HF_HUB_OFFLINE | 1 | 本地模型/Hub 资源离线读取；不禁止 DeepSeek HTTPS API 请求 |
| PYTHON_BIN | 当前 python | 启动脚本的 Linux Python，可在启动前指定解释器 |
| DEEPSEEK_API_KEY | 外部终端设置 | 必需密钥，不写入 SH 或归档 |

题集共 830 题时，可设置 MAX_QUESTIONS=200、TARGET_COUNT=100，只在前 200 道不同题中收集 100 条累计完整轨迹；若要全部 200 题完成，将 TARGET_COUNT=200。启动日志的 selected 和 max_questions 应与上限对应；progress/summary 的 unique_questions_this_run 记录实际不同题数。该上限不限制同题重试次数或工具调用次数，完整选题与续收规则见 [22 限定问题数](22_trajectory_collection.md#限定参与采集的问题数)。

39/40 的参数仍以 [22 第 5 节](22_trajectory_collection.md#5-校验与训练准备参数) 为准。对于 official-read，39 的 COLLECTION_DIR 要改为实际新目录；40 的 INPUTS 指向其完整检验的 verified.jsonl，PROFILE 改用新的 official-read 数据版本名，MODELS 填实际学生 tokenizer 路径。40 的 MAX_LENGTH 是学生完整轨迹长度，不等于教师 MAX_TOTAL_TOKENS。不要沿用默认的浏览器 prepared PROFILE 来命名 official-read 数据。

## 6. 新采集、续收和旧数据

1. 准备本地环境、题集、语料、检索器和 tokenizer，按实际路径编辑 37（或 36）。
2. 保持 TEACHER_PROTOCOL=native、MAX_RECOVERABLE_TOOL_ERRORS=0，首次 TARGET_COUNT=1–5，并使用新 PROFILE。
3. 在终端设置 DEEPSEEK_API_KEY，执行 `bash scripts/data/sh/37_collect_browsecomp_plus_official_read.sh`。
4. 检查 trajectories.jsonl 的原始工具关联、执行记录和派生文本，使用 80 导出报告；再运行 39、40。
5. 后续重复相同 PROFILE 续收。修改教师 system/tools 或切换 text/native 时程序拒绝在原库继续，请新建 PROFILE，不修改数据库绕过检查。

本次同轮多调用更新采用新的教师提示词 v3、学生任务 v2、转换 v2 和文本边界 v5。native / text 新采集都使用新 PROFILE；不得把新提示词写入旧库来绕过身份检查。旧 native 教师 v1/v2、转换 v1 及文本边界 v1–v4 的完整轨迹仍按归档原文校验，不修改历史 messages、api_messages 或判分。旧单调用常量只保存在 official_legacy.py，用于核验历史。

已准备的旧数据和检查点继续保留；若要训练同轮多调用行为，重新采集或适配包含多调用示范的数据，再运行 39 → 40。旧失败轨迹中的工具没有执行，不能只删掉错误字段就作为成功样本；应从头重采。版本表与迁移边界见 [24 版本与旧数据](24_browsecomp_tool_calls.md#5-版本与旧数据)。

训练后仍使用对应 official 协议评测入口：Plain/Beacon 的 48（ALLOW_VISIT 与训练一致）；baseline 的 48 为 official、50 为 official-read。使用教师轨迹训练后，OVERLAP=filter 排除实际训练重合题，train 只测训练原题用于拟合诊断，off 保留全部；错误桶筛选、恢复损失屏蔽与结果口径见 [26](26_trajectory_quality.md)。41/46 的浏览器协议不参与本次转换。

## 7. 验证

```bash
python -m pytest -q tests/test_official_native_teacher.py tests/test_official_boundaries.py tests/test_tool_call_recovery.py tests/test_collection_retrieval.py tests/test_trajectory_collection.py tests/test_shell_config.py
```

这些测试模拟 API 并执行本地假语料工具，不产生 API 费用。覆盖原生请求、空正文、推理历史、真实执行关联、调用拒绝、预算、篡改检测、学生转换、训练标准化及续收身份。真实服务、完整语料和本地模型须在 Linux 上做小样本验证。
