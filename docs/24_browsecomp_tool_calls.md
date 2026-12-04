# 24 BrowseComp-Plus：同轮多工具调用

40 默认排除带恢复反馈的轨迹；显式 RECOVERY_POLICY=mask 后，重验反馈并屏蔽非法 assistant 轮正文与结束标记损失，保留后续合法修正。工具错误分桶、桶内保留比例及监督版本见 [26](26_trajectory_quality.md)。

本文统一定义 Baseline、Plain、Beacon 评测，以及 34–38、41 轨迹采集的工具批次、预算、结果关联和版本兼容。运行步骤分别见 [22 采集](22_trajectory_collection.md)、[23 official 教师](23_official_teacher.md)、[32 评测](32_browsecomp_plus_vllm.md)；所有推理字段见 [60 参数](60_parameters.md)。无需设置新的“允许多调用”开关。

## 1. 共同约定

一轮是一次 assistant 生成。该轮可以提出多个工具调用，执行器按输出顺序执行，每个调用分别返回结果；本轮结果全部追加后才开始下一轮生成。多个调用不会仅因数量大于 1 被拒绝，也不会在第一个 `</tool_call>` 处截断生成。

同轮多调用与执行端并发是两个概念：本地工具目前按顺序执行，同题批次不会创建额外线程。独立问题仍可通过 WORKERS、NUM_WORKERS 或 VLLM_CONCURRENCY 并发处理。

同轮适合相互独立的请求。需要从搜索结果得到 docid、链接或浏览器游标的调用应放在下一轮；不能在尚未收到结果时把猜测当作观测。工具白名单、参数类型、上下文预算、唯一调用 ID、结果真实性和引用校验仍生效。

## 2. 入口与协议分类

| 场景 | 入口 | 工具调用表示 | 结果表示 |
|---|---|---|---|
| Baseline / Plain / Beacon 浏览器评测 | 各方法 46 | Qwen 模板中的连续工具块，解析为 `tool_calls` 列表 | 每个调用一条 tool 消息，关联 tool_call_id |
| 三方法 official / original 评测 | 各方法 48 / 49；Baseline 另有 50 / 51 读取入口 | 连续 JSON `<tool_call>` 块 | 每个调用一个 `<tool_response>`，按顺序关联 |
| 旧 Beacon BrowseComp-Plus 测试 | 42 | 使用所选文本协议；同样支持一轮多个调用 | 共用文本执行器 |
| original / original-read 采集 | 34 / 35 | 保留 PROMPT_DATA 中的原始文本协议 | 多条结果消息 |
| official / official-read 原生教师 | 36 / 37，TEACHER_PROTOCOL=native | API `tool_calls` 列表 | 按原始 ID 分别回传 role=tool |
| official / official-read 文本教师 | 36 / 37，TEACHER_PROTOCOL=text | 连续 JSON `<tool_call>` 块 | 多条结果消息；可配置格式错误反馈 |
| openseeker 采集 | 38 | 一个 `<tool_calls_begin>…</tool_calls_end>` 批次中包含多个调用 | 多条结果消息 |
| 原生浏览器教师 | 41 | API 原生调用，经名称映射接入 browser.search/open/find | 每个调用一条带 ID 的 tool 消息 |

official 的 search.query 仍是单个非空字符串。要在一轮搜索两个问题，应提交两个 search 调用；不会把参数改成数组。original/openseeker 的参数继续遵循各自 schema。只有浏览器协议支持游标、行号等浏览功能，不能混用格式。

### 文本示例

```text
<think>分别检索两条独立线索。</think>
<tool_call>{"name":"search","arguments":{"query":"first clue"}}</tool_call>
<tool_call>{"name":"search","arguments":{"query":"second clue"}}</tool_call>
```

执行器依次追加两条结果，然后模型继续生成。official/original 本地评测以 `<tool_response>` 或 assistant 结束标记作为调用批次的生成边界；该观测起始标记不会作为模型生成的证据写入历史。final answer 的 `</answer>` 仍是合法停止边界。openseeker 继续用 `</tool_calls_end>` 结束整个批次，浏览器继续使用其原生边界。

### 原生教师示例

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [
    {"id":"a","type":"function","function":{"name":"search","arguments":"{\"query\":\"first clue\"}"}},
    {"id":"b","type":"function","function":{"name":"search","arguments":"{\"query\":\"second clue\"}"}}
  ]
}
```

两个 ID 分别得到一条工具结果，下一轮请求包含该 assistant 消息和两条结果。学生文本转换将两个调用保留在同一个 assistant 消息中；工具正文仍分别标记为可压缩区域，且不参与 assistant 的回答损失。

## 3. 参数口径

采集脚本的普通变量名带 `SA_`，例如 SA_TOOL_COUNT。评测使用 `SA_GENERATION__`，例如 SA_GENERATION__TOOL_COUNT。表中说明计数含义；不同入口的实际默认值以对应 SH 为准，36/37 的完整默认值见 [23 参数表](23_official_teacher.md#5-参数说明)。

| 参数 | 口径 | 对多调用的影响 |
|---|---|---|
| TOOL_COUNT | 单题所有轮次累计的工具调用对象数 | 一轮 3 个调用消耗 3 次；不按轮计数。剩余 2 次时遇到 3 个调用，整批因预算不足被拒绝，不只执行前两个 |
| MAX_TURNS | 单题 assistant 生成轮数上限 | 一轮输出 3 个调用只占 1 轮；无调用的中间思考也占轮数 |
| MAX_NEW_TOKENS（评测） | 单轮 assistant 输出 token 上限 | 覆盖本轮推理和全部调用；还受 MAX_CONTEXT 剩余空间限制 |
| MAX_TOKENS（采集） | 单次教师请求的 completion 上限 | 包含 reasoning 和全部调用；实际请求取其与 MAX_TOTAL_TOKENS 剩余额度的较小值 |
| MAX_TOTAL_TOKENS（采集） | 单题累计 completion_tokens | 不含输入 token；不是学生序列长度，也不是每个工具的预算 |
| MAX_CONTEXT（评测） | 当前轮输入与输出的 token 总上限 | 多条观测都会进入后续输入；Beacon 按压缩前序列检查 |
| MAX_HISTORY_CHARS（采集） | 下一请求之前的 API 历史 JSON 字符总量 | 包含全部调用、ID、推理和结果；不自动摘要或裁掉旧消息 |
| MAX_TOOL_TOKENS（文本评测） | 每条结果消息的 token 上限 | 分别检查每个结果，不是整批结果的合计上限；原生浏览器使用共享字符策略 |
| TOPK / SNIPPET_TOKENS | 每次 search 的返回篇数 / 每篇片段长度 | official 固定 5 / 512；一轮两次 search 各自执行这套限制 |
| READ_TOKENS | 文本旧工具的正文 token 上限 | official-read 返回全文，不用它截断；浏览器使用 open 的行范围和共享字符策略 |
| OBSERVATION_WINDOW | 推理时保留的最近工具轮次数，0 保留全部 | 同一批次的结果一起归档；不是保留最近几个工具对象。正式原生训练对齐要求 0 |
| WORKERS（采集） | 同时进行的独立问题数 | 不表示同题工具并发数 |
| NUM_WORKERS（Beacon） | 本地模型副本 / GPU 工作进程数 | 每个副本独立处理问题，不拆分同题批次 |
| VLLM_CONCURRENCY | 每个 vLLM 副本的并发问题数 | 不改变一轮可提交的工具调用数量 |
| TOOL_CALL_RETRIES（文本评测） | 非法调用格式的修正次数 | 多调用本身不是错误；不重试实际执行异常 |
| MAX_RECOVERABLE_TOOL_ERRORS（文本采集） | 单次整题尝试内允许追加的格式错误反馈总数 | 仅 36/37 text 可非零；native 必须为 0。多调用不消耗该额度 |
| MAX_CONSECUTIVE_TOOL_ERRORS | 连续格式错误反馈上限 | 成功执行一个完整批次后清零；仅恢复开启时生效 |
| ATTEMPTS / QUESTION_RETRIES | 同一 HTTP 请求尝试次数 / 失败整题额外从头运行次数 | 与同轮调用数量、格式反馈上限相互独立 |

例：MAX_TURNS=10、TOOL_COUNT=6，前三轮分别提出 2、1、3 个调用，累计用完 6 次工具预算；下一轮仍可直接回答。如果下一轮再提出工具请求，会因单题工具预算耗尽终止。提高 TOOL_COUNT 不会提高单轮输出 token 限制。

## 4. 结果关联与失败

official 原生教师在执行前校验整个批次的函数、参数、结束原因、批内及跨轮 ID 唯一性和剩余工具预算。非法第二个调用也会使整个批次在执行前被拒绝。通过检查后按顺序执行，逐条记录真实结果；后续调用因索引或运行异常失败时，已取得的结果保留在原始历史与 tool_executions 中，整条轨迹为 failed。

原生归档必须每个调用恰好对应一个结果，顺序、ID 和执行正文一致。缺失、重复、乱序或篡改结果均无法通过转换校验。文本 official 归档按调用顺序匹配结果；兼容分开的结果消息和同一消息内的多个 tool_response 包装，数量必须一致。

text 的非法 JSON、混合协议、未知工具、参数错误可按配置获得反馈；整批合法多调用直接执行。旧 `official_requires_one_call` 不再由新采集产生，仅在重验历史反馈时识别。含恢复反馈的轨迹可判分，但训练准备仍会过滤，避免监督错误调用。

`completed` 代表交互完成；39 的 `verified.jsonl` 代表答案通过本地裁判；40 还要核对完整判分清单和哈希、重新验证轨迹、按学生 tokenizer 计长并分组划分。上述状态都不保证每条引用的语义支持已被自动证明。

## 5. 版本与旧数据

| 字段 / 配置 | 当前值 | 旧版本处理 |
|---|---|---|
| official 任务提示词版本 | browsecomp-plus-official-task-v2 | v1 的原文仅用于旧转换归档校验 |
| teacher_prompt_version | official-search-agent-v3 | v1 / v2 原始教师提示词仍可验证；缺省按 v1 |
| conversion_version | official-native-to-text-v2 | v1 按当时的学生提示词重新转换，保持派生 messages 原样 |
| api_history_version | deepseek-official-tools-v1 | 原生 API 列表格式未变，无需更换此字段 |
| 文本边界版本 | official-tool-boundaries-v5 | v1–v4 仅用于旧前缀验证 |
| 新文本反馈版本 | 3 | 旧反馈 1 / 2 按原始错误和正文验证 |
| 36/37 默认 PROFILE | flash_native_tools_v3 | 新提示词使用新目录，保留旧库与旧判分 |

旧提示词常量集中在 `search_comp/data/official_legacy.py`，不用于新请求。`browsecomp_plus_official.system_prompt(version=...)` 的版本参数供归档转换使用，不是 SH 单调用开关。旧恢复反馈校验中的数量判断只重验历史拒绝事实，不限制当前执行。

新提示词改变采集身份，36/37 native 和 text 均应使用新 PROFILE。旧 v1/v2 原生成功记录可继续验证和判分，不能把其中真实使用过的旧提示词伪装成 v3。旧失败记录无法补造未执行的工具结果；需要新流程从头重采。已有 prepared 数据和旧检查点不会原地改写；若要训练模型学习同轮多调用，应重新准备包含相应示范的新数据版本。

原始 PROMPT_DATA 模式保留外部训练 system 原文。需要自定义多调用提示词时，在数据来源端创建新的版本；不要修改旧记录中的 system 来冒充真实交互。更新评测行为后建议启动新评测任务，避免把旧停止策略和新策略的预测混入同一次比较。

## 6. 代码位置与验证

| 职责 | 共享实现 |
|---|---|
| official 文本 schema、整批预检 | data/tool_recovery.py、offline/tools.py |
| 原生调用列表、ID 关联、文本转换 | data/official_native.py |
| 原生教师采集及逐条执行归档 | experiments/official_teacher.py |
| 六种采集模式的公共调度 | experiments/trajectory_collection.py |
| 文本观测匹配与证据校验 | data/official_collection.py |
| Baseline / Plain / Beacon 文本评测 | evaluation/tool_agent.py、evaluation/vllm_client.py |
| 原生浏览器评测 | evaluation/qwen_native_browser.py、offline/native_browser.py |
| 上游 SFT 适配 | data/browsecomp_sft.py |

```bash
python -m pytest -q tests/test_browsecomp_multi_calls.py tests/test_official_native_teacher.py tests/test_official_boundaries.py tests/test_tool_call_recovery.py tests/test_original_sft_inference.py tests/test_browsecomp_official_task.py tests/test_browser_collection.py tests/test_qwen_native_data.py tests/test_vllm_browsecomp_plus.py tests/test_beacon_evaluation.py
```

这些回归测试覆盖批次结果、预算不足、非法第二个调用、归档篡改、文本格式转换、监督区域和本地服务请求；不调用真实教师 API，也不下载模型权重。真实 GPU 推理和检索速度需在 Linux 实验环境验证。
