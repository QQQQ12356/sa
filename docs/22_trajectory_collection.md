# 22 DeepSeek 轨迹采集与本地校验

本流程使用 `deepseek-flash` 回答已准备好的 BrowseComp-Plus 测试题，执行项目现有的本地语料工具，保存多轮推理、搜索、观测和最终回答。随后使用独立的本地模型检验答案，计算现有 EM/F1，导出校验正确的轨迹，再按训练模型 tokenizer 计长和分组划分。

正式运行使用 Linux；Windows 可修改文件、执行不依赖模型的检查。先按 [10 环境](10_environment.md)、[20 数据](20_data.md)、[35 检索索引](35_browsecomp_plus_dense.md) 准备完整 BrowseComp-Plus 题集、官方 Lucene BM25 索引及本地 tokenizer。新流程复用现有索引校验，不会自动下载语料，也不会启动或调用远程裁判。

## 1. 模式与入口

每个模式都有独立 SH/PY 入口。只修改 SH 中的参数，然后用 `bash 路径` 执行，不追加命令行参数。

| 模式 | Bash 入口（位于 `scripts/data/sh/`） | 提示词与工具 |
|---|---|---|
| original | `34_collect_browsecomp_plus_original.sh` | 从 `PROMPT_DATA` 读取已保留的原始 SFT system；搜索，禁用文档读取 |
| original-read | `35_collect_browsecomp_plus_original_read.sh` | 同一原始 system；允许原始协议的文档读取工具 |
| official | `36_collect_browsecomp_plus_official.sh` | 复用项目官方任务适配：单次 search、5 个 512-token 片段和三字段回答 |
| official-read | `37_collect_browsecomp_plus_official_read.sh` | 官方任务适配，额外允许 get_document 返回全文 |
| openseeker | `38_collect_browsecomp_plus_openseeker.sh` | 复用训练提示词的本地语料能力适配，search/visit；可指定单一 `PROMPT_DATA`，留空用内置 Polar system |
| 本地检验 | `39_judge_browsecomp_plus_trajectories.sh` | 独立模型判定答案语义正确性，保留 EM/F1 |
| 训练准备 | `40_prepare_browsecomp_plus_trajectories.sh` | 只接受检验完整成功且指纹匹配的 verified.jsonl，计长、筛选、分组划分 |

`official` 指项目现有的官方任务文字及工具语义适配，不表示运行了外部 Qwen-Agent。`original` 两种模式不改写保存的 system，模式之间只改变本地读工具的可用性；如果模型调用未启用工具，该题记录失败。`PROMPT_DATA` 只提供 system/tools，不把其中的示范答案带入生成。

这些入口保留训练时的文本工具协议，不向 DeepSeek API 额外声明另一套原生 function tools。API 请求历史与训练轨迹分别保存：`api_messages` 保留返回消息原始的 `content` 和 `reasoning_content`，下一轮只追加消息和工具观测；训练用的 `messages` 才将推理包装为 `<think>...</think>`，与既有 ChatML 编码兼容。不会把训练包装后的消息重新发给 API。工具调用按模型生成的 `<tool_call>` 执行，观测保存为 `<tool_response>`。没有伪造模型搜索、推理或最终答案。

## 2. 首次运行

1. 修改选定采集 SH：填写题集目录、本地 tokenizer、目标数量和版本名。original 两模式必须填写由 `25_prepare_browsecomp_sft.sh` 以 `SYSTEM_PROMPT_MODE=original` 产生的、仅含单一 system 的 JSONL。official 两模式必须准备 Qwen3-0.6B tokenizer。
2. 在外部终端设置 `DEEPSEEK_API_KEY`。密钥不写入脚本或归档。确认数据和预算后运行采集入口，例如：

   ```bash
   export DEEPSEEK_API_KEY='在当前终端设置实际密钥'
   bash scripts/data/sh/36_collect_browsecomp_plus_official.sh
   ```

3. 在独立环境启动本地 OpenAI 兼容裁判模型服务。以 vLLM 为例，模型名称必须与检验脚本 `MODEL` 一致：

   ```bash
   CUDA_VISIBLE_DEVICES=0 vllm serve /models/your-local-judge \
     --host 127.0.0.1 --port 8010 --served-model-name sa-trajectory-judge
   ```

   多 GPU 副本可以分别监听 8010、8011 等端口；每个端口使用相同模型和名称。端点必须为 `http://127.0.0.1:端口/v1` 或 `http://localhost:端口/v1`，多个端点以逗号分隔。若服务开启鉴权，在调用终端设置 `SA_VLLM_API_KEY`。
4. 修改 39 的 `COLLECTION_DIR`、`URLS`、`MODEL` 和并发参数，运行检验。每个本地端口均先通过正例/反例校准；任一端口未通过则停止。检查输出的 `manifest.json`，只有 `complete=true` 的检验任务可进入下一步。
5. 将该检验目录的 `verified.jsonl` 填入 40 的 `INPUTS`，填写与后续训练完全相同的模型 tokenizer 路径和新 `PROFILE`，运行训练准备。空 verified 文件不能形成可训练数据；超长轨迹会过滤，并保留拒绝记录。
6. 在 Plain 或 Beacon 的 `11_train_research.sh` 中设置 `SA_DATASET_NAME=browsecomp-plus-deepseek-trajectories`，将 `SA_DATASET_DIR` 指向新 prepared 版本。其余训练参数沿用 [30 Plain](30_plain.md) 或 [31 Beacon](31_beacon.md)。

## 3. 采集参数

下表字段均对应 SH 中的 `SA_` 导出变量；实际默认值以各 SH 为准。

| 参数 | 意义与约束 |
|---|---|
| `PROFILE` | 同一模式下的采集版本名。只允许字母、数字、下划线、连字符；沿用原名称即可续收，代码和生成配置变化自动记录历史 |
| `BENCHMARK_DIR` | 已准备的 benchmark 根目录，含 prepared/questions.jsonl、清单、语料和索引 |
| `PROMPT_DATA` | 单一训练 system 的 prepared JSONL；original 必填，openseeker 可选；official 不使用此覆盖 |
| `TOKENIZER_PATH` | 本地工具观测裁剪 tokenizer；不声称与远端 DeepSeek 分词完全一致 |
| `SNIPPET_TOKENIZER_PATH` | official 必填的本地 Qwen3-0.6B tokenizer，用于官方片段语义及身份校验 |
| `TARGET_COUNT` | **该版本累计可复用完整轨迹目标数**，正整数：包含已正确及完整未校验题，不包含已判错题。不是本次增量或纯正确数量；不超过规范化去重后的题数 |
| `WORKERS` | 同时处理的问题数，正整数。每题独立消息和工具状态，远端生成并发；共享索引搜索通过锁串行，避免共享检索器状态冲突 |
| `PROGRESS_INTERVAL` | 进度心跳秒数，正有限数，默认 10；即使所有题都在等待 API 也定时输出。完成一题时立即更新，可在同一版本续收时调整 |
| `RETRY_FAILED` | true 时可重试历史采集失败和本地明确判错的题，并允许 QUESTION_RETRIES 控制本轮重试；false 只处理未开始及中断任务，且禁用本轮整题重试。已正确和完整未校验题始终跳过 |
| `QUESTION_RETRIES` | 非负整数，默认 0。本次运行每题首次失败后额外完整执行的次数；2 表示本次最多 3 次尝试，成功即停止。仅 RETRY_FAILED=true 时生效 |
| `TEACHER_URL` / `TEACHER_MODEL` | HTTPS API 基址和模型名，默认 DeepSeek 官方基址及 deepseek-flash |
| `THINKING` | enabled 或 disabled，显式控制思考模式 |
| `EFFORT` | low/high/max，思考强度；仅思考开启时有效 |
| `TEMPERATURE` | 请求温度 0..2；思考开启时服务端忽略，关闭思考后才控制采样 |
| `TOP_P` | 请求范围 (0,1]。Flash 思考开启时有效范围为 0.95..1，低于 0.95 按 0.95；关闭思考时固定为 1 |
| `MAX_TOKENS` | 单次请求输出 token 上限，包含 reasoning；输出因 length 结束记失败，不将残缺回答导出为完整轨迹 |
| `MAX_TOTAL_TOKENS` | 单题所有轮次 completion_tokens 总预算；每轮实际请求不超过剩余预算。不包含输入 token，也不是模型上下文窗口 |
| `MAX_TURNS` | 单题最大 assistant 生成轮数；到达上限仍未回答记失败 |
| `MAX_HISTORY_CHARS` | 单题后续请求历史字符上限，不静默截断。不是精确 token 计数；远端会校验自身上下文限制 |
| `TIMEOUT` | 单次 HTTP 请求超时秒数，正有限数 |
| `ATTEMPTS` | 单次 HTTP 请求最多尝试次数。429、指定 5xx 和网络故障指数退避；400/401/403 等立即失败 |
| `TOPK` | 搜索结果数，official 固定 5 |
| `SNIPPET_TOKENS` | 搜索片段 token 上限，official 固定 512 |
| `READ_TOKENS` | original-read/openseeker 读取观测 token 上限；official-read 按现有工具语义返回全文，仍受请求历史及远端上下文限制 |
| `TOOL_COUNT` | 每题工具调用总上限；超额整批拒绝，不执行半批 |
| `PYTHON_BIN` | Linux Python 路径，默认当前 python；先激活项目环境 |

DeepSeek 参数语义依据 [官方思考模式文档](https://api-docs.deepseek.com/guides/thinking_mode/) 和 [Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/)，核对日期为 2026-11-30。归档保存**实际请求参数**；服务端忽略或映射的参数不能作为独立有效实验变量。脚本不提供不受该接口保证的随机种子。

## 4. 去重、恢复与并行

采集目录为 `artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/<模式>/<PROFILE>/`。SQLite 是任务状态的唯一来源；原题按去首尾/重复空白、忽略大小写后的 SHA256 去重。已正确题不再提交，完整但未校验的题先复用，明确判错的题可按 RETRY_FAILED 重采。同一采集目录按题只导出最新轨迹；历史尝试保存在数据库的 question_attempts 表，不覆盖判分目录中的原记录。不同模式、不同 PROFILE 仍具有独立任务集，可在同题上做对照。

重复运行同一 SH 即续收。将 `TARGET_COUNT` 从 100 改为 200，只会补齐到累计 200；调小不会删除既有轨迹。源码、API 历史格式、模型、采样、预算、tokenizer 路径等变化不再阻断续收：终端列出变化字段，完整旧/新配置保存在 identity_history.json，新增轨迹携带 collection_revision，任务清单也记录本次 revision。旧状态库自动迁移，无需删除 state.sqlite、修改 identity 或换 PROFILE；旧轨迹按原样保留。

仍检查来源、模式、有效 system 文本，以及 benchmark 清单中的 questions_sha256/corpus_sha256。更换这些身份字段应建立新 PROFILE，避免将不同任务协议或题集混在一起。需要严格控制模型、采样和预算的对照实验，也建议分别使用 PROFILE；允许续收不表示历史样本均由最新配置生成。

每次启动会读取当前采集目录下的 judgments/*/manifest.json 及 scored.jsonl，将有效的本地判定同步到状态库。新判分文件会校验 scored_sha256，旧版未记录该字段的文件仍可使用；只有 verified.jsonl 时检查其已有指纹。判分按原题、参考答案、消息轨迹和生成答案共同匹配，不能把旧尝试的判定应用到同题的新轨迹。未知判定不覆盖已有结论；同一条轨迹已有有效正确判定时保持正确，不因另一次负面判定而重新采集。检验任务中已有的有效 A/B 可用于续收，即使该次任务因其他题未知而 complete=false；训练准备仍要求完整检验成功。

例如已有 5 条完整轨迹，尚未校验时继续目标 100，只需再收集 95 条。如果其中 1 条后来被明确判错，则其余 4 条继续复用；RETRY_FAILED=true 时该错题可重采，成功后作为未校验轨迹等待重新检验。TARGET_COUNT 仍不代表最终有 100 条判定正确的数据。

同一版本只允许一个调度进程，内部按 WORKERS 并行。另一个进程会因 `collection.lock` 已存在而停止。正常退出自动清理锁。机器断电或强杀留下锁时，**先确认原采集进程已退出**，再只删除该采集目录中的 collection.lock 后重启；不能删除 state.sqlite。重新打开数据库时，遗留 running 任务转为 interrupted，再次提交。

每题完成后立即提交数据库；本次采集退出及下次启动时从数据库重建 JSONL 导出。失败题保留最后一次的部分消息、原始响应及失败类型。目标未达到时任务以失败状态退出，便于调度发现；已完成记录可继续复用。HTTP 超时重试无法保证服务端只生成一次，但本地不会重复导出已完成问题；中断发生在服务端完成而本地提交之前时，该题可能需要重新请求。

需要在同一次运行内自动重试失败题时，可设置 `RETRY_FAILED=true`、`QUESTION_RETRIES=2`：首次失败后最多再完整 rollout 两次，成功即停止，每次都重新从该题初始提示词执行。每次尝试分别受 MAX_TURNS、MAX_TOTAL_TOKENS、TOOL_COUNT 等预算约束，历史结果保存在 question_attempts；整题重试会增加 API 费用。达到全局 TARGET_COUNT 后也会停止，不保证每个失败题都用满重试额度。

QUESTION_RETRIES 是本次启动的额外尝试上限，重新运行脚本会重新计算该上限；数据库 attempts 仍累计全部历史次数。它与 ATTEMPTS 不同：ATTEMPTS 只重试同一次 HTTP 请求的网络、限流或指定服务端故障，不重启整条轨迹。本地裁判判错的题在下一次采集启动同步判分后才可重采；完整未校验轨迹不会因为 QUESTION_RETRIES 增大而被重复采集。summary.json 的 attempts_this_run/retries_this_run 记录本次实际整题尝试及额外重试次数；进度中的 finished/failed 也按本次尝试次数累计。

### 4.1 实时进度

采集启动时先显示已有完整轨迹数，此后每隔 `PROGRESS_INTERVAL` 秒及每题写入数据库后输出一行进度。长时间等待模型响应时仍有心跳，不需要等整题完成。主调度线程统一输出，避免多个工作线程相互覆盖日志。

```text
[collect] completed=12/100 (12.0%) reused=10 finished=3 failed=1 in_flight=8 elapsed=60s eta=2640s requests=25 input_tokens=100000 cache_hit=80000 cache_miss=20000 cache_rate=80.0% cache_reported=25/25 output_tokens=12000 active=42:api/t3/10s status=running
```

`completed` 是该版本可复用完整题数，包含 `reused`，排除已判错题；`finished` 与 `failed` 只计本次执行。启动日志和 summary.json.judgments 分别列出已正确、已判错、未校验数量。ETA 依据本次新增成功题的平均速度估算，尚无新增成功题时为 unknown，失败和题目难度变化会影响估算。`active` 最多展示 5 个在途题目的 ID、当前阶段、轮数及阶段等待秒数；全部在途状态见 `progress.json`。`api` 表示正在等待远端响应，`tools` 表示执行本地工具，`queued` 表示已提交工作池。

根目录 `progress.json` 是最近快照，每次采集任务的 `jobs/<run>/progress.json` 和 `console.log` 保存该次进度证据。`summary.json.usage_this_run` 记录本次用量，不把续收前已完成轨迹重复记为本次消耗。再次运行的根目录快照会更新，历史任务目录保留。

### 4.2 输入缓存与用量

DeepSeek 的 [上下文缓存](https://api-docs.deepseek.com/guides/kv_cache/) 默认由服务端启用，按已经持久化的相同输入前缀匹配；客户端没有必须设置的缓存开关或可持久保存的 KV 句柄。程序保持 system、题目、已有 assistant 消息和工具观测的文本及顺序不变，只在末尾追加新内容。单次请求发生传输重试时，复用同一份序列化请求体，避免重写前缀。

此前把独立 `reasoning_content` 转成 `<think>` 后放回请求 `content` 的做法，会改变服务端看到的消息，因此已移除。训练轨迹仍保留完整推理；API 历史另存原始字段。按照 [官方思考模式说明](https://api-docs.deepseek.com/guides/thinking_mode/)，当前不传原生 `tools` 的文本协议下，服务端会忽略历史的独立 `reasoning_content`；保存该字段用于追溯，并不声称它一定参与下一轮上下文或缓存。

服务端缓存按尽力而为策略运行，写入需要时间，闲置后可能回收，无法保证完全避免重复 prefill。不同题可以共享相同 system 前缀，但不能把一题的工具观测或答案加入另一题来追求命中；程序也不会为预热缓存额外发出付费请求。不要在 system 或已有历史中插入时间戳、进度、动态任务 ID，也不要每轮改写历史工具输出。

每条完整或失败轨迹的 `usage`、实时进度、任务进度归档和根目录汇总保存以下指标，原始 API 响应仍在 `api_responses`：

| 用量字段 | 含义 |
|---|---|
| `requests` | 已收到 API 响应的请求数，包含最终因截断或格式失败的响应；不含未收到有效响应的传输重试，不能作为服务端完整账单 |
| `prompt_tokens` / `completion_tokens` | 服务端报告的输入/输出累计 token 数；`prompt_reported_requests` 表示有输入统计的响应数 |
| `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` | 服务端同时返回两个缓存字段时，累计缓存命中/未命中的输入 token 数 |
| `cache_reported_requests` | 返回完整缓存统计的响应数；终端 `cache_reported=a/b` 可判断缓存统计覆盖率 |
| `cache_hit_rate` | 已报告缓存统计中的命中 token /（命中 + 未命中 token）；无可用统计时为 null，终端显示 unknown |

缓存命中只减少可复用输入的计算与计费，输出仍需生成。代码不硬编码服务端价格；实际节省应结合用量记录和对应服务的账单核对，特别是无响应的超时请求。

## 5. 校验与训练准备参数

| 39 检验参数 | 意义 |
|---|---|
| `COLLECTION_DIR` / `RUN_NAME` | 源采集目录及检验标签；每次检验生成新时间戳目录，不覆盖旧结果 |
| `URLS` / `MODEL` | 本地模型端点列表及服务名称；所有端点先校准，再按题序轮转分配 |
| `WORKERS` | 并发校验请求数；可大于端点数，由模型服务批处理 |
| `ATTEMPTS` | 网络或格式失败的最多尝试次数；有效 B 判定不重试 |
| `MAX_TOKENS` / `TIMEOUT` | 单次校验生成预算、超时秒数；截断或超时按未知处理 |
| `ENABLE_THINKING` | 本地模型模板开关，默认 false；模型须支持 OpenAI 兼容 chat completions 和该模板参数 |

检验使用模型实际生成的最终回答：先去除推理包装和答案标签，再复用 `extract_exact_answer` 提取 Exact Answer/Final Answer 等字段。原题金标准仅用于该阶段，未进入采集模型请求。EM/F1 调用项目现有函数；语义判定独立，允许 EM=0 而本地模型判为正确。

`scored.jsonl` 保存所有完整轨迹及逐题 em/f1、judge_score、原始判定与重试记录；`verified.jsonl` 只保存 judge_score=1 的轨迹。无效输出、服务错误或截断为 null，计入总分母并令 complete=false，退出失败，不能直接用于训练；有效错误为 0。检验汇总的分母是本次采集完整轨迹快照，不包含未采集题或采集失败题，因此**不能当成整套 BrowseComp-Plus 的准确率**。需要重新判定时重跑 39，生成独立新版本；不覆盖原有证据。

| 40 训练准备参数 | 意义 |
|---|---|
| `INPUTS` | 一个或多个 verified.jsonl；对应检验必须 complete=true、来源正确、文件哈希匹配，且只包含一个模式 |
| `PROFILE` | 新 prepared 版本名；已有目录拒绝覆盖 |
| `MODELS` | 计长 tokenizer 列表，路径身份须与训练 MODEL_PATH 完全一致 |
| `MIN_LENGTH` / `MAX_LENGTH` | 完整轨迹 token 长度范围；超长拒绝，不静默截断 |
| `WORKERS` | CPU 分词进程数，独立于采集/检验并发 |
| `SEED` | 按原始 question_id 哈希分组划分的种子，避免同题跨 split |
| `VAL_FRACTION` / `TEST_FRACTION` | 验证及轨迹测试比例，均 >=0，和 <1；小样本可能为空，并非精确配额 |

## 6. 训练与独立评测隔离

新数据的来源身份固定为 `browsecomp-plus-deepseek-trajectories`，不同于上游 `browsecomp-sft`、research 和 openseeker。prepared 位于 `artifacts/datasets/browsecomp-plus-deepseek-trajectories/prepared/<PROFILE>/`；Plain/Beacon 的训练产物仍分别位于 `artifacts/experiments/<method>/browsecomp-plus-deepseek-trajectories/<run>/`，每次训练有独立配置、清单、数据指纹和检查点。不同方法可以读取同一个只读 prepared 版本，不能共享可写实验目录。

采集题来自测试集。使用这些题训练后，同题不能继续作为独立泛化评测。新来源的 BrowseComp/BrowseComp-Plus 正式评测强制 `OVERLAP=filter`，沿用现有训练题重合审计，保留 overlap.json 并剔除实际训练题；过滤后没有题会明确报错。验证/轨迹测试划分仅衡量该采集来源的保留示范表现，报告时应注明来源。

official 两模式使用 Plain/Beacon 的 48 入口，original 两模式使用 49；`ALLOW_VISIT` 必须与训练模式一致，程序会检查。openseeker 使用对应训练提示词路径。46 的浏览器协议属于另一种实验协议，若用于跨协议对照，需在结果中标明差异。新来源不提供自动混合入口；保持模式分开准备及训练。

## 7. 核心产物与检查

| 相对采集目录 | 内容 |
|---|---|
| `collection.json` / `identity_history.json` | 当前采集身份及所有配置 revision；旧记录可追溯，不因代码变化丢失 |
| `state.sqlite` | 按题去重、最新轨迹、本地判定及 question_attempts 历史尝试；旧库自动迁移 |
| `trajectories.jsonl` / `failures.jsonl` | 按题序导出的完整轨迹及最近失败记录 |
| `summary.json` / `progress.json` | 累计完成数量、实时在途状态、ETA、本次输入/输出和缓存用量 |
| `jobs/<run>/` | 每次采集的脚本快照、日志、job 状态及该次 progress.json |
| `judgments/<run>/` | 独立校准、判定记录、正确轨迹、文件指纹与汇总 |

CPU 回归检查：

```bash
python -m pytest -q tests/test_trajectory_collection.py tests/test_experiment_contracts.py \
  tests/test_shell_config.py tests/test_browsecomp_official_task.py tests/test_original_sft_inference.py
```

这些检查模拟 HTTP 和本地工具，不产生 API 费用。真实 API、Lucene/Java、tokenizer、vLLM 和多 GPU 吞吐需要在已配置 Linux 环境中用小规模目标数验证，然后扩大 TARGET_COUNT。

## 8. HTML 轨迹报告

统一使用 `scripts/tools/sh/80_dataset_report.sh`，支持已有 OpenSeeker/Research/SFT prepared 数据，也支持本流程的采集、检验和训练准备产物。仅加载 JSONL 与元数据，不加载模型、tokenizer，不调用 API，不重新判分。

例如查看 DS 采集轨迹，先在该 SH 中修改：

```bash
export SA_DATASET_DIR='artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/official/flash_s42'
export SA_SPLIT=auto
export SA_LIMIT=100
export SA_OFFSET=0
export SA_TITLE='DeepSeek BrowseComp-Plus 轨迹检查'
```

然后在 Linux 环境运行：

```bash
bash scripts/tools/sh/80_dataset_report.sh
```

| 参数 | 意义 |
|---|---|
| `DATASET_DIR` | 输入目录或单个 JSONL 文件。可以指向采集 `<mode>/<profile>/`、`judgments/<run>/`、`prepared/<profile>/`，或直接填写 trajectories.jsonl、scored.jsonl、verified.jsonl 等文件 |
| `SPLIT` | 默认 auto；输入为目录时按下表选择。输入为单个文件时直接读取该文件 |
| `LIMIT` | 正数为 OFFSET 后最多展示的记录数；-1 和 0 都表示全量。原始 API 响应可能很大，建议先用 100，小规模检查后再全量导出 |
| `OFFSET` | 跳过的非空记录数，至少 0；多文件按下表顺序连续计数 |
| `TITLE` | HTML 页面标题 |

| 输入目录 | `SPLIT=auto` | `SPLIT=all` | 可显式选择 |
|---|---|---|---|
| prepared | 首个存在的 train/validation/test | 合并存在的 train、validation、test | train / validation / test / normalized / rejected |
| 采集目录 | trajectories；若只有 failures 则读 failures | trajectories + failures | trajectories / failures |
| 检验目录 | scored；若只有 verified 则读 verified | scored，不重复合并其子集 verified | scored / verified |

只含 normalized 或 rejected 的目录也可自动读取。目录中不存在所选文件时明确报错，不悄悄换到另一阶段。报告不自动寻找“最新检验”；应明确填写需要查看的 `judgments/<run>`，以保留版本身份。

报告输出为输入目录下的 `reports/<run>/dataset.html`；直接输入 JSONL 时输出到其父目录的 `reports/<run>/`。每次报告使用独立目录并归档配置、日志，不覆盖原始数据。HTML 是可直接离线打开的单文件，包含所选记录及已有 manifest、collection、summary、progress 元数据。

页面展示原始问题、参考答案、生成答案、推理、工具调用、工具观测、采集状态、模式、本地答案判定、EM/F1、API 用量与缓存命中。可按关键词、观测情况、正确/错误/未校验或未知筛选，并按角色查看消息。完整原始记录中的 `api_messages`、`api_responses` 等字段全部保留，点击展开后查看，避免在默认元数据面板重复铺开。

`Correct` 只表示最终答案通过本地语义裁判，不表示推理过程和证据引用均已验证。采集阶段未校验的记录及校验失败的未知结果会显示为“未校验 / 判定未知”，不推断其正确性。可以查看校验未完整成功时已有的 scored.jsonl 排查问题，但训练准备仍要求检验 complete=true 且 verified.jsonl 指纹匹配。筛选和统计只针对当前导出的记录，不能当成完整数据集成绩。

报告回归检查：`python -m pytest -q tests/test_render_dataset_html.py`。其中 Node.js 可用时会验证离线页面的筛选、导航、折叠和安全文本展示；无 Node 时仅跳过该项交互检查。


未训练 baseline 的对照入口为 48 official、49 original、50 official-read、51 original-read，见 [32](32_browsecomp_plus_vllm.md#6-baseline-独立协议测试)。它不读取训练权重，也不自动继承训练题重合过滤；对照前必须核对实际题目 ID。
