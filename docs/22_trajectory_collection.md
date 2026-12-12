# 22 DeepSeek 轨迹采集与本地校验

按数据集分类的同级 official-read 入口现位于 `scripts/data/<dataset>/`，覆盖 HotpotQA、NQ、TriviaQA、2Wiki 和 MuSiQue。完整准备、train-only 选题和 held-out 保护见 [多数据集核心手册](datasets/README.md)。本页继续解释共享采集机制。

MuSiQue train 的同级独立流程为 **46 资源 → 47 选题 → 48 official-read 原生采集 → 49 判分 → 50 SFT**，详见 [28 MuSiQue](28_musique_deepseek.md)。本文的六种模式及 34–41 编号专指 BCP；MuSiQue 使用独立语料池和来源身份，不混入 BCP 状态库。

本页维护 BrowseComp-Plus 来源的六种采集模式。HotpotQA train 的独立 **42 准备题 → 43 official-read 采集 → 44 判分 → 45 SFT** 见 [27 HotpotQA DeepSeek](27_hotpotqa_deepseek.md)，复用本地 abstracts/BM25 及共享教师，不使用 Search-R1。

续收、失败次数优先级、496 题旧库迁移与离线候选预览集中见 [25 调度与迁移](25_collection_scheduling.md)。本手册保留六模式主流程、教师参数、校验、训练准备和轨迹报告；协议专题分别见 [23 official 教师](23_official_teacher.md) 与 [24 工具调用](24_browsecomp_tool_calls.md)。

本流程使用 `deepseek-flash` 回答已准备好的 BrowseComp-Plus 测试题，执行项目现有的本地语料工具，保存多轮推理、搜索、观测和最终回答。随后使用独立的本地模型检验答案，计算现有 EM/F1，导出校验正确的轨迹，再按训练模型 tokenizer 计长和分组划分。

正式运行使用 Linux；Windows 可修改文件、执行不依赖模型的检查。先按 [10 环境](10_environment.md)、[20 数据](20_data.md)、[35 检索索引](35_browsecomp_plus_dense.md) 准备题集、语料、所选检索索引及本地 tokenizer。全部六种采集模式均可选 BM25 或 Qwen3-Embedding-8B，默认 BM25。采集复用现有索引校验，不自动下载语料、索引或模型，也不启动或调用远程裁判。

文档分工：本文保留采集总流程、公共参数、39/40 和报告；[23 official 教师](23_official_teacher.md) 集中说明 36/37 的原生教师 → 文本学生、参数与版本兼容；[35 检索](35_browsecomp_plus_dense.md) 负责索引准备。36/37 默认 TEACHER_PROTOCOL=native；本页 3.1、3.2、3.4 的文本调用规则仅适用于显式 text 路径。同轮多调用与各方法评测的共同约定集中在 [24 工具调用](24_browsecomp_tool_calls.md)。

## 1. 模式与入口

每个模式都有独立 SH/PY 入口。只修改 SH 中的参数，然后用 `bash 路径` 执行，不追加命令行参数。

| 模式 | Bash 入口（位于 `scripts/data/sh/`） | 提示词与工具 |
|---|---|---|
| qwen-native（浏览器） | `41_collect_browsecomp_plus_browser.sh` | DeepSeek 原生 function calling，接入 46 的 NativeBrowser，执行 browser.search/browser.open/browser.find，保留游标、行号和引用 |
| original | `34_collect_browsecomp_plus_original.sh` | 从 `PROMPT_DATA` 读取已保留的原始 SFT system；搜索，禁用文档读取 |
| original-read | `35_collect_browsecomp_plus_original_read.sh` | 同一原始 system；允许原始协议的文档读取工具 |
| official | `36_collect_browsecomp_plus_official.sh` | 默认原生教师调用 search；学生仍为文本协议，5 个 512-token 片段和三字段回答 |
| official-read | `37_collect_browsecomp_plus_official_read.sh` | 默认原生教师调用 search/get_document；全文读取，学生仍为文本协议，详见 23 |
| openseeker | `38_collect_browsecomp_plus_openseeker.sh` | 复用训练提示词的本地语料能力适配，search/visit；可指定单一 `PROMPT_DATA`，留空用内置 Polar system |
| 本地检验 | `39_judge_browsecomp_plus_trajectories.sh` | 独立模型判定答案语义正确性，保留 EM/F1 |
| 训练准备 | `40_prepare_browsecomp_plus_trajectories.sh` | 只接受检验完整成功且指纹匹配的 verified.jsonl，计长、筛选、分组划分 |

`official` 指项目现有的官方任务文字及工具语义适配，不表示运行了外部 Qwen-Agent。`original` 两种模式不改写保存的 system，模式之间只改变本地读工具的可用性；如果模型调用未启用工具，该题记录失败。`PROMPT_DATA` 只提供 system/tools，不把其中的示范答案带入生成。

36/37 默认使用 DeepSeek 原生 `tools/tool_calls`，经共享转换器导出当前 official 文本学生轨迹；参数、归档和兼容规则见 [23](23_official_teacher.md)。41 使用 DeepSeek 原生 `tools/tool_calls`，导出 `protocol=qwen-native-browser-v1` 的结构化消息；34/35/38 以及 36/37 的 text 路径沿用文本 API 调用；36/37 的学生轨迹保留原有文本协议和训练编码。两类入口均分开保存 API 历史与训练轨迹：`api_messages` 保留原始 `content`、`reasoning_content`，36/37 的 native 路径与 41 还保留原始 `tool_calls` 和关联调用 ID 的 `role=tool` 结果；下一轮只追加消息。41 的训练消息保留独立推理字段、点号名称的结构化调用和 tool 角色，交给 Qwen 原生模板编码，不手工追加工具说明或拼接 ChatML。原始响应另存 `api_responses`，训练转换不发回 API。

### 1.1 浏览器采集与 46 的对应关系

需要训练 `search/open/find` 时使用 **41**；38 的 `search/visit` 是另一套协议。41 固定 `mode=qwen-native`，API 的 system 与 baseline `scripts/baseline/sh/46_run_browsecomp_plus.sh` 在相同 PROMPT_DATE 下逐字相同，均来自 `qwen_native_browser.system_prompt`。工具参数 schema、检索器、Lucene 高亮及 NativeBrowser 执行逻辑共用；工具读取本地 BrowseComp-Plus 语料，不调用 DeepSeek 内置联网搜索。

| 工具 | 参数 | 行为 |
|---|---|---|
| `browser.search` | `query` 必填，`topn` 可选，`source` 为兼容字段 | 生成搜索游标页，返回排名链接、标题和高亮片段；省略 topn 使用 TOPK |
| `browser.open` | `id` 为链接序号或语料 URL；`cursor` 指定来源页；`loc`、`num_lines` 控制行范围 | 打开或滚动文档；省略 id 可滚动当前页；view_source/source 沿用浏览器兼容语义 |
| `browser.find` | `pattern` 必填，`cursor` 默认当前页 | 在已打开文档中查找文本，生成含匹配链接的新游标页 |

每题拥有独立浏览器，结束后关闭；共享检索器通过锁访问。并行工具调用基于批次开始前的游标快照执行，与 46 一致；依赖新游标的操作应放到下一轮。工具错误返回为观测，模型可继续修正；调用总数超限时整批拒绝。无工具调用的中间思考不会作为最终答案；最终回答须含 Exact Answer/Final Answer/Answer 字段或完整 answer 标签。

41 在 `/chat/completions` 请求的 `tools` 字段声明固定工具列表，使用 `tool_choice=auto`，接受 `finish_reason=tool_calls`，按 API 返回的调用 ID 逐一回传结果。DeepSeek 的函数名只允许字母、数字、下划线和连字符，因此 API 使用 `browser_search/browser_open/browser_find`，执行及训练时明确映射回 `browser.search/browser.open/browser.find`；参数和执行行为不变。

训练 `messages` 与 46 保存的历史采用同一结构：system 是相同基础文本，assistant 独立保存 `reasoning_content` 与 `tool_calls`，工具结果使用 `role=tool` 和 `tool_call_id`。工具 schema 作为独立 `tools` 保存。计长、Plain、Beacon 训练和 46 推理共用 `qwen_native_browser.render_prompt/encode_prompt`，由模型 tokenizer 的 `apply_chat_template` 注入工具并生成 think、调用及观测包装；不再使用通用文本 ChatML 编码。Qwen3.5 模板将结构化调用渲染为 function/parameter 格式，不强行改成 JSON 文本。

40 会逐轮检查：assistant 生成前的 token 必须与 46 对相同历史的输入 token 完全一致，且完整轨迹不能改变已有前缀。system、用户问题、工具正文及模板提供的生成前缀不参与回答损失，只监督 assistant 续写和结束标记。Plain 与 Beacon 读取同一个 prepared 数据版本，输入 token 和监督标签相同；Beacon 另外使用模板定位出的真实工具正文区域进行压缩。quoted tool_response 等用户文本不会被标为工具区域。

prepared manifest 保存 `native_system`、各 tokenizer 的 `native_encoding`（模板、词表、工具定义及上下文版本指纹）和实际采集 revision 对应的 `native_environment`。训练启动与运行时检查指纹；Plain/Beacon 的 46 从 manifest 继承空的 PROMPT_DATE，显式日期冲突、其他协议、OBSERVATION_WINDOW 非 0、题集路径、检索器、TOPK、向量路径、轮次或工具预算不一致都会报错。检查点实际 tokenizer 也必须保持同一契约。Baseline 没有训练 manifest，须在 46 中手工设置相同日期和环境参数。

46 还会比较当前实际语料/索引元数据与采集 revision 归档的指纹，避免相同路径下替换索引后继续声称环境一致。40 不混合不同检索和预算配置的 native revision。切换检索器或索引来源须新建采集 PROFILE；同一库已有的预算 revision 也应按一致配置分别准备训练数据。

正文中的 DSML、手写 `<tool_call>` 或 `<function=...>` 不作为原生 API 调用猜测执行，而是立即以 `expected_native_browser_calls` 失败并保留原始响应。未知工具、无效 JSON 参数、重复调用 ID、截断输出同样失败。最终回答必须包含答案标记，且此前有成功工具观测并检索到文档，否则报 `missing_browser_evidence`。结构检查要求每个调用按顺序得到唯一结果；最终回答中的数字引用及标准行引用必须能对应实际可见的证据或行号。这些检查不证明证据语义支持答案，`completed` 仍须经 39 独立答案判定。39 和 40 同样检查结构与证据，旧 DSML/无观测轨迹不能凭最终答案被放行。

41、训练与 46 共用 `qwen-native-context-v1`：单条工具正文超过 12000 字符时，模型可见部分为前 12000 字符及截取标记。新采集的 `messages` 保存完整结果，API tool 消息保存实际可见结果；渲染训练/推理输入时使用相同截取策略。采集历史仍只追加，不摘要或重写旧消息。原生训练限定 `OBSERVATION_WINDOW=0`，不归档较早观测。MAX_TOTAL_TOKENS/MAX_HISTORY_CHARS 是教师预算，不等同于学生 MAX_CONTEXT；40 按学生实际 tokenizer 过滤完整轨迹，超长拒绝，不再裁掉监督目标。

## 2. 首次运行

1. 修改选定采集 SH：填写题集目录、目标数量和版本名。浏览器模式使用 41：默认题集 v2、TOPK=15、MAX_TURNS=200、TOOL_COUNT=4096，与当前 46 默认一致；首次将 TARGET_COUNT 改为 1–5。41 无需裁剪 tokenizer，但需要 31 下载的高亮 JAR、Java 21 和索引。其他模式须填写本地 tokenizer。original 两模式必须填写由 `25_prepare_browsecomp_sft.sh` 以 `SYSTEM_PROMPT_MODE=original` 产生的、仅含单一 system 的 JSONL。official 两模式必须准备 Qwen3-0.6B tokenizer。
2. 在外部终端设置 `DEEPSEEK_API_KEY`。密钥不写入脚本或归档。确认数据和预算后运行采集入口，例如：

   ```bash
   export DEEPSEEK_API_KEY='在当前终端设置实际密钥'
   bash scripts/data/sh/41_collect_browsecomp_plus_browser.sh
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

浏览器默认采集目录为 `artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/qwen-native/flash_browser_tools/`。39 的 COLLECTION_DIR 默认指向此目录；40 的 INPUTS 仍须替换为实际 `judgments/<run>/verified.jsonl`，MODELS 填训练模型 tokenizer 路径。40 默认 prepared PROFILE 为 `qwen_native_v1_flash_qwen35_L16384_s42`，须与旧文本 prepared 分开。训练后使用 Plain/Beacon 的 46，设置 `OVERLAP=filter`，并对齐 manifest 的检索与预算配置。

长度以新编码重新测量，不能沿用旧 ChatML 的 lengths。较长示范可能超过默认 16384；如选择 32768，应同时将 40 的 MAX_LENGTH、PROFILE 中的长度名和两个训练入口的 TRAINING__MAX_LENGTH 调整到匹配值，并根据显存选择训练配置。新编码不保证每条教师轨迹都能进入目标长度的数据集。

prepare 的 `manifest.json` 同时保存两种长度统计：原有 `distributions` 对应成功规范化并测长的样本（包括后来被筛除的样本）；新增 `prepared_lengths` 对应所有筛选、去重和错误桶采样完成后实际写出的数据，直接读取最终 JSONL 中的 `lengths`，无需重新 tokenize。`prepared_lengths.all` 为三个分片合计，`prepared_lengths.splits.train/validation/test` 为分片统计，每项包含 `count` 和 `distributions`。例如，训练集平均完整轨迹长度在 `prepared_lengths.splits.train.distributions["<tokenizer名称或路径>/total"].mean`。每个 tokenizer 分别统计 `total`、`observations`、`assistant`，单位为 token，包含平均值、最小/最大值、P50/P90/P95/P99 和超长计数；空分片保留 `count=0` 及 `n=0`，不生成虚假的平均值。总平均按样本计算，不是各分片平均值的简单平均。该字段由新 prepare 任务生成，已有 manifest 不会自动改写。

旧版 `flash_browser` 使用手工追加工具说明的文本 API，新版改为原生 tools 且 API system 恢复为 baseline 基础文本，二者采集身份不兼容。保留旧目录，新建 `flash_browser_tools` 或自定义新 PROFILE；不要删除旧数据库或修改旧 identity 来强行续收。新版本内重复运行同一 SH 才是续收。

已经使用原生 tools 的 v3 API 历史可复用：重复运行同一采集 PROFILE 时，导出会从 `api_messages` 转为结构化轨迹，数据库和历史尝试保留；39 也可直接读取旧 v3 的 trajectories.jsonl 并在判定前转换，40 支持从完整 verified 记录转换。无需重新调用教师，只需重新准备新的数据版本。若旧教师看到过超出共享策略的长观测，则拒绝迁移该条，需按新策略重新采集。没有 v3 API 原始历史的手工文本轨迹不能猜测还原。旧检验与新结构化轨迹按相同 API 事实匹配，不因显示格式转换丢失判定身份。

续收会先校验已有浏览器记录。不能迁移或缺少证据的旧记录标为 `failed/error=native_archive_requires_recollection`，日志显示 invalid_native 数量；原始结果仍保存在 question_attempts。RETRY_FAILED=true 时可以重采这些题。即使旧答案曾判为正确，协议或证据不合格也不能继续计入有效完成目标。

## 3. 采集参数

下表字段均对应 SH 中的 `SA_` 导出变量；实际默认值以各 SH 为准。

| 参数 | 意义与约束 |
|---|---|
| `PROFILE` | 同一模式下的采集版本名。只允许字母、数字、下划线、连字符；沿用原名称即可续收，代码和生成配置变化自动记录历史 |
| `BENCHMARK_DIR` | 已准备的 benchmark 根目录，含 prepared/questions.jsonl、清单、语料和索引 |
| `PROMPT_DATE`（仅 41） | YYYY-MM-DD，与 46 的 GENERATION__PROMPT_DATE 对齐。空值首次取运行机器日期，续收沿用归档日期；显式改日期会改变 system，须新建 PROFILE |
| `RETRIEVER` | 全部采集模式可选 `bm25`（默认）或 `qwen3-embedding-8b`（本地查询编码 + CPU FAISS 内积排序）。BM25 在完整官方数据上使用 Lucene。切换检索器须新 PROFILE |
| `VECTOR_INDEX_DIR` | 向量模式必填：33 下载的官方分片快照根目录，或已准备的转换/自编码索引目录；与当前语料版本匹配。BM25 留空 |
| `EMBEDDING_MODEL_PATH` | 向量模式必填：本地 Qwen3-Embedding-8B 模型 commit 目录，与向量清单匹配；不是教师模型、学生模型或 snippet tokenizer。BM25 留空 |
| `EMBEDDING_DEVICE` | 查询编码设备，默认 `cuda:0`，也可设 `cpu`；CUDA 编号相对 CUDA_VISIBLE_DEVICES，不控制远端 DeepSeek 或 FAISS CPU 排序。BM25 不使用该值 |
| `VERIFY_INDEX` | 默认 true，校验所选语料与索引文件哈希；41 还校验高亮资源。false 仍核对必要文件、语料/索引版本和模型来源，不代表跳过来源检查 |
| `PROMPT_DATA` | 单一训练 system 的 prepared JSONL；original 必填，openseeker 可选；official 不使用此覆盖 |
| `TOKENIZER_PATH` | 本地工具观测裁剪 tokenizer；不声称与远端 DeepSeek 分词完全一致 |
| `SNIPPET_TOKENIZER_PATH` | official 必填的本地 Qwen3-0.6B tokenizer，用于官方片段语义及身份校验 |
| `MAX_QUESTIONS` | 本次可参与采集的不同问题数上限，非负整数，默认 0=全部；正数按题集顺序取规范化去重后的前 N 题。同一 PROFILE 可调整范围并复用已有轨迹；失败和重试不会扩展到范围外 |
| `TARGET_COUNT` | **当前题目范围内累计可复用完整轨迹目标数**，正整数：包含已正确及完整未校验题，不包含已判错题。不是本次增量或纯正确数量；不超过 MAX_QUESTIONS 选定的实际题数 |
| `WORKERS` | 同时处理的问题数，正整数。每题独立消息和工具状态，远端生成并发；共享索引搜索通过锁串行，避免共享检索器状态冲突 |
| `PROGRESS_INTERVAL` | 进度心跳秒数，正有限数，默认 10；即使所有题都在等待 API 也定时输出。完成一题时立即更新，可在同一版本续收时调整 |
| `RETRY_FAILED` | true 时可重试历史采集失败和本地明确判错的题，并允许 QUESTION_RETRIES 控制本轮重试；false 只处理未开始及中断任务，且禁用本轮整题重试。已正确和完整未校验题始终跳过 |
| `CANDIDATE_ORDER` | 默认 failure-count：按累计采集失败 + 答案判错次数升序，次数相同按入队顺序；original：启动按原入库顺序，本轮重试排队尾。新题为 0 次优先，次数跨启动累计；完整定义、旧库迁移和预览见 [25](25_collection_scheduling.md) |
| `QUESTION_RETRIES` | 非负整数，默认 0。本次运行每题首次采集失败后额外完整执行的上限；2 表示本次最多 3 次。按 CANDIDATE_ORDER 重新入队，完成即停止；仅 RETRY_FAILED=true 生效 |
| `MAX_RECOVERABLE_TOOL_ERRORS` | 单次整题尝试内允许追加的工具调用错误反馈总数，非负整数。仅 36/37 的 text 路径可设非零；native 默认且必须 0。0 不追加恢复反馈，第一次违规即失败，但固定边界指引、严格协议和证据检查仍生效。仅 official/official-read 支持非零值；与 RETRY_FAILED 无关 |
| `MAX_CONSECUTIVE_TOOL_ERRORS` | 正整数，默认 2。连续允许追加的错误反馈数，成功执行工具后清零；累计总数不清零。仅总数非零时生效，关闭恢复时仍须填写正整数 |
| `TEACHER_PROTOCOL`（仅 36/37） | native（默认）使用原生教师、文本学生；text 使用旧文本采集。切换须新 PROFILE；native 必须 MAX_RECOVERABLE_TOOL_ERRORS=0，详见 [23](23_official_teacher.md) |
| `TEACHER_URL` / `TEACHER_MODEL` | HTTPS API 基址和模型名，默认 DeepSeek 官方基址及 deepseek-flash |
| `THINKING` | enabled 或 disabled，显式控制思考模式 |
| `EFFORT` | low/high/max，思考强度；仅思考开启时有效 |
| `TEMPERATURE` | 请求温度 0..2；思考开启时服务端忽略，关闭思考后才控制采样 |
| `TOP_P` | 请求范围 (0,1]。Flash 思考开启时有效范围为 0.95..1，低于 0.95 按 0.95；关闭思考时固定为 1 |
| `MAX_TOKENS` | 单次请求输出 token 上限，包含 reasoning；输出因 length 结束记失败，不将残缺回答导出为完整轨迹 |
| `MAX_TOTAL_TOKENS` | 单题所有轮次 completion_tokens 总预算；每轮实际请求不超过剩余预算。不包含输入 token，也不是模型上下文窗口 |
| `MAX_TURNS` | 单题最大 assistant 生成轮数；到达上限仍未回答记失败 |
| `MAX_HISTORY_CHARS` | 单题后续请求历史 JSON 字符上限，包含推理、调用参数、ID 和观测，不静默截断。不是精确 token 计数；远端会校验自身上下文限制 |
| `TIMEOUT` | 单次 HTTP 请求超时秒数，正有限数 |
| `ATTEMPTS` | 单次 HTTP 请求最多尝试次数。429、指定 5xx 和网络故障指数退避；400/401/403 等立即失败 |
| `TOPK` | 搜索结果数；official 固定 5，41 默认 15；浏览器显式提供 topn 时使用 topn |
| `SNIPPET_TOKENS` | 搜索片段 token 上限，official 固定 512 |
| `READ_TOKENS` | original-read/openseeker 读取观测 token 上限；official-read 按现有工具语义返回全文，仍受请求历史及远端上下文限制 |
| `TOOL_COUNT` | 每题工具调用总上限；超额整批拒绝，不执行半批 |
| `PYTHON_BIN` | Linux Python 路径，默认当前 python；先激活项目环境 |

41 不提供 PROMPT_DATA、TOKENIZER_PATH、SNIPPET_TOKENIZER_PATH、SNIPPET_TOKENS、READ_TOKENS：提示词固定，浏览器控制观测长度。40 仍需填写训练模型的 MODELS tokenizer 完成计长。

DeepSeek 参数语义依据 [官方思考模式文档](https://api-docs.deepseek.com/guides/thinking_mode/)、[工具调用](https://api-docs.deepseek.com/guides/tool_calls/) 和 [Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/)，核对日期为 2026-12-02。思考模式下不使用不支持的 `tool_choice=required`。归档保存**实际请求参数**；服务端忽略或映射的参数不能作为独立有效实验变量。脚本不提供不受该接口保证的随机种子。

### 限定参与采集的问题数

当前六个采集 SH 使用 `export SA_MAX_QUESTIONS="${SA_MAX_QUESTIONS:-0}"`，允许在启动前由终端设置该上限；未设置时默认 0。旧脚本写死 `export SA_MAX_QUESTIONS='0'` 会覆盖终端的 export，因此需要更新脚本并重启采集进程；已运行进程不会读取后续修改。其他参数仍以 SH 中设置为准。

例如要确保本次仅在前 100 道不同题内采集，先在 SH 中确认 TARGET_COUNT<=100，再运行；沿用已有 PROFILE 可复用该范围内已完成的轨迹：

```bash
export SA_MAX_QUESTIONS='100'
bash scripts/data/sh/37_collect_browsecomp_plus_official_read.sh
```

启动日志应出现 `[collect questions] available=830 selected=100 max_questions=100 target=100`（available 以实际题集为准）。如果 selected 仍是 830、max_questions 为 0，说明上限没有传入实际进程；若完全没有该日志，应核对代码版本和启动入口。查看 collection.json 的 max_questions、selected_question_count 和 question_selection 可确认该版本实际配置。

`MAX_QUESTIONS` 控制可参与采集的问题范围，`TARGET_COUNT` 控制累计可复用完整轨迹目标。两者适用于 34–38、41 六种模式，不能互相替代。题集若有 830 道不同题，以下设置仅从按题集原顺序去重后的前 200 题采集，累计目标为 100 条：

```bash
export SA_MAX_QUESTIONS='200'
export SA_TARGET_COUNT='100'
```

如果希望这 200 题都完成，将 TARGET_COUNT 也设为 200；若保留 MAX_QUESTIONS=0，则允许使用全部题目，也可以显式设为 830（实际题集有 830 题时）。上限大于可用题数时使用全部可用题；TARGET_COUNT 超过选定题数会在创建教师客户端前报错。选题不随机抽样，不按模型表现补充范围外题目。

例如所选 200 题中有 10 题失败，程序不会转而采集第 201–210 题以凑够目标。候选耗尽但目标未达到时，保存现有轨迹和失败记录并报告 target not reached。QUESTION_RETRIES 允许范围内同题多次尝试，因此 API 请求数、整题尝试次数可能超过 MAX_QUESTIONS；该参数限制的是不同问题数。

progress.json 和 summary.json 的 unique_questions_this_run 是本次实际调度的不同题数；终端 questions_this_run 与它一致。finished/failed、attempts_this_run 和 requests 可因重试或多轮工具交互超过该值。数据库可保留当前范围外的历史问题，但它们不参与本次调度、目标完成计数或 judgment_counts；再次扩大范围时可恢复使用。

范围写入 collection.json.question_selection（含策略、上限及题目哈希列表），启动日志打印 available/selected/max_questions/target；jobs 与 summary.json 同时记录 available_questions、selected_question_count 和 max_questions。同一 PROFILE 支持扩大、缩小范围及切换到全部题目，范围变化写入 identity_history，已有结果和尝试历史按规范化问题哈希保留。旧库未记录范围也可直接切换到子集。题集/语料哈希、模式、system、教师协议或检索来源发生不兼容变化时仍须新 PROFILE。

例如，保持原 PROFILE，把 MAX_QUESTIONS 从 100 调成 150：前 150 题中已正确或完整未校验的轨迹直接复用，只调度尚未完成的题；失败和已判错题仍按 RETRY_FAILED 控制重试。若从全部题目缩到前 150 题，范围外轨迹保留但不计入当前 TARGET_COUNT。summary.json.completed 与启动日志 reusable 是当前范围的可复用数；summary.json.completed_total 与日志 reusable_total 是全库可复用数。trajectories.jsonl 和 failures.jsonl 仍导出全库当前结果，包含范围外历史记录；后续 judge 也会评判全库导出的完整轨迹。保留历史意味着全库导出行数可以超过当前 MAX_QUESTIONS。

### 3.1 official / official-read 的调用错误恢复

仅 36/37 的 TEACHER_PROTOCOL=text 支持历史内格式修正；native 必须 MAX_RECOVERABLE_TOOL_ERRORS=0。两条路径均支持每轮多个工具调用。text 先解析并检查整个批次，再执行工具；合法多调用不产生错误反馈。

| 参数 | 含义 |
|---|---|
| MAX_RECOVERABLE_TOOL_ERRORS | 每次整题尝试内最多追加的反馈数；0 关闭，5 表示第六次格式错误失败 |
| MAX_CONSECUTIVE_TOOL_ERRORS | 连续反馈上限；成功执行一批工具后清零 |
| QUESTION_RETRIES | 单题失败后额外从头运行次数，只在 RETRY_FAILED=true 时生效 |
| ATTEMPTS | 同一个 HTTP 请求的传输尝试次数，与上述两个恢复层次独立 |

可反馈的错误包括 assistant 自写结果、混合调用协议、无效 JSON/标签、未知工具、参数错误。整批在执行前被拒绝后，追加真实的环境错误反馈，请模型重新提交合法调用；原始响应和历史不改写。新反馈 version=3；旧 version=1/2 只用于重验历史，旧 official_requires_one_call 不再由新采集产生。

运行异常、输出截断、预算耗尽、最终答案格式或证据缺失仍直接失败。修正输出消耗轮次和生成预算，被拒绝且未执行的批次不消耗工具额度。含反馈的轨迹可以经 39 判分；40 默认 RECOVERY_POLICY=exclude 仍以 recovered_tool_errors_excluded_from_training 过滤；设 mask 可保留并屏蔽非法轮损失，按错误次数抽样，详见 [26 质量筛选](26_trajectory_quality.md)。完整批次校验和参数口径见 [24](24_browsecomp_tool_calls.md)。

### 3.2 在旧 official-read 数据上启用或关闭恢复

当前提示词支持多调用，与旧单调用提示词身份不同。新采集使用新 PROFILE，不修改旧库中的 system。36/37 默认 PROFILE=flash_native_tools_v3；text 模式可自定义例如 flash_text_tools_v5。

同一新 PROFILE 内，可将 MAX_RECOVERABLE_TOOL_ERRORS 从 0 改为正数启用恢复，或改回 0 关闭；保持 system、题集、语料、检索器和教师协议不变。RETRY_FAILED=true 时可从头重采失败题；如果累计目标已达到，不会只因启用恢复而重采旧完成题。

旧成功轨迹与旧判分保留，校验器按归档版本核对原始前缀和结果。旧失败记录不会补造结果或从中间继续生成；新尝试单独归档、判分和准备训练数据。prepared 文件与已训练模型不会被原地修改。

### 3.3 全部模式选择 BM25 或 Qwen3-Embedding-8B

34 original、35 original-read、36 official、37 official-read、38 openseeker、41 qwen-native 共用检索加载和校验代码。检索器控制文档排序，不改变工具协议、提示词、错误恢复策略或最终回答格式；模型仍只访问固定本地语料，不进行互联网搜索。39 裁判和 40 训练准备不执行检索，不需要新增这些参数。

**BM25：** 保持各采集 SH 的 `SA_RETRIEVER='bm25'`，两个向量路径留空。完整官方语料使用预建 Lucene BM25；按 31 完成对应数据版本的文档库和索引准备。已有 BM25 PROFILE 可直接续收，旧归档未保存顶层 retriever 时会从 index 元数据推断，均缺失时按旧默认 BM25 处理。

**向量检索：** 先按 [35 索引准备](35_browsecomp_plus_dense.md#2-准备向量索引) 使用 33 准备本地模型及向量，记录实际输出路径。在选定的采集 SH 内修改，例如 37：

```bash
# 这是新采集版本；保留原 BM25 PROFILE 和数据。
export SA_PROFILE='flash_s42_qwen3_embedding'
export SA_RETRIEVER='qwen3-embedding-8b'
export SA_VECTOR_INDEX_DIR='/实际路径/官方向量快照或转换索引目录'
export SA_EMBEDDING_MODEL_PATH='/实际路径/qwen3-embedding-8b/模型commit目录'
export SA_EMBEDDING_DEVICE='cuda:0'
export SA_VERIFY_INDEX='true'
```

路径须替换为实际目录，相对路径以项目根目录解析。随后在 Linux 运行 `bash scripts/data/sh/37_collect_browsecomp_plus_official_read.sh`；其他模式编辑并运行各自 SH。采集参数使用 `SA_RETRIEVER` 等顶层名称，评测参数使用 `SA_GENERATION__RETRIEVER` 等嵌套名称，不能互换。仅设置环境变量而不修改 SH 中对应 export，会被 SH 内填写的值覆盖。

官方向量直读需要完整官方语料、原始 parquet 和 33 下载的四个向量分片及 download_manifest.json；转换/自编码索引需要对应文档库、manifest.json、vectors.npy 和 docids.json。程序核对文档 ID、维度、语料摘要、模型快照与查询编码配置；缺少向量路径、非法检索器或不匹配的资产会在教师生成前报错。official 两模式还要求完整官方语料；切换检索器后 TOPK 仍固定 5、SNIPPET_TOKENS 仍固定 512，get_document 仍返回全文。片段 tokenizer 继续使用本地 Qwen3-0.6B，与 embedding 模型分开配置。

每次采集进程共享一个检索器和一份查询编码模型，各题保持独立工具状态。WORKERS 并行远端生成，共享检索通过锁串行执行，不会按题加载 8B 模型；FAISS 索引位于 CPU 内存。显存不足可把 EMBEDDING_DEVICE 改为 cpu，但需要容纳模型权重的系统内存且查询更慢。41 在向量检索时仍使用 Lucene 高亮，需要 Java 和高亮资源；其他模式不因选择向量检索而新增浏览器高亮要求。具体安装和设备排错集中在 [35 检索手册](35_browsecomp_plus_dense.md)。

全部模式的 collection.json、identity_history.json 和 jobs/*/job.json 保存五项检索配置；index 保存实际检索来源，包括向量清单及绑定的模型身份。每条轨迹的 collection_revision 关联生成时的配置。续收拒绝 BM25/向量切换，以及 BM25 ranking 或 vector_index 来源元数据变化，即使目录路径未变；报错要求恢复原配置或使用新 PROFILE。设备或哈希校验开关改变会记录配置历史，实际来源保持一致时允许续收。检索器不变的旧完整轨迹和判分继续复用。

### 3.4 教师 system 边界指引、API 前缀和训练导出

本节适用于 TEACHER_PROTOCOL=text；native 归档见 [23](23_official_teacher.md)。36/37 把固定 v5 边界规则追加到教师 API 专用 system，允许连续多个独立调用，要求收到所有结果后继续，并禁止伪造观测、混合协议和不合法参数。34/35/38/41 不追加这些文本边界。

```text
api_messages: 教师 system（基础 system + 固定边界规则）→ user 问题 → 原始输出与真实结果
messages:     基础 system → user 问题 → 同一交互的学生文本
```

每题只合成一次固定 system；后续历史仅追加，不重排、摘要或清理旧内容。训练消息从初始化就与 API 历史分开，不把派生文本回传教师。反馈索引以 messages 为准，API 只接收 role/content。

| 字段 | 当前含义 |
|---|---|
| collection.json.system | 训练与评测使用的基础 system，当前 official 任务 v2 |
| collection.json.tool_boundary_rules | v5 边界的正文、版本及哈希 |
| tool_boundary_rules_version | 新记录 v5；旧 v1–v4 按原文验证，不能冒充新提示词 |
| api_messages / api_responses | 教师实际交互事实，不因学生导出而更改 |
| messages | 保留同轮的全部调用及逐条结果；工具正文不作为回答监督 |

旧规则的不可变文字集中在 official_legacy.py，仅用于兼容校验。版本切换会改变前缀和采集身份，需新 PROFILE；相同版本仍具备前缀缓存条件，实际命中率以服务端 usage 为准。

## 4. 去重、恢复与并行

采集目录为 `artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/<模式>/<PROFILE>/`。SQLite 是任务状态的唯一来源；默认按累计失败次数调度，历史记账、自动备份迁移与 87 预览见 [25](25_collection_scheduling.md)。原题按去首尾/重复空白、忽略大小写后的 SHA256 去重。已正确题不再提交，完整但未校验的题先复用，明确判错的题可按 RETRY_FAILED 重采。同一采集目录按题只导出最新轨迹；历史尝试保存在数据库的 question_attempts 表，不覆盖判分目录中的原记录。不同模式、不同 PROFILE 仍具有独立任务集，可在同题上做对照。

重复运行同一 SH 即续收。将 `TARGET_COUNT` 从 100 改为 200，只会补齐到累计 200；调小不会删除既有轨迹。源码、API 历史格式、教师模型、采样、预算、tokenizer 路径等变化不再阻断续收：终端列出变化字段，完整旧/新配置保存在 identity_history.json，新增轨迹携带 collection_revision，任务清单也记录本次 revision。检索身份不变时，旧状态库自动迁移，无需删除 state.sqlite、修改 identity 或换 PROFILE；旧轨迹按原样保留。

仍检查来源、模式、有效 system 文本、检索器及其索引来源，以及 benchmark 清单中的 questions_sha256/corpus_sha256。更换这些身份字段须建立新 PROFILE，避免将不同协议、题集或检索条件混在一起。需要严格控制教师模型、采样和预算的对照实验，也建议分别使用 PROFILE；允许续收不表示历史样本均由最新配置生成。

每次启动会读取当前采集目录下的 judgments/*/manifest.json 及 scored.jsonl，将有效的本地判定同步到状态库。新判分文件会校验 scored_sha256，旧版未记录该字段的文件仍可使用；只有 verified.jsonl 时检查其已有指纹。判分按原题、参考答案、消息轨迹和生成答案共同匹配，不能把旧尝试的判定应用到同题的新轨迹。未知判定不覆盖已有结论；同一条轨迹已有有效正确判定时保持正确，不因另一次负面判定而重新采集。检验任务中已有的有效 A/B 可用于续收，即使该次任务因其他题未知而 complete=false；训练准备仍要求完整检验成功。

例如已有 5 条完整轨迹，尚未校验时继续目标 100，只需再收集 95 条。如果其中 1 条后来被明确判错，则其余 4 条继续复用；RETRY_FAILED=true 时该错题可重采，成功后作为未校验轨迹等待重新检验。TARGET_COUNT 仍不代表最终有 100 条判定正确的数据。

同一版本只允许一个调度进程，内部按 WORKERS 并行。调度进程对 `collection.lock` 持有操作系统排他锁，另一个进程无法获得锁时停止。锁文件保留在目录中，正常退出、强杀或机器重启都会释放锁，无需手工删锁；不要删除或替换锁文件，否则可能破坏互斥。重新打开数据库时，遗留 running 任务转为 interrupted，再次提交。更新到此锁机制前，应先停止仍在运行的旧版采集进程。

每题完成后立即提交数据库，随后以追加模式将完整轨迹写入 `trajectories.jsonl`，执行 flush、fsync 并关闭文件；失败尝试同样立即追加至 `failures.jsonl`。主调度线程串行写入，不会因 WORKERS 并发导致行交错。中断前已保存的轨迹保留，正在处理且尚未提交的题可重新采集。重启同一 SH、保持相同模式和 PROFILE 即可续收，完整未校验及已正确题会跳过。不要删除 state.sqlite，它是恢复状态的依据。

启动及退出时仍从数据库原子重建 JSONL 快照，按题保留最新结果并恢复题序；采集过程中追加行按完成顺序排列，重试同题可能暂时出现多条尝试。启动重建会修复中断写入留下的不完整末行，也会补回数据库已提交但尚未追加至 JSONL 的记录，无需重新调用教师。失败题在快照中保留最后一次的部分消息、原始响应及失败类型。目标未达到时任务以失败状态退出，便于调度发现；已完成记录可继续复用。HTTP 超时重试无法保证服务端只生成一次；中断发生在服务端完成而本地提交之前时，该题可能需要重新请求。

需要在同一次运行内自动重试失败题时，可设置 `RETRY_FAILED=true`、`QUESTION_RETRIES=2`：首次失败后最多再完整 rollout 两次，成功即停止，每次都重新从该题初始提示词执行。默认 CANDIDATE_ORDER=failure-count，失败计数提交后按新次数重新入队，相同次数先处理已有候选；original 才始终把本轮失败重试放到队尾。单 worker、所有题起始失败次数相同时，按 A→B→C→A→B→C 轮转，直到重试额度耗尽。并发按完成事件重新入队，不抢占在途任务；无其他候选时可直接重试。每次尝试分别受 MAX_TURNS、MAX_TOTAL_TOKENS、TOOL_COUNT 等预算约束，历史结果保存在 question_attempts；整题重试会增加 API 费用。达到全局 TARGET_COUNT 后也会停止，不保证每个失败题都用满重试额度。

QUESTION_RETRIES 是本次启动的额外尝试上限，重新运行脚本会重新计算该上限；数据库 attempts 仍累计全部历史次数。它与 ATTEMPTS 不同：ATTEMPTS 只重试同一次 HTTP 请求的网络、限流或指定服务端故障，不重启整条轨迹。本地裁判判错的题在下一次采集启动同步判分后才可重采；完整未校验轨迹不会因为 QUESTION_RETRIES 增大而被重复采集。summary.json 的 attempts_this_run/retries_this_run 记录本次实际整题尝试及额外重试次数；进度中的 finished/failed 也按本次尝试次数累计。

### 4.1 实时进度

采集启动时先显示已有完整轨迹数，此后每隔 `PROGRESS_INTERVAL` 秒及每题写入数据库后输出一行进度。长时间等待模型响应时仍有心跳，不需要等整题完成。主调度线程统一输出，避免多个工作线程相互覆盖日志。

```text
[collect] completed=12/100 (12.0%) reused=10 finished=3 failed=1 in_flight=8 elapsed=60s eta=2640s requests=25 input_tokens=100000 cache_hit=80000 cache_miss=20000 cache_rate=80.0% cache_reported=25/25 output_tokens=12000 active=42:api/t3/10s status=running
```

`completed` 是该版本可复用完整题数，包含 `reused`，排除已判错题；`finished` 与 `failed` 只计本次执行。启动日志和 summary.json.judgments 分别列出已正确、已判错、未校验数量。ETA 依据本次新增成功题的平均速度估算，尚无新增成功题时为 unknown，失败和题目难度变化会影响估算。`active` 最多展示 5 个在途题目的 ID、当前阶段、轮数及阶段等待秒数；全部在途状态见 `progress.json`。`api` 表示正在等待远端响应，`tools` 表示执行本地工具，`queued` 表示已提交工作池。

根目录 `progress.json` 是最近快照，每次采集任务的 `jobs/<run>/progress.json` 和 `console.log` 保存该次进度证据。`summary.json.usage_this_run` 记录本次用量，不把续收前已完成轨迹重复记为本次消耗。再次运行的根目录快照会更新，历史任务目录保留。

### 4.2 输入缓存与用量

41 的缓存复用遵循以下规则：

1. 所有题共享固定 system、工具 schema、顺序和传输名称；问题只放在 user 消息。system 不插入题号、进度、逐轮时间或随机值。PROMPT_DATE 在首次运行后归档，跨日续收不自动改变。
2. 同题历史只追加，完整保留每轮原始 `content`、`reasoning_content`、`tool_calls` 及调用 ID；工具结果按调用顺序追加为 `role=tool`。即使某轮没有工具调用，也保留其 reasoning。原生 tools 模式要求后续请求回传全部 reasoning，见 [官方说明](https://api-docs.deepseek.com/guides/thinking_mode/#tool-calls)。
3. 不将 Qwen 模板生成的文本或规范化后的点号调用发回 API；新工具结果先按共享上下文策略处理再追加，此后不重排、摘要、裁剪或替换旧历史。超出预算记失败，保留部分轨迹。
4. HTTP 传输重试复用完全相同的序列化请求体；整题重试重新从同一初始前缀开始。没有额外付费预热、KV 句柄或虚构的缓存开关。

服务端缓存默认开启，能否命中取决于已持久化的相同前缀；并发首轮请求、缓存尚未写入或过期都会影响效果。稳定前缀为跨题共享 system/tools 及同题多轮历史提供复用条件，不能保证每次命中或固定命中率。依据 [DeepSeek 缓存规则](https://api-docs.deepseek.com/guides/kv_cache/)，以响应 usage 为准，不用本地字符串相同替代真实命中统计。34/35/38 及 36/37 的 text 路径只追加原始历史，但没有原生 tools 时，服务端不会把旧 reasoning 拼入上下文；36/37 默认 native 必须回传历史 reasoning，详见 [23](23_official_teacher.md)。

| 用量字段 | 含义 |
|---|---|
| `requests` | 已收到响应的请求数，含最终格式失败或截断的响应，不含未收到响应的传输重试 |
| `prompt_tokens` / `completion_tokens` | 服务端报告的累计输入/输出 token；prompt_reported_requests 表示输入统计覆盖数 |
| `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` | 返回完整缓存字段时累计的命中/未命中输入 token |
| `cache_reported_requests` | 返回完整缓存统计的响应数 |
| `cache_hit_rate` | 已报告统计中的命中占比；无统计时 null，终端显示 unknown |

用量同时保存在逐题 usage、实时进度和 summary.json.usage_this_run；原始响应在 api_responses。超时请求可能已在服务端产生费用，本地用量不能替代账单。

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
| `ERROR_METRIC` | tool_recovery / incorrect_count / collection_fail_count / failure_count，轨迹内恢复错误或本题此前失败历史 |
| `ERROR_KEEP_RATIOS` | JSON 桶内保留比例，{} 关闭；显式配方未列出的桶保留 0，支持 unknown 与 K+ |
| `ERROR_SAMPLE_SPLITS` / `SAMPLE_SEED` | 默认仅对 train 抽样、种子 42；独立于 SEED 的 split 划分 |
| `RECOVERY_POLICY` | 默认 exclude 排除恢复轨迹；mask 接纳并屏蔽非法 assistant 轮损失 |

参数定义、unknown 证据边界、配额算法及可复制配方集中见 [26 质量筛选与拟合评测](26_trajectory_quality.md)。40 输出 error_buckets.json、逐条 measurements/rejected 和 manifest 配方。39 为旧轨迹补充可验证的整题历史快照；历史缺失不自动当作 0 错误。

旧数据统一将 unknown 历史计数按 0 兼容时，使用 89 生成新副本；输入 prepared 可直接运行 88，输入检验结果则更新 40 的 INPUTS，输入采集目录则在输出快照执行 39 → 40。原始数据、数据库及真实错误次数保留，见 [26 旧轨迹兼容](26_trajectory_quality.md#221-89将旧-unknown-历史计数显式按-0-兼容)。

## 6. 训练与独立评测隔离

新数据的来源身份固定为 `browsecomp-plus-deepseek-trajectories`，不同于上游 `browsecomp-sft`、research 和 openseeker。prepared 位于 `artifacts/datasets/browsecomp-plus-deepseek-trajectories/prepared/<PROFILE>/`；Plain/Beacon 的训练产物仍分别位于 `artifacts/experiments/<method>/browsecomp-plus-deepseek-trajectories/<run>/`，每次训练有独立配置、清单、数据指纹和检查点。不同方法可以读取同一个只读 prepared 版本，不能共享可写实验目录。

采集题来自测试集。使用这些题训练后，同题不能继续作为独立泛化评测。BrowseComp/BrowseComp-Plus 支持 `OVERLAP=filter` 排除实际训练重合题、`off` 保留全部题、`train` 只评测训练原题以检查拟合；有训练实验时三种模式均归档 overlap.json，核对实际 train 指纹，评分另存训练/非训练分组。filter/train 筛选后没有题会明确报错。完整选题、结果口径及固定同题对照见 [26](26_trajectory_quality.md#5-评测-overlap-与结果范围)。验证/轨迹测试划分仅衡量该采集来源的保留示范表现，报告时应注明来源。

浏览器 qwen-native 模式使用 Plain/Beacon 的 **46**；official 两模式使用 48，original 两模式使用 49；official/original 的 `ALLOW_VISIT` 必须与训练模式一致，程序会检查。openseeker 使用对应训练提示词路径。跨协议对照须标明差异；各模式分别准备及训练，40 拒绝混合模式输入。

36/37 新原生采集使用新 PROFILE，39 的 COLLECTION_DIR 和 40 的 INPUTS/PROFILE 须指向实际 official 数据；不要沿用默认浏览器目录。

## 7. 核心产物与检查

| 相对采集目录 | 内容 |
|---|---|
| `collection.json` / `identity_history.json` | 当前采集身份及所有配置 revision；旧记录可追溯，不因代码变化丢失 |
| `state.sqlite` | 按题去重、当前结果、question_attempts 历史尝试、collection_outcomes 失败记账及汇总视图；旧库自动迁移并先备份 |
| `state.sqlite.before-failure-history-v1.bak` | 首次升级失败记账前的 SQLite 一致性备份，不覆盖已有同名备份 |
| `trajectories.jsonl` / `failures.jsonl` | 按题序导出的完整轨迹及最近失败记录 |
| `summary.json` / `progress.json` | 累计完成数量、实时在途状态、ETA、本次输入/输出和缓存用量 |
| `jobs/<run>/` | 每次采集的脚本、日志、状态、progress.json，以及启动时的 queue_summary.json / candidates.jsonl / questions.jsonl |
| `reports/queue_<run>/` | 87 候选预览与迁移报告；参数与输出字段见 [25](25_collection_scheduling.md#5-87-离线预览与迁移工具) |
| `judgments/<run>/` | 独立校准、判定记录、正确轨迹、文件指纹与汇总 |

浏览器 collection.json 保存 baseline 基础 system、prompt_date、browser_tools、context_policy、检索配置和高亮资源指纹；teacher.tools 为实际 API schema（下划线名称），teacher.tool_choice 为 auto。api_history_version 为 `deepseek-browser-tools-v3-original-messages`；训练协议为 `qwen-native-browser-v1`。逐题 tool_call_counts、retrieval_trace、retrieved_docids、visited_docids 用于核对调用次数与证据读取；api_messages/api_responses 保留原始传输，messages 为 Qwen 结构化历史。

CPU 回归检查：

```bash
python -m pytest -q tests/test_collection_scheduling.py tests/test_collection_question_limit.py tests/test_official_native_teacher.py tests/test_official_boundaries.py tests/test_collection_retrieval.py tests/test_tool_call_recovery.py tests/test_qwen_native_data.py tests/test_browser_collection.py tests/test_trajectory_collection.py tests/test_experiment_contracts.py \
  tests/test_shell_config.py tests/test_browsecomp_official_task.py tests/test_original_sft_inference.py \
  tests/test_baseline_protocols.py tests/test_render_dataset_html.py
```

这些检查模拟 HTTP 和本地工具，不产生 API 费用。真实 API、Lucene/Java、tokenizer、vLLM 和多 GPU 吞吐需要在已配置 Linux 环境中用小规模目标数验证，然后扩大 TARGET_COUNT。

`tests/test_tool_call_recovery.py` 专门覆盖错误反馈后修正、0 值旧行为、累计与连续上限、成功调用后清零、预算终止、伪造反馈拒绝、旧数据库续收，以及实际 OfficialLocalTools 执行、模拟裁判和训练过滤的完整链路。可单独运行 `python -m pytest -q tests/test_tool_call_recovery.py tests/test_trajectory_collection.py`。使用项目支持的 Python 版本（本次 Windows 本地验证使用 3.12）；系统默认旧 Python 可能无法解析项目现有语法。

`tests/test_qwen_native_data.py` 包含官方 tokenizer 的离线集成检查：设置 `QWEN_NATIVE_TEST_TOKENIZER=/实际/baseline/tokenizer目录` 后运行，验证逐轮 token 前缀、调用参数回放及工具区域；只需 tokenizer、chat template、Transformers 和 Jinja2，不加载权重。未提供本地 tokenizer 时，仅跳过这项集成检查，其余契约测试仍运行。旧 44 训练数据评测使用 search/visit，不能用于新浏览器协议，应使用 46。

## 8. HTML 轨迹报告

按错误桶查看数据、准备阶段保留量和模型准确率，使用新增 `scripts/tools/sh/88_trajectory_bucket_report.sh`；JSON/CSV 参数及分母口径见 [26 错误桶统计](26_trajectory_quality.md#4-88-错误桶统计)。本节 80 保留用于逐条阅读轨迹。

统一使用 `scripts/tools/sh/80_dataset_report.sh`，支持已有 OpenSeeker/Research/SFT prepared 数据，也支持本流程的采集、检验和训练准备产物。仅加载 JSONL 与元数据，不加载模型、tokenizer，不调用 API，不重新判分。

例如查看 DS 采集轨迹，先在该 SH 中修改：

```bash
export SA_DATASET_DIR='artifacts/datasets/browsecomp-plus-deepseek-trajectories/collections/qwen-native/flash_browser_tools'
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

“错误类型（多选）”支持最终答案错误、解析/输出格式错误、工具调用/参数错误、工具执行错误、预算/恢复次数耗尽、生成不完整/响应异常、API/网络错误、采集失败、判分失败/未知。默认匹配任一所选类型，也可切换为同时包含所选类型；不勾选时不限制错误类型，并与关键词、观测和正确性筛选取交集。每项数量以本次导出为分母，同条轨迹可有多个标签。列表显示错误标签，详情的“错误记录”显示错误码、来源和已知的消息位置。

分类依据已有 `error`/`error_type`、`tool_call_error`、工具错误汇总及答案判定；工具执行错误目前仅识别实际 tool/API tool 消息中原生浏览器发出的 `Error executing browser.*:`、`Error rendering browser.*:` 前缀，不搜索普通正文中的 error 字样。未进行判分的记录不自动算判分失败，历史 `error_history` 不计入当前轨迹错误；没有标签不代表中间推理正确。查看最终答错请选择具体检验目录的 scored，查看采集失败请选择采集目录的 failures 或 all；verified 不含最终答错记录。页面筛选发生在 OFFSET/LIMIT 截取之后，完整排查应使用 LIMIT=0 或 -1。已有 HTML 需重新运行 80 才包含新筛选。

`Correct` 只表示最终答案通过本地语义裁判，不表示推理过程和证据引用均已验证。采集阶段未校验的记录及校验失败的未知结果会显示为“未校验 / 判定未知”，不推断其正确性。可以查看校验未完整成功时已有的 scored.jsonl 排查问题，但训练准备仍要求检验 complete=true 且 verified.jsonl 指纹匹配。筛选和统计只针对当前导出的记录，不能当成完整数据集成绩。

报告回归检查：`python -m pytest -q tests/test_render_dataset_html.py`。其中 Node.js 可用时会验证离线页面的筛选、导航、折叠和安全文本展示；无 Node 时仅跳过该项交互检查。


未训练 baseline 的对照入口为 48 official、49 original、50 official-read、51 original-read，见 [32](32_browsecomp_plus_vllm.md#6-baseline-独立协议测试)。它不读取训练权重，也不自动继承训练题重合过滤；对照前必须核对实际题目 ID。
