# 60 脚本参数与修改手册

按数据集新增的 00_assets、01_questions、02_collect、03_judge、04_prepare_sft、混合以及 01_evaluate 参数集中在 [多数据集参数表](datasets/parameters.md)。训练 TRAINING/BEACON/DISTRIBUTED 参数仍沿用本页。

MuSiQue 的 data/46–50 参数按资源、训练题选择、教师采集、判分、SFT 五类集中维护在 [28 参数手册](28_musique_deepseek.md#3-46-资源参数)。48 固定 native/official-read、SQLite BM25、top-5/512、完整段落读取；Plain/Beacon 支持 DATASET_NAME=`musique-deepseek-trajectories`。

HotpotQA DeepSeek 的 42–45 参数按题目准备、教师采集、判分和 SFT 四类集中维护在 [27 参数表](27_hotpotqa_deepseek.md#3-42-题目准备参数)。43 固定 native/official-read、BM25、top-5/512 和全文读取；Plain/Beacon 新增 DATASET_NAME=`hotpotqa-deepseek-trajectories`。

BrowseComp-Plus 同轮多调用的协议、计数、停止条件和兼容策略统一见 [24 工具调用](24_browsecomp_tool_calls.md)。所有方法默认支持，无需单独开关。

六种采集入口的 `SA_MAX_QUESTIONS`（默认 0=全部）支持终端预先 export，SH 未设置环境值时使用默认 0；更新旧脚本并重启后生效。该参数控制本次可参与采集的不同问题范围；正数取按题集顺序去重后的前 N 题。它与当前范围内累计完整目标 `SA_TARGET_COUNT` 分开，TARGET_COUNT 不得超过所选题数。失败重试不扩展范围，同一 PROFILE 可调整范围并复用已有轨迹，范围外历史保留且不计入本次目标；例子与归档说明见 [22 限定问题数](22_trajectory_collection.md#限定参与采集的问题数)。

36/37 默认采用原生教师 → 当前文本协议学生：TEACHER_PROTOCOL=native，将 schema 放入 API tools，保存原始调用与本地执行记录，再统一转换为原有 official 学生文本。使用新 PROFILE=flash_native_tools_v3，MAX_RECOVERABLE_TOOL_ERRORS 必须为 0；旧文本采集需显式设 text 并恢复旧 PROFILE。完整参数、提示词、转换、归档和兼容操作集中见 [23 official 教师](23_official_teacher.md)。

`scripts/data/sh/34`–`38`、`41` 的完整采集参数表统一维护在 [22 轨迹采集与本地校验](22_trajectory_collection.md#3-采集参数)。六种模式均支持顶层 `SA_RETRIEVER=bm25|qwen3-embedding-8b`，以及 `SA_VECTOR_INDEX_DIR`、`SA_EMBEDDING_MODEL_PATH`、`SA_EMBEDDING_DEVICE`、`SA_VERIFY_INDEX`；向量模式两个路径必填。采集与评测参数前缀不同，配置示例和续收边界见 [22 全模式检索配置](22_trajectory_collection.md#33-全部模式选择-bm25-或-qwen3-embedding-8b)，索引准备见 [35 检索手册](35_browsecomp_plus_dense.md)。39 检验、40 训练准备不加载检索器。41 另提供日期参数，使用固定 baseline 浏览器提示词和原生调用，不提供旧工具的 tokenizer/片段裁剪参数。Plain/Beacon 的 `DATASET_NAME` 支持 `browsecomp-plus-deepseek-trajectories`，须配套该来源 prepared 目录。

新 qwen-native prepared 使用 `qwen-native-browser-v1`，训练与 46 共用原生模板；40 的 MAX_LENGTH 与 TRAINING__MAX_LENGTH 均按此模板重新计长。新协议训练后的 46 要求 OBSERVATION_WINDOW=0，PROMPT_DATE 留空继承数据日期；显式日期、题集路径、检索器、TOPK、向量路径、MAX_TURNS、TOOL_COUNT 必须与实际采集 revision 一致。Baseline 对照手工采用相同参数。模板、工具或上下文版本变化须重新准备数据。

教师采集的候选与重试参数：`SA_CANDIDATE_ORDER=failure-count`（默认）按累计采集失败+判错次数升序，`original` 恢复原顺序；`SA_RETRY_FAILED` 控制历史失败题资格，`SA_QUESTION_RETRIES` 控制本次每题额外 rollout，`SA_ATTEMPTS` 控制一次 HTTP 请求传输重试。计数跨启动保存，重复判分不重复计数。87 号入口通过 `SA_COLLECTION_DIR` 指定旧库，`SA_APPLY_MIGRATION=false` 默认仅内存预览，true 落库迁移；其 `SA_TARGET_COUNT=0` 表示读取历史目标，而采集入口仍要求正整数。完整参数按用途归类在 [25 调度与迁移](25_collection_scheduling.md#3-参数职责)，预览工具参数见 [25 第 5 节](25_collection_scheduling.md#5-87-离线预览与迁移工具)。

## 1. 参数来源与优先级

公共入口是独立 SH 文件。方法名和 benchmark 固定；所有可调参数和环境变量在 SH 顶部修改，PY 仅定义类型和执行逻辑。每次实验保存 SH、PY 副本与最终设置。

- `ENVIRONMENT` 先应用到进程环境，再导入 tokenizer/模型/Hub 客户端。
- `TRAINING`、`BEACON`、`DISTRIBUTED` 为当前文件的完整训练配置，由对应 SA_* 环境变量还原，不继承另一方法配置。
- Plain 和 Beacon 从 `TRAINING_RUN` 读取模型来源，可用 `CHECKPOINT` 选择训练步数。Baseline 使用本地 `MODEL_PATH`。Baseline/Plain 的 vLLM 参数分别见 [32 BrowseComp-Plus](32_browsecomp_plus_vllm.md) 和 [37 HotpotQA](37_hotpotqa_vllm.md)。
- 评分的 benchmark 版本和 `limit` 来自 `EVALUATION_DIR`，避免评分与生成范围不一致。
- 相对路径均以项目根目录解析；模型 tokenizer 身份必须使用预处理时相同的字符串。不要使用 Windows 盘符路径。

本手册保留 TRAINING.max_length 等逻辑字段便于对照算法；实际 SH 名称统一为 SA_TRAINING__MAX_LENGTH。普通顶层字段加 SA_，ENVIRONMENT 下的真实环境变量不加前缀。每份 SH 列出了实际变量与默认值。布尔值在 SH 中写 true/false，None 在 SH 中用空字符串表示。

benchmark 评分后的 Excel 导出使用 `scripts/tools/sh/82_benchmark_excel.sh`。其参数 INPUTS、OUTPUT_DIR、RUN_NAME、INCLUDE_DETAILS、INCLUDE_INCOMPLETE 的完整作用、示例、输出口径和修改提示集中在 [82 Excel 导出](82_benchmark_excel.md)，不复用其他工具的同名参数默认值。

## 2. 环境与公共路径

| 变量 | 作用与修改提示 |
|---|---|
| ENVIRONMENT.HF_ENDPOINT | Hub 来源；官方 https://huggingface.co 或镜像 https://hf-mirror.com。 |
| ENVIRONMENT.HF_HUB_OFFLINE | 下载用 0。本地训练、测试与评分用 1。Baseline/Plain 生成只连接本机 vLLM，远程裁判另行配置。 |
| ENVIRONMENT.CUDA_VISIBLE_DEVICES | 可见 GPU 编号列表；离线多副本与训练多进程应有足够的不同卡。 |
| ENVIRONMENT.NPROC_PER_NODE | 训练进程数，默认 1；多卡与可见卡数同步。 |
| ENVIRONMENT.DISTRIBUTED_BACKEND | ddp/zero2；Plain 可选 zero3；单卡不使用 ZeRO。 |
| HF_HOME / TORCH_HOME / XDG_CACHE_HOME | 共享层默认缓存到 artifacts/cache；服务器已设置时保留。 |
| RUN_NAME | 一次实验/测试/评分的语义标签；1–96 字符，仅英文字母、数字、下划线、连字符。 |
| DATASET_DIR | 训练使用的 prepared 数据版本。 |
| DATASET_NAME | Plain/Beacon 的 Research 训练入口可选 research、browsecomp-sft、browsecomp-plus-deepseek-trajectories 或 mixed，须与 DATASET_DIR 的清单来源一致。 |
| MODEL_PATH | 训练基座或 baseline 本地权重；与 tokenizer 计长身份一致。 |
| MODEL_FAMILY | 训练适配族 qwen3/qwen35；baseline 固定原始 Qwen3.5。 |
| PLAN_ONLY | True 只校验/归档，不加载模型；False 正式训练且创建新记录。 |
| TRAINING_RUN | Plain/Beacon 同方法的训练实验根目录。使用最终模型时该实验须成功完成。Baseline 留空。 |
| CHECKPOINT | Plain/Beacon 测试专用，实际变量为 `SA_CHECKPOINT`。默认留空使用最终模型，也可填 `checkpoint-200` 或同实验中该目录完整路径。详见 [33 检查点测试](33_checkpoint_evaluation.md)。 |
| BENCHMARK_DIR | 准备好的共享 benchmark 版本目录。 |
| PROMPT_DATA | Beacon 旧 training/legacy 协议下用于指定训练提示词。推荐 46 的 qwen-native 与 47 的 benchmark 均留空。 |
| EVALUATION_DIR | 成功测试根目录，含 job.json、evaluation.json、results/；填写后只评分，题集与 limit 沿用原记录。 |
| RESUME_FROM | 已成功完成的同方法评测目录。LIMIT 为累计目标题数；新任务复用原预测并写入新目录。 |
| SCORE_AFTER_GENERATION | 46/47 默认 false，仅生成；true 在生成完成后评分。EVALUATION_DIR 非空时总是只评分。 |
| OVERLAP / OVERLAP_THRESHOLD | BrowseComp/BrowseComp-Plus 的 off/filter/train：全部题、排除重合题、训练原题拟合；train 需 TRAINING_RUN。阈值默认 0.30，仅影响模糊匹配。详见 [26](26_trajectory_quality.md#5-评测-overlap-与结果范围)。HotpotQA 47 不使用。 |

混合数据脚本 `24_mix_datasets.sh` 的父目录、比例、seed 和长度参数见 [混合数据](20_data.md#5-可选混合-openseeker-与-research)。训练比例允许 0，但不能全部为 0；零比例来源仍保留验证/测试隔离。

BrowseComp-Plus SFT 的下载、预处理变量及测试前的 `SA_OVERLAP`、`SA_OVERLAP_THRESHOLD` 见 [BrowseComp-Plus SFT 数据接入](21_browsecomp_sft.md)。

BrowseComp-Plus SFT 默认 `SA_SYSTEM_PROMPT_MODE=by-shard`，`SA_MAIN_PROMPT_MODE=official`、`SA_PLANNER_PROMPT_MODE=normalized` 分别处理主/辅助分片。normalized/original 继续保留；主分片还可选 official-read。Plain/Beacon 的 46/48/49 分别固定为浏览器/官方任务/原始协议，不能在入口间切换 profile。48 要求 TOPK=5、SNIPPET_TOKENS=512、OBSERVATION_WINDOW=0，并填写本地 Qwen3-0.6B 的 `SA_GENERATION__SNIPPET_TOKENIZER_PATH`；其 ALLOW_VISIT 控制是否开放 get_document。49 的 PROMPT_DATA 可指定单一原始 system。切换预处理模式须新建数据版本并重新计长，完整说明见 [21](21_browsecomp_sft.md#主分片的官方任务对齐)。

在线页面读取与总结的 ENVIRONMENT 字段：`SUMMARY_ATTEMPTS` 为有限重试次数（1–10，默认 3）；`SUMMARY_MAX_INPUT_CHARS` 为总结输入字符上限（40000）；`SUMMARY_MAX_TOKENS` 为总结输出 token 上限（2048）；`SUMMARY_TIMEOUT` 为总结超时秒数（120）；`JINA_TIMEOUT` 为页面读取超时秒数（50）。`SUMMARY_API_URL` 和 `SCORER_URLS` 填基础地址如 `http://host:8000/v1`，客户端追加 `/chat/completions`。

## 3. 数据准备与筛选

| 变量 | 作用与修改提示 |
|---|---|
| REPO_ID / MODEL_NAME | 模型下载仓库与本地归档名；改变仓库同步修改归档名。 |
| REVISION | Hub tag/branch/commit；下载时解析并记录不可变 commit。 |
| SOURCE | OpenSeeker: polar/zephyr，联合本地预处理可 combined；Research: research。 |
| SNAPSHOT_DIR | 原始下载 commit 目录，读取下载清单的完整 jsonl_inputs。 |
| INPUTS | 显式本地 JSONL/Parquet 文件列表；与 SNAPSHOT_DIR 互斥。 |
| PROFILE | prepared 数据版本名；改变来源、模型、筛选或划分时新建版本。 |
| MODELS | 预处理 tokenizer 身份列表；所有计量都需满足长度筛选。 |
| OFFLINE | 是否仅使用本地 tokenizer；默认 True，不加载模型权重。 |
| WORKERS | CPU 计长进程数，正整数。 |
| MIN_LENGTH / MAX_LENGTH | 完整轨迹 token 范围，至少 1；不静默截断。 |
| CORRECTNESS | OpenSeeker 与 Research 均支持 Correct/Incorrect/any；前两者精确匹配原始标签，any 包含缺失/未知标签。Research 默认 any；预处理及二次筛选均可修改，变更时使用新 PROFILE。 |
| OBSERVATIONS | any/with/without：工具观测筛选。 |
| SEED | 同题分组哈希划分种子；固定输入与种子便于复现。 |
| VAL_FRACTION / TEST_FRACTION | 非负比例，总和小于 1；公开划分优先，实际比例近似。 |
| PREPARED | 重新筛选的父 prepared 版本，需保留 normalized 与原始输入。 |
| TOKENIZER | 重新筛选时选用的已计量 tokenizer 身份。 |
| EXACT_LENGTH | 可选精确 token 长度，None 关闭；必须位于 MIN/MAX 范围内。 |
| VERSION | benchmark 资产版本名；改变来源、语料或索引参数时新建版本。 |
| PHASE | 离线依次 download/prepare/index，每次编辑后运行；在线 BrowseComp 只需 download。 |
| CSV | BrowseComp 官方加密本地 CSV；None 从官方地址下载。 |
| DATA / CORPUS | 离线官方题目和独立语料路径；None 使用下载阶段的默认资产。 |
| CORPUS_REVISION | BrowseComp-Plus 语料 revision；None 首次解析并写入 assets.json。 |
| DECRYPTED | BrowseComp-Plus 题目是否已解密；HotpotQA 保持 False。 |
| TITLE_WEIGHT | BM25 标题权重，默认 1.0；建索引与测试必须相同。 |

### 3.1 本地采集轨迹的质量配方（40）

以下为顶层 SA_ 参数，仅用于 40。完整定义、示例、历史快照及监督契约集中维护在 [26](26_trajectory_quality.md#2-prepare-参数与默认行为)。

| 参数 | 类型 / 默认 | 作用 |
|---|---|---|
| ERROR_METRIC | str / tool_recovery | 当前轨迹恢复数，或本题此前 incorrect_count / collection_fail_count / failure_count |
| ERROR_KEEP_RATIOS | dict / {} | 各桶内部保留比例 [0,1]；{} 关闭；显式配方未列桶保留 0；支持 K+ 和 unknown |
| ERROR_SAMPLE_SPLITS | list / ["train"] | 应用配额的 split；其他 split 保留所有合格数据 |
| SAMPLE_SEED | int / 42 | 桶内哈希抽样种子；与 SEED 的题目划分分开 |
| RECOVERY_POLICY | str / exclude | exclude 排除恢复轨迹；mask 保留真实上下文并屏蔽非法调用正文/结束标记损失 |

桶内保留数为 floor(合格去重题数×比例)，按 split 分别计算；历史证据不足进入 unknown，不默认记 0。长度与正确性校验先于抽样。

## 4. GENERATION 推理参数

下表以三种方法的推荐 46/47 入口为准。实际变量为 `SA_GENERATION__<大写字段>`。旧 Beacon 40/42/44 的默认值可能不同，以对应 SH 为准。采样 seed 用于可重复设置，不保证 vLLM 与本地 Beacon 产生相同 token 序列。

| 字段 | 类型 / 默认 | 含义与约束 |
|---|---|---|
| prompt_profile | str；BCP=qwen-native，HotpotQA=benchmark | BCP 共享 Qwen 模板及 browser.search/open/find；HotpotQA 共享 search/visit。Baseline/Plain 自动设定；Beacon 可选旧协议复现 |
| prompt_date | optional；空 | 仅原生 BCP，YYYY-MM-DD；空值用运行日，续测沿用原日期。跨方法请显式设相同日期 |
| limit | int；-1 | -1 全量；正数取筛选后题集前 N 题；0 不合法；续测表示累计题数 |
| max_context | int；BCP=131072，HotpotQA=32768 | 每轮输入加输出 token 上限。Beacon 同样按压缩前输入检查，不因压缩扩大题目预算 |
| max_new_tokens | int；8192 | 单轮 assistant 输出 token 上限，还受剩余 max_context 限制 |
| max_turns | int；200 | 每题最多 assistant 生成轮数，包含思考与工具调用轮次；同轮 N 个调用只占 1 轮 |
| tool_count | int；BCP=4096，HotpotQA=200 | 每题累计工具调用对象预算，不是每轮上限；同轮 N 个对象计 N 次，超预算整批拒绝。浏览器将 query 列表拆成多次 search；旧 search 协议的单个数组参数仍属于一次调用 |
| decoding | str；sample | greedy 确定性解码或 sample 采样 |
| beacon_mode | str；immediate | 仅 Beacon：immediate 在生成前压缩；delay 新正文先供一次 assistant completion 使用，再从旧状态提交 Beacon 并重放输出。SH 为 `SA_GENERATION__BEACON_MODE`，CLI 为 `--beacon-mode`。固定延迟一轮，不使用未来 query；需要题内缓存且 `beacon_preserve_native_linear_state=false`。不改变训练配置、ratio 或 observation_window。机制及成本见 [31 §5.2](31_beacon.md#52-beacon-子模式立即压缩与延迟一轮)。 |
| repetition_penalty | float；1.0 | 正有限值，1.0 无额外惩罚；Beacon 对当前可见 token 应用惩罚 |
| temperature | float；1.0 | sample 采样温度，须正且有限；greedy 忽略采样温度 |
| top_p | float；1.0 | sample 的累积概率阈值，范围 (0,1] |
| generation_seed | int；42 | [0, 2147483647]；本地模型按题目文本派生采样种子，vLLM 请求携带固定 seed |
| observation_window | int；0 | 仅 BCP；0 保留全部工具轮次，正整数保留最近 N 个成功工具轮次，旧观测用占位替换；完整轨迹保存 |
| num_workers | int；1 | Beacon 本地 GPU 模型副本数，每卡一份。Baseline/Plain 使用 vLLM，并发参数见下表 |
| retriever | str；bm25 | 仅 BCP，bm25 或 qwen3-embedding-8b；HotpotQA 47 固定 SQLite BM25 |
| vector_index_dir | optional；空 | dense 必填：官方分片快照根目录或转换/自编码索引目录；必须匹配 benchmark 语料 |
| embedding_model_path | optional；空 | dense 必填：索引清单对应的本地 Qwen3-Embedding-8B commit 目录 |
| embedding_device | str；cuda:0 | dense 查询编码设备，编号相对 CUDA_VISIBLE_DEVICES；可设 cpu，注意速度与内存 |
| title_weight | float；1.0 | 仅 SQLite BM25 的标题权重，须与建索引一致。官方 Lucene 和 dense 不使用 |
| verify_index | bool；true | 启动时扫描索引 SHA256；false 省略大文件扫描，仍检查清单与来源 |
| topk | int；BCP=15，HotpotQA=5 | 每次查询默认返回文档数，须正数；原生 browser 调用可通过工具参数覆盖 |
| max_tool_tokens | int；32768 | HotpotQA/旧 Beacon 协议的单条工具返回 token 上限，超限终止；原生 BCP 不使用 |
| tool_call_retries | int；1 | HotpotQA/旧协议的格式错误修正次数，非负；不重试真实工具错误，原生 BCP 不使用 |
| snippet_tokens | int；512 | HotpotQA/旧协议的每篇搜索摘录 token 上限；原生 BCP 使用摘要高亮和浏览器参数 |
| read_tokens | int；4096 | HotpotQA/旧协议的每篇 visit 正文 token 上限；原生 BCP 使用 open 参数 |
| allow_visit | bool；true | HotpotQA/旧协议是否启用 visit；原生 BCP 固定提供 search/open/find |

| vLLM 字段（仅 Baseline/Plain） | 类型 / 默认 | 含义 |
|---|---|---|
| vllm_urls | str；脚本预设本机端口 | 逗号分隔的本机 http://127.0.0.1:PORT/v1；每个地址对应已启动的服务 |
| vllm_concurrency | int；32 | 每副本并发题数，须正数；不同题的浏览器和轨迹隔离，不控制同题工具调用数量 |
| vllm_timeout | float；300 | 单次请求超时秒数，须正且有限 |

服务端环境变量 `SA_VLLM_BIN`、`VLLM_GPU_MEMORY_UTILIZATION`、`SA_VLLM_TP` 和端口说明见 [32](32_browsecomp_plus_vllm.md) / [37](37_hotpotqa_vllm.md)。Beacon 本地压缩配置由训练权重读取，不通过上述服务变量配置。在线 BrowseComp 使用上游工具，逐题执行，离线检索参数不适用。

测试脚本通过 `VLLM_GPU_MEMORY_UTILIZATION` 设置服务显存使用比例，默认 `0.90`，可直接编辑脚本或在启动服务时传入，例如 `VLLM_GPU_MEMORY_UTILIZATION=0.70 bash scripts/baseline/sh/47_run_hotpotqa.sh serve 8030`。修改后须重启对应服务。兼容旧变量 `SA_VLLM_GPU_MEMORY`；同时设置时以新变量为准。

## 5. JUDGE 裁判参数

下表涵盖三种方法的 46/47 及 Beacon 旧独立评分入口。完整工作流见 [32 评分](32_browsecomp_plus_vllm.md#4-评分与结果)。

| 字段 | 适用范围 | 作用与修改提示 |
|---|---|---|
| judge_backend / judge_url | BCP 46 | local/openai 及 OpenAI 兼容基础地址；默认 openai、https://api.openai.com/v1。远程模式从环境读取 OPENAI_API_KEY，本地模式不使用 URL。 |
| judge_model | 离线 | local 时填本地目录；BCP openai 时填服务模型名（默认 gpt-5-mini）。HotpotQA 默认关闭语义裁判，模型留空。 |
| llm_judge | HotpotQA | 开启时加本地语义裁判。Beacon 45 默认为 true，三种方法的统一 47 默认为 false。 |
| judge_workers | BrowseComp | 远程裁判并发数，默认 1。 |
| judge_attempts | 全部 | 最多尝试次数，默认 3；解析失败仍保留错误状态和分母。 |
| judge_max_tokens | 全部 | 每次裁判输出预算；在线默认 1024，离线默认 4096。 |
| judge_timeout | BrowseComp / BCP 46 | 单次裁判请求超时秒数，默认 120，正且有限。 |
| judge_enable_thinking | 全部 | 是否允许 thinking，默认 False；与裁判兼容性一致。 |
| judge_max_context | 离线 | 本地裁判上下文上限，默认 32768。 |
| judge_temperature | 离线 | 裁判采样温度，默认 0。 |
| judge_top_p / judge_top_k | 离线 | 本地裁判采样参数，默认 0.8 / 20。 |
| seed | 离线 | 本地裁判随机种子，默认 42。 |
| SCORER_URLS / SCORER_API_KEY / SCORER_MODEL_NAME | BrowseComp | 远程裁判端点、密钥和模型名；在服务器环境配置。 |

## 6. TRAINING 完整字段

表中默认值直接对应脚本；兼容字段明确标注，修改后用 PLAN_ONLY 检查归档 train.yaml。

| 字段 | Plain 默认 | Beacon 默认 | 作用与修改提示 |
|---|---|---|---|
| deepspeed | `空字符串` | `空字符串` | 单卡保持 None；多卡 ZeRO 由本文件 DISTRIBUTED 生成完整配置。 |
| max_length | `16384` | `16384` | 完整轨迹 token 上限；超长过滤或报错，不静默截断 |
| per_device_batch_size | `1` | `1` | 轨迹 collator 限制为 1，使用梯度累积增大 batch |
| grad_accum_steps | `4` | `4` | 有效 batch = 进程数 × 单卡 batch × 累积步数 |
| learning_rate | `5e-05` | `5e-05` | 学习率；修改后重新 plan |
| weight_decay | `0.01` | `0.01` | 权重衰减 |
| lr_scheduler_type | `'constant'` | `'constant'` | 学习率调度，如 constant / cosine / linear |
| warmup_ratio | `0.0` | `'—'` | Plain 预热比例；范围 0–1 |
| max_grad_norm | `1.0` | `1.0` | 梯度裁剪阈值 |
| num_epochs | `1` | `1` | max_train_steps 为 null 时按 epoch 训练 |
| max_train_steps | `空字符串` | `空字符串` | null 按 epoch；正整数覆盖 epoch，单位 optimizer step |
| use_bf16 | `true` | `true` | 是否启用 BF16，硬件须支持 |
| optim | `'adamw_bnb_8bit'` | `'adamw_bnb_8bit'` | 单卡/DDP 优化器；DeepSpeed 自带 optimizer 时由 distributed 配置决定 |
| gradient_checkpointing | `true` | `false` | Plain 普通层重算；Beacon 使用其专用 checkpoint_blocks，不使用普通层重算。 |
| plain_attention_backend | `'sdpa'` | `'—'` | Plain 注意力实现；sdpa 或环境支持的其他实现 |
| plain_loss_chunk_size | `32` | `'—'` | Plain 分块计算监督 token loss 的块大小 |
| plain_checkpoint_loss | `true` | `'—'` | 是否重算分块输出头 loss，以计算换显存。 |
| plain_cpu_offload_activations | `true` | `'—'` | 用 CPU 内存换 GPU 激活显存 |
| plain_cpu_offload_threshold | `2048` | `'—'` | 达到该 token 长度才 offload；0 表示全部 |
| save_freq_steps | `200` | `200` | 周期保存间隔，单位 optimizer step |
| log_freq_steps | `5` | `5` | 兼容字段；logging_steps 已设置时以 logging_steps 为准 |
| eval_steps | `200` | `200` | 验证间隔，单位 optimizer step |
| seed | `42` | `42` | 训练随机种子 |
| shuffle_train_data | `true` | `true` | Beacon 是否打乱训练数据 |
| use_lora | `true` | `true` | true 训练 LoRA；false 为全参数，资源需求不同 |
| lora_r | `16` | `16` | LoRA 秩 |
| lora_alpha | `32` | `32` | LoRA 缩放参数 |
| lora_dropout | `0.05` | `0.05` | LoRA dropout |
| lora_target_modules | 投影模块列表 | 投影模块列表 | LoRA 投影模块名列表；按实际模型结构核对。 |
| logging_steps | `5` | `5` | 日志间隔，优先于 log_freq_steps |
| loss_segments | 见下表 | `'—'` | 逐 token 监督权重映射，字段说明见损失分段表。 |
| per_device_eval_batch_size | `1` | `'—'` | 验证 collator 仅支持 1 |
| save_total_limit | `2` | Research 为 `2` | 周期 checkpoint 最大保留数。Research 入口用 `0` 表示不限制，最终模型单独保存。 |
| beacon_layout_policy | `'—'` | `'configured'` | configured 采用 BEACON 中的布局；whole 强制整段兼容布局并规范化相关字段。 |
| distill_teacher_model_name_or_path | `'—'` | `空字符串` | 蒸馏 teacher；null 使用 student 基座，启用蒸馏需额外资源 |
| distill_teacher_device | `'—'` | `'auto'` | teacher 设备；auto/cuda 按 LOCAL_RANK 放到各进程 GPU（单进程使用当前 GPU，无 CUDA 时 auto 回退 CPU）；支持 cpu、cuda:N，多进程显式序号须与 LOCAL_RANK 一致；序号相对于 CUDA_VISIBLE_DEVICES |
| warmup_steps | `'—'` | `0` | Beacon 预热 optimizer 步数 |
| length_diagnostics_samples | `'—'` | `128` | 训练前统计样本数；0 可关闭 |

## 7. BEACON 完整字段

| 字段 | 默认值 | 作用与修改提示 |
|---|---|---|
| enable_beacon | `true` | 启用 Beacon 模型配置；Beacon 路线保持 True。 |
| beacon_train_mode | `'immediate'` | 带 labels 的训练/验证前向，immediate 或 delay。SH：`SA_BEACON__BEACON_TRAIN_MODE`。delay 原文 CE 一次、strict 压缩提交、真实 assistant token 重放；输出 KL 在压缩重放分支。要求启用 Beacon 且 preserve_native_linear_state=false。保存至检查点；生成模式仍由 GENERATION.beacon_mode 单独选择。详见 [31 §5.3](31_beacon.md#53-delay-训练与验证损失)。 |
| beacon_window | `1024` | window 布局文档窗口 token 数 |
| beacon_stride | `1024` | 兼容校验字段，当前推进按 window；不得大于 window |
| beacon_window_enabled | `false` | configured/window 模式需 true；whole 使用 false |
| beacon_ratio | `16` | 固定比例及推理比例；越小 Beacon 越多 |
| beacon_compression_mode | `'fixed'` | fixed 或 random；random 按训练样本采样 |
| beacon_compression_ratios | `[8, 16, 32, 64]` | random 训练的正整数候选列表，要求非空且无重复。 |
| beacon_attn | `'full-coverage'` | 当前仅支持 full-coverage |
| beacon_attention_backend | `'sdpa'` | Beacon 注意力后端；默认 sdpa，切换需验证模型与内核兼容性。 |
| beacon_param | `'q k v'` | 独立投影的空格分隔组合，可选 q/k/v/o；改变后 checkpoint 结构随之改变。 |
| beacon_embed_init | `'eos'` | Beacon token embedding 初始化来源，默认 eos。 |
| beacon_sink_size | `0` | 兼容字段；当前不使用 |
| beacon_attend_prev | `true` | 兼容字段；当前固定保留历史 Beacon |
| beacon_pos | `'append'` | append 或 intersect |
| eval_beacon_ratio | `空字符串` | 兼容字段；推理使用 beacon_ratio |
| beacon_linear_writer_rank | `128` | Qwen3.5 原生线性状态 writer 的低秩维度。 |
| beacon_preserve_native_linear_state | `false` | 保留原生线性注意力状态的消融开关；改变前评估记忆行为。 |
| beacon_question_memory_v1 | `false` | 启用问题条件记忆实验，默认关闭。 |
| beacon_question_max_tokens | `128` | 问题条件记忆最多读取的 question token 数。 |
| beacon_readout_distill_weight | `0.0` | readout 蒸馏权重，0 表示关闭 |
| beacon_output_distill_weight | `0.0` | 输出蒸馏权重；>0 加载 teacher |
| beacon_output_distill_temperature | `1.0` | teacher/student 输出蒸馏温度，必须为正。 |
| beacon_output_distill_strategy | `'all'` | 输出蒸馏 token 选取策略，默认 all；实验前核对 BeaconConfig 校验。 |
| beacon_output_distill_tokens | `8` | 蒸馏采样策略的 token 数。 |
| beacon_output_distill_doc_weighting | `false` | 是否按文档相关性调整输出蒸馏权重。 |
| beacon_output_distill_doc_epsilon | `0.1` | 文档权重平滑量，防止完全零权重。 |
| beacon_doc_region_split | `false` | 按子文档拆分；OpenSeeker 不支持 true |
| beacon_information_mode | `'whole'` | whole 对完整观测压缩；window 对窗口观测压缩，与窗口开关保持一致。 |
| beacon_information_loss | `false` | 开启续写监督需正 continuation 权重 |
| beacon_ce_loss_weight | `1.0` | assistant 交叉熵权重 |
| beacon_continuation_loss_weight | `0.1` | 续写 loss 权重；实际生效还需 information_loss 开启 |
| beacon_continuation_tokens | `4` | 启用 continuation 监督时的后续目标 token 数。 |
| beacon_continuation_per_beacon | `false` | 是否为每个 Beacon 建立 continuation 监督。 |
| beacon_keep_window | `0` | keep 段上限；0 整段；policy=configured 时生效 |
| beacon_loss_chunk_size | `32` | Beacon 监督 loss 分块大小 |
| beacon_checkpoint_loss | `true` | Beacon 输出头 loss 重算 |
| beacon_checkpoint_blocks | `true` | 训练时重算无状态 attention/MLP/writer，避免重放状态更新。 |
| beacon_cpu_offload_activations | `true` | 训练时将符合长度阈值的激活暂存 CPU，以主机内存换 GPU 显存。 |
| beacon_cpu_offload_threshold | `2048` | 达到该 token 长度才 offload |
| loss_segments | 见损失分段表 | 逐 token 监督权重映射，字段说明见损失分段表。 |

## 8. 损失分段权重

Plain 位于 TRAINING.loss_segments；Beacon 位于 BEACON.loss_segments。默认全部 1.0，0 表示该段不计监督 loss；观测体按协议不作 assistant 监督。

| 字段 | 监督区域 |
|---|---|
| think_tag | think 起止标签 |
| think_content | think 标签内部文本 |
| tool_call_tag | tool call 起止标签 |
| tool_call_content | tool call JSON 内容 |
| answer_tag | answer 起止标签 |
| answer_content | answer 内部文本 |
| other | 其他 assistant 文本 |
| search_tag | 兼容 Search-R1 的 search 标签 |
| search_content | 兼容 Search-R1 的 search 内容 |

## 9. DISTRIBUTED 多卡字段

DISTRIBUTED.zero2 / zero3 分别提供完整 DeepSpeed 字典；脚本不加载外部 ds JSON 文件。单卡保持 TRAINING.deepspeed=''。以下为配置键路径，zero3 仅 Plain。

| 字段 | 作用与修改提示 |
|---|---|
| bf16.enabled | auto：沿用 Trainer BF16 设置。 |
| train_micro_batch_size_per_gpu | auto：跟随单卡 batch，当前轨迹必须为 1。 |
| train_batch_size / gradient_accumulation_steps | auto：由卡数、单卡 batch、梯度累积解析。 |
| gradient_clipping | auto：跟随 max_grad_norm。 |
| optimizer.type | AdamW；使用 DeepSpeed 优化器时覆盖单卡/DDP 的 optim 选择。 |
| optimizer.params.lr / betas / eps / weight_decay | auto：与 Trainer 优化器参数保持一致。 |
| zero_optimization.stage | zero2=2，zero3=3，不可与后端名称冲突。 |
| zero_optimization.offload_optimizer.device / pin_memory | 默认 cpu / True，将优化器状态放到主机内存。 |
| zero_optimization.offload_param.device / pin_memory | ZeRO-3 默认 cpu / True，卸载模型参数。 |
| zero_optimization.overlap_comm | 默认 False，控制通信计算重叠。 |
| zero_optimization.contiguous_gradients | 默认 True，连续梯度存储。 |
| zero_optimization.reduce_bucket_size / allgather_bucket_size | 通信桶元素数，默认 10000000。 |
| zero_optimization.ignore_unused_parameters | ZeRO-2 默认 True，允许动态路径未参与梯度的参数。 |
| zero_optimization.stage3_prefetch_bucket_size | ZeRO-3 预取桶元素数，默认 10000000。 |
| zero_optimization.stage3_param_persistence_threshold | ZeRO-3 小参数常驻阈值，默认 10000。 |
| zero_optimization.stage3_max_live_parameters / stage3_max_reuse_distance | ZeRO-3 活跃参数/复用距离上限，默认各 100000000。 |
| zero_optimization.stage3_gather_16bit_weights_on_model_save | ZeRO-3 保存时聚合 16 位权重，默认 True。 |
| zero_allow_untested_optimizer | 默认 True，允许非内置兼容优化器组合；修改前在 Linux 验证。 |

## 10. 安装、报告与检查变量

| 脚本 | 变量 | 作用 |
|---|---|---|
| 00_setup_environment.py | ENVIRONMENT_DIR / TORCH_SPEC / TORCH_INDEX / PIP_INDEX / HF_ENDPOINT | 环境位置、PyTorch wheel、包源与 Hub 源；见 10 环境文档。 |
| 00_setup_environment.py | INSTALL_DEEPSPEED / DEEPSPEED_SPEC | 是否安装 DeepSpeed，以及待验证的版本约束。 |
| 87_collection_queue.py | COLLECTION_DIR / CANDIDATE_ORDER / RETRY_FAILED / APPLY_MIGRATION / TARGET_COUNT | 已有采集库的队列预览与迁移；默认只在内存副本处理，不调用 API，完整参数见 [25](25_collection_scheduling.md)。 |
| 89_assume_legacy_error_zero.py | DATASET_DIR / PROFILE / REASON | 为旧未知历史计数生成按 0 兼容的新副本；保留真实计数、原始消息和划分，更新文件指纹，不改数据库。用法见 [26](26_trajectory_quality.md#221-89将旧-unknown-历史计数显式按-0-兼容)。 |
| 88_trajectory_bucket_report.py | DATASET_DIR / SPLIT / ERROR_METRIC / BUCKETS / SCORE_DIR | 数据、准备阶段及已有模型评分的错误桶 JSON/CSV；SCORE_DIR 可空，不调用 API。完整默认与参数见 [26](26_trajectory_quality.md#4-88-错误桶统计)。 |
| 80_dataset_report.py | DATASET_DIR / SPLIT / LIMIT / OFFSET / TITLE | prepared/采集/检验目录或 JSONL 文件；SPLIT=auto 自动选择，LIMIT=-1 或 0 全量；详见 [22 HTML 报告](22_trajectory_collection.md#8-html-轨迹报告)。 |
| 81_prediction_report.py | METHOD / BENCHMARK / EVALUATION_DIR / SCORE_DIR / TITLE | 匹配测试记录并生成 HTML；SCORE_DIR 留空自动选择最新完成且预测指纹一致的 Judge 评分，或指定评分根目录。 |
| 90_validate.py | RUN_UNIT_TESTS / TEST_PATTERNS | 是否运行无模型标准库测试，以及测试文件模式。 |
| 91_test_algorithms.py | TEST_PATH / VERBOSE / TOKENIZER_PATH | Linux 算法回归范围、输出详细程度和可选本地 tokenizer；未缓存的 tokenizer 兼容测试会明确跳过。 |

## 11. 修改联动检查

- 更换模型：下载/准备本地模型 → 重新按相同 tokenizer 身份预处理 → 修改训练 MODEL_PATH/MODEL_FAMILY → 新实验。
- 更换长度或筛选条件：新 PROFILE → 修改训练 DATASET_DIR/max_length → 新 RUN_NAME。
- 更换多卡配置：同步 CUDA_VISIBLE_DEVICES、NPROC_PER_NODE、DISTRIBUTED_BACKEND 和对应 DISTRIBUTED。
- 更换 benchmark 来源或 BM25 权重：新 VERSION → 重新 prepare/index → 修改各测试 BENCHMARK_DIR/标题权重。
- 更换裁判：只修改 JUDGE/服务器裁判变量，继续指向原 EVALUATION_DIR，生成新的 scores 记录。


Baseline 独立评测入口：46 浏览器，48 official，49 original，50 official-read，51 original-read；参数和检验脚本集中说明于 [32](32_browsecomp_plus_vllm.md#6-baseline-独立协议测试)。48/49 固定关闭读取，50/51 固定开启；original 必须显式提供单一 system 的 PROMPT_DATA。


固定同题评测参数：`SA_GENERATION__QUESTION_SELECTION` 是从 Plain manifest 导出的有序清单 JSON，空值使用原规则；非空要求 `SA_GENERATION__LIMIT=-1`。通过 `scripts/tools/sh/86_question_selection.sh` 的 `export/compare` 导出与核验，操作和参数集中见 [32 第 7 节](32_browsecomp_plus_vllm.md#7-从-plain-导出固定题目清单对齐-baseline)。
