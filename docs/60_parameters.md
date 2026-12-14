# 60 参数参考

本页集中维护字段含义，操作步骤分别见[环境](10_environment.md)、[数据](20_data.md)、[训练](30_training.md)、[测试](40_evaluation.md)和[报告](70_artifacts.md)。数据来源与入口见[数据集索引](datasets/README.md)。

## 1. 命名、类型与默认值

- 普通逻辑字段加 SA_，如 MODEL_PATH→SA_MODEL_PATH；嵌套字段用双下划线，如 TRAINING.max_length→SA_TRAINING__MAX_LENGTH；HF_ENDPOINT 等真实环境变量不加前缀。
- 布尔写 true/false，列表/字典使用严格 JSON，空可选字段写空字符串；SH 中的显式 export 会覆盖终端值，只有写了环境 fallback 的字段才继承终端。
- 参数在匹配的 SH 修改，PY 只定义类型与执行。SA_ENTRY、SA_LAUNCHER、PROJECT_ROOT 是内部身份，不修改；参数、脚本与最终配置会归档。
- 本表保留原编号入口及 Plain/Beacon 共享训练的参考默认值。新 QA 默认使用 official-read、greedy、32768 上下文和 200 调用；BCP 各模式及其他入口可不同，运行以当前 SH 为准。
- 同名字段有阶段作用域：选题 LIMIT=0 全量，生成 LIMIT=-1 全量，HTML 报告 LIMIT=-1/0 全量；MAX_TOKENS 在教师/裁判中是各自单次响应预算。

<a id="get-document"></a>
### 官方协议的文档读取开关

HotpotQA、MuSiQue、2WikiMultiHopQA、TriviaQA、NQ 和 BrowseComp-Plus 的 official 系列共用以下规则。在对应 SH 内编辑，两个阶段独立配置。开关控制模型能否调用工具，开启后模型仍可只搜索。

| 阶段 | SH 参数 | 默认值与作用 |
|---|---|---|
| 教师采集 | `SA_ALLOW_VISIT` | 五套 QA 的 02、旧 43/48 默认 true。BrowseComp-Plus 的 36 默认 false，37 默认 true。决定教师工具列表、任务提示、学生协议和输出目录 |
| 模型测试 | `SA_GENERATION__ALLOW_VISIT` | 五套 QA 的 Baseline、Plain、Beacon 01 默认 true。BrowseComp-Plus 的官方 48 默认 false，Baseline 50 默认 true。决定提示词、可执行工具和结果记录 |

| 布尔值 | 实际模式 | 证据范围 |
|---|---|---|
| `false` | `official` | 只提供 `search(query)`，每次最多 5 条，每条片段最多 512 tokens。拒绝 `get_document`，QA 引用须来自已见的搜索片段 |
| `true` | `official-read` | 额外提供 `get_document(docid)`，可读取已发现的索引段，NQ 邻段规则见 [NQ](datasets/nq.md)。不改变搜索排名和片段预算 |

**以 NQ 仅搜索实验为例**

NQ 和 TriviaQA 的 `SA_TEACHER_TASK_PROMPT` 只在 02_collect 使用。分别默认 `nq-efficient-v2` 和 `qa-efficient-v2`，续收时恢复原 V2、V3 或 `official` 配置。它独立于工具权限、采集预算和评测配置。参数组合、示例路径与原始消息核对方法见 [NQ 采集提示词与续收](datasets/nq.md#teacher-prompt)。

1. 在 `scripts/data/nq/sh/02_collect.sh` 写 `export SA_ALLOW_VISIT=false`。输出在 `artifacts/datasets/nq-deepseek-trajectories/collections/official/<PROFILE>/`。切换模式不会续收另一目录的轨迹，同模式同 PROFILE 会尝试续收。
2. 03 的 `SA_COLLECTION_DIR` 指向该目录。04 的 `SA_INPUTS` 填其中实际生成的 `judgments/<运行目录>/verified.jsonl` 路径列表。为新 SFT 使用独立的 `SA_PROFILE`，训练时选择对应产物。
3. 在 `scripts/baseline/nq/sh/01_evaluate.sh` 写 `export SA_GENERATION__ALLOW_VISIT=false`。Plain、Beacon 同理。更新 `SA_RUN_NAME` 方便区分，清空 `SA_RESUME_FROM` 与 `SA_EVALUATION_DIR` 重新生成。名称不决定工具权限。
4. 查看采集的 `collection.json` 中的 `mode` 和评测的 `evaluation.json` 中的 `generation.allow_visit`。单一官方训练模式须与测试一致。只重评分沿用原预测，无法改变已执行的工具。

旧 original 协议的读取工具为 `visit`，Qwen 浏览器使用 search/open/find。以上开关说明仅适用于官方协议。Judge、离线 SFT 转换与训练不会重新执行检索。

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
| DATASET_NAME | 注册身份包括 openseeker、research、browsecomp-sft、browsecomp-plus-deepseek-trajectories、各 QA 的 `<dataset>-deepseek-trajectories` 及 mixed；与 DATASET_DIR 清单一致。 |
| MODEL_PATH | 训练基座或 baseline 本地权重；与 tokenizer 计长身份一致。 |
| MODEL_FAMILY | 训练适配族 qwen3/qwen35；baseline 固定原始 Qwen3.5。 |
| PLAN_ONLY | True 只校验/归档，不加载模型；False 正式训练且创建新记录。 |
| TRAINING_RUN | Plain/Beacon 同方法的训练实验根目录。使用最终模型时该实验须成功完成。Baseline 留空。 |
| CHECKPOINT | Plain/Beacon 测试专用，实际变量为 `SA_CHECKPOINT`。默认留空使用最终模型，也可填 `checkpoint-200` 或同实验中该目录完整路径。详见 [检查点测试](40_evaluation.md#checkpoints)。 |
| BENCHMARK_DIR | 准备好的共享 benchmark 版本目录。 |
| PROMPT_DATA | 原始/旧训练提示词入口可指定单一 system/tools；新 QA、BCP official/qwen-native 留空；Baseline original 必须提供，且读取能力匹配。 |
| EVALUATION_DIR | 成功测试根目录，含 job.json、evaluation.json、results/；填写后只评分，题集与 limit 沿用原记录。 |
| RESUME_FROM | 已成功完成的同方法评测目录。LIMIT 为累计目标题数；新任务复用原预测并写入新目录。 |
| SCORE_AFTER_GENERATION | 46/47 默认 false，仅生成；true 在生成完成后评分。EVALUATION_DIR 非空时总是只评分。 |
| OVERLAP / OVERLAP_THRESHOLD | BrowseComp/BrowseComp-Plus 的 off/filter/train：全部题、排除重合题、训练原题拟合；train 需 TRAINING_RUN。阈值默认 0.30，仅影响模糊匹配。详见 [质量筛选](20_data.md#quality)。HotpotQA 47 不使用。 |

## 3. 数据准备与筛选

| 变量 | 作用与修改提示 |
|---|---|
| REPO_ID / MODEL_NAME | 模型下载仓库与本地归档名；改变仓库同步修改归档名。 |
| REVISION | Hub tag/branch/commit；下载时解析并记录不可变 commit。 |
| SOURCE | OpenSeeker: polar/zephyr，联合本地输入可 combined；Research: research；browsecomp-sft 和本地采集来源按其入口固定，不能互换身份。 |
| SNAPSHOT_DIR | 原始下载 commit 目录，依来源读取完整 jsonl_inputs 或 parquet_inputs。 |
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

| 参数 | 类型 / 默认 | 作用 |
|---|---|---|
| TRAJECTORY_QUALITY_FILTER | dict / `{"mode":"filter","splits":["train"],"max_search_calls":20}` | NQ 和 TriviaQA 04_prepare_sft。空对象关闭，audit 仅统计，filter 执行排除。各阈值、人工排除与输出字段见 [NQ 轨迹质量过滤](datasets/nq.md#trajectory-quality) |
| ERROR_METRIC | str / tool_recovery | 当前轨迹恢复数，或本题此前 incorrect_count / collection_fail_count / failure_count |
| ERROR_KEEP_RATIOS | dict / {} | 各桶内部保留比例 [0,1]；{} 关闭；显式配方未列桶保留 0；支持 K+ 和 unknown |
| ERROR_SAMPLE_SPLITS | list / ["train"] | 应用配额的 split；其他 split 保留所有合格数据 |
| SAMPLE_SEED | int / 42 | 桶内哈希抽样种子；与 SEED 的题目划分分开 |
| RECOVERY_POLICY | str / exclude | exclude 排除恢复轨迹；mask 保留真实上下文并屏蔽非法调用正文/结束标记损失 |

## 4. GENERATION 推理参数

| 字段 | 类型 / 默认 | 含义与约束 |
|---|---|---|
| prompt_profile | str；BCP=qwen-native，HotpotQA=benchmark | BCP 46 共享 Qwen 浏览器；旧 HotpotQA 47 使用 benchmark，新 QA 固定 official，allow_visit 默认 true。入口固定协议，勿跨模式覆盖 |
| prompt_date | optional；空 | 仅原生 BCP，YYYY-MM-DD；空值用运行日，续测沿用原日期。跨方法请显式设相同日期 |
| limit | int；-1 | -1 全量；正数取筛选后题集前 N 题；0 不合法；续测表示累计题数 |
| max_context | int；BCP=131072，HotpotQA=32768 | 每轮输入加输出 token 上限。Beacon 同样按压缩前输入检查，不因压缩扩大题目预算 |
| max_new_tokens | int；8192 | 单轮 assistant 输出 token 上限，还受剩余 max_context 限制 |
| max_turns | int；200 | 每题最多 assistant 生成轮数，包含思考与工具调用轮次；同轮 N 个调用只占 1 轮 |
| tool_count | int；BCP=4096，HotpotQA=200 | 每题累计工具调用对象预算，不是每轮上限；同轮 N 个对象计 N 次，超预算整批拒绝。浏览器将 query 列表拆成多次 search；旧 search 协议的单个数组参数仍属于一次调用 |
| decoding | str；sample | greedy 确定性解码或 sample 采样 |
| beacon_mode | str；immediate | 仅 Beacon：immediate 在生成前压缩；delay 新正文先供一次 assistant completion 使用，再从旧状态提交 Beacon 并重放输出。SH 为 `SA_GENERATION__BEACON_MODE`，CLI 为 `--beacon-mode`。固定延迟一轮，不使用未来 query；需要题内缓存且 `beacon_preserve_native_linear_state=false`。不改变训练配置、ratio 或 observation_window。机制及成本见 [Beacon 推理](40_evaluation.md#beacon-inference)。 |
| repetition_penalty | float；1.0 | 正有限值，1.0 无额外惩罚；Beacon 对当前可见 token 应用惩罚 |
| temperature | float；1.0 | sample 采样温度，须正且有限；greedy 忽略采样温度 |
| top_p | float；1.0 | sample 的累积概率阈值，范围 (0,1] |
| generation_seed | int；42 | [0, 2147483647]；本地模型按题目文本派生采样种子，vLLM 请求携带固定 seed |
| observation_window | int；0 | 仅 BCP；0 保留全部工具轮次，正整数保留最近 N 个成功工具轮次，旧观测用占位替换；完整轨迹保存 |
| num_workers | int；1 | Beacon 本地 GPU 模型副本数，每卡一份。Baseline/Plain 使用 vLLM，并发参数见下表 |
| retriever | str；bm25 | 默认 bm25。BCP 可选 qwen3-embedding-8b，[NQ](datasets/nq.md#dpr) 可选 dpr-nq |
| vector_index_dir | optional；空 | BCP dense 必填。NQ DPR 默认使用 BENCHMARK_DIR/vector_indexes/dpr-nq |
| embedding_model_path | optional；空 | BCP dense 填本地 Qwen3-Embedding-8B commit 目录。NQ DPR 默认使用索引内的 model/ |
| embedding_device | str；cuda:0 | dense 查询编码设备，编号相对 CUDA_VISIBLE_DEVICES；可设 cpu，注意速度与内存 |
| title_weight | float；1.0 | 仅 SQLite BM25 的标题权重，须与建索引一致。官方 Lucene 和 dense 不使用 |
| verify_index | bool；true | 启动时扫描索引 SHA256；false 省略大文件扫描，仍检查清单与来源 |
| topk | int；BCP=15，HotpotQA=5 | 每次查询默认返回文档数，须正数；原生 browser 调用可通过工具参数覆盖 |
| max_tool_tokens | int；32768 | 文本工具协议含 official 的单条响应上限，超限终止不截断；原生 BCP 浏览器使用字符策略 |
| tool_call_retries | int；1 | HotpotQA/旧协议的格式错误修正次数，非负；不重试真实工具错误，原生 BCP 不使用 |
| snippet_tokens | int；512 | HotpotQA/旧协议的每篇搜索摘录 token 上限；原生 BCP 使用摘要高亮和浏览器参数 |
| read_tokens | int；4096 | HotpotQA/旧协议的每篇 visit 正文 token 上限；原生 BCP 使用 open 参数 |
| allow_visit | bool；true | official 控制 get_document，旧协议控制 visit；原生 BCP 固定提供 search/open/find |

| vLLM 字段（仅 Baseline/Plain） | 类型 / 默认 | 含义 |
|---|---|---|
| vllm_urls | str；脚本预设本机端口 | 逗号分隔的本机 http://127.0.0.1:PORT/v1；每个地址对应已启动的服务 |
| vllm_concurrency | int；32 | 每副本并发题数，须正数；不同题的浏览器和轨迹隔离，不控制同题工具调用数量 |
| vllm_timeout | float；300 | 单次请求超时秒数，须正且有限 |

## 5. JUDGE 裁判参数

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

字段位于 TRAINING，实际 SH 前缀 SA_TRAINING__；空可选值表示 None。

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
| save_total_limit | `2` | Research 为 `2` | 周期 checkpoint 最大保留数，`0` 表示不限制，实际默认以所选 SH 为准；最终模型单独保存。 |
| beacon_layout_policy | `'—'` | `'configured'` | configured 采用 BEACON 中的布局；whole 强制整段兼容布局并规范化相关字段。 |
| distill_teacher_model_name_or_path | `'—'` | `空字符串` | 蒸馏 teacher；null 使用 student 基座，启用蒸馏需额外资源 |
| distill_teacher_device | `'—'` | `'auto'` | teacher 设备；auto/cuda 按 LOCAL_RANK 放到各进程 GPU（单进程使用当前 GPU，无 CUDA 时 auto 回退 CPU）；支持 cpu、cuda:N，多进程显式序号须与 LOCAL_RANK 一致；序号相对于 CUDA_VISIBLE_DEVICES |
| warmup_steps | `'—'` | `0` | Beacon 预热 optimizer 步数 |
| length_diagnostics_samples | `'—'` | `128` | 训练前统计样本数；0 可关闭 |

## 7. BEACON 完整字段

字段位于 BEACON，实际 SH 前缀 SA_BEACON__；布局与状态变化须新训练实验。

| 字段 | 默认值 | 作用与修改提示 |
|---|---|---|
| enable_beacon | `true` | 启用 Beacon 模型配置；Beacon 路线保持 True。 |
| beacon_train_mode | `'immediate'` | 带 labels 的训练/验证前向，immediate 或 delay。SH：`SA_BEACON__BEACON_TRAIN_MODE`。delay 原文 CE 一次、strict 压缩提交、真实 assistant token 重放；输出 KL 在压缩重放分支。要求启用 Beacon 且 preserve_native_linear_state=false。保存至检查点；生成模式仍由 GENERATION.beacon_mode 单独选择。详见 [delay 训练](30_training.md#delay-training)。 |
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
| beacon_output_distill_strategy | `'all'` | all 覆盖全部有效 keep 预测位置；prefix 取每个压缩后 keep 段前 N 个；stratified 按思考/搜索/回答分层选点，N 由 output_distill_tokens 控制，压缩正文和无效目标不参与。 |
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

Plain 位于 TRAINING.loss_segments，Beacon 位于 BEACON.loss_segments。默认各权重 1，0 表示该段不计 loss，观测不作 assistant 监督。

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
| 02_download_wiki18.py | OUTPUT_DIR / DOWNLOAD_ENGINE / DOWNLOAD_CONNECTIONS / DOWNLOAD_ATTEMPTS / DOWNLOAD_ENDPOINT | 固定共享 wiki ZIP 的持久缓存、aria2/curl 选择、连接数、失败尝试和 HTTPS 来源；续传与导入见 [下载说明](20_data.md#download-resume)。 |
| 00_setup_environment.py | ENVIRONMENT_DIR / TORCH_SPEC / TORCH_INDEX / PIP_INDEX / HF_ENDPOINT | 环境位置、PyTorch wheel、包源与 Hub 源；见 10 环境文档。 |
| 00_setup_environment.py | INSTALL_DEEPSPEED / DEEPSPEED_SPEC | 是否安装 DeepSpeed，以及待验证的版本约束。 |
| 87_collection_queue.py | COLLECTION_DIR / CANDIDATE_ORDER / RETRY_FAILED / APPLY_MIGRATION / TARGET_COUNT | 已有采集库的队列预览与迁移；默认只在内存副本处理，不调用 API，完整参数见 [采集调度](20_data.md#scheduling)。 |
| 89_assume_legacy_error_zero.py | DATASET_DIR / PROFILE / REASON | 为旧未知历史计数生成按 0 兼容的新副本；保留真实计数、原始消息和划分，更新文件指纹，不改数据库。用法见 [质量筛选](20_data.md#quality)。 |
| 88_trajectory_bucket_report.py | DATASET_DIR / SPLIT / ERROR_METRIC / BUCKETS / SCORE_DIR | 数据、准备阶段及已有模型评分的错误桶 JSON/CSV；SCORE_DIR 可空，不调用 API。完整默认与参数见 [质量筛选](20_data.md#quality)。 |
| 80_dataset_report.py | DATASET_DIR / SPLIT / LIMIT / OFFSET / TITLE | prepared/采集/检验目录或 JSONL 文件；SPLIT=auto 自动选择，LIMIT=-1 或 0 全量；详见 [教师采集](20_data.md#teacher)。 |
| 81_prediction_report.py | METHOD / BENCHMARK / EVALUATION_DIR / SCORE_DIR / TITLE | 导出完整测试轨迹 HTML；BENCHMARK 支持 nq / hotpotqa / triviaqa / musique / 2wikimultihopqa / browsecomp / browsecomp-plus，须匹配测试清单。SCORE_DIR 留空自动选择最新可用且预测指纹一致的 EM/F1 或 Judge 评分（可含已完成汇总的 judge 错误任务），或指定评分根目录；未评分也可导出。 |
| 90_validate.py | RUN_UNIT_TESTS / TEST_PATTERNS | 是否运行无模型标准库测试，以及测试文件模式。 |
| 91_test_algorithms.py | TEST_PATH / VERBOSE / TOKENIZER_PATH | Linux 算法回归范围、输出详细程度和可选本地 tokenizer；未缓存的 tokenizer 兼容测试会明确跳过。 |

### 所有下载入口的公共参数

下载模式与限制统一见 [20 下载配置](20_data.md#download-transport)。参数在 `scripts/lib/download.sh` 维护，也可在运行 SH 前 export；不改变各数据集 VERSION/PHASE 的类型定义。

| 参数 | 含义 |
|---|---|
| SA_DOWNLOAD_ENGINE | auto（SH默认）/aria2/curl/hub/xet/hf-transfer，选择 Hub 文件下载路径；旧 hf_transfer 需独立 Hub 0.x 环境 |
| SA_DOWNLOAD_HTTP_ENGINE | auto/aria2/curl，官方非 Hub URL 的下载路径 |
| SA_DOWNLOAD_ENDPOINT | HTTPS Hub/Mirror origin，非空时覆盖 HF_ENDPOINT |
| SA_DOWNLOAD_CONNECTIONS | 1..16，aria2 单文件连接数，默认 8 |
| SA_DOWNLOAD_WORKERS | 1..32，外部模式的文件并发，默认 2；NQ 分片与模型/索引快照使用 |
| SA_DOWNLOAD_ATTEMPTS | 1..100，外部 HTTP 失败尝试次数，默认 5 |
| SA_DOWNLOAD_CACHE | 外部 Hub 文件持久缓存根目录，默认 artifacts/cache/downloads；共享 wiki 仍复用原 02 的专用缓存目录 |
| HF_XET_HIGH_PERFORMANCE | 0/1，默认 0，只对原生 Xet 下载相关；不是续传或镜像开关 |

## 11. QA 资源与选题

下列为顶层 SA_字段，00_assets/01_questions 按数据集支持的 SCHEMA 读取；MuSiQue 使用自己的候选段落资源，没有 CORPUS_SOURCE/CORPUS_LIMIT/CORPUS_CHUNK_WORDS 等四套 QA 语料开关。

| 字段 | 类型 / 含义 |
|---|---|
| VERSION | str，benchmark 资源目录；NQ 默认复用 flashrag_v1，其他三套 QA 默认 official_v1，MuSiQue 嵌套入口默认 official_v2（旧编号保留 v1）；已有版本填实际目录名，改变语料/索引用新版本 |
| PHASE | str，download-data/download-corpus/download-associations/prepare/index/download-index/verify；NQ 默认 verify，仅校验现有 prepared/索引并记录 job，不下载/重建；旧编号下载流程使用 download 等，见所属数据集 |
| REVISION | optional，源 commit/tag；FlashRAG 空时采用代码固定 commit，MuSiQue 空时首次解析 main，后续复用 pin |
| TITLE_WEIGHT | finite float>0，BM25 标题相对正文权重，正文固定 1；索引/查询配置一致 |
| INDEX_REPO / INDEX_REVISION | optional，显式项目 SQLite 索引仓库及 revision；download-index 必须有 repo，无默认官方地址 |
| CORPUS_SOURCE | str，official 使用所属官方语料/证据；wiki18_100w 使用共享 FlashRAG passages，NQ 默认 wiki18_100w，其他三套默认 official；切换要新 VERSION |
| CORPUS_REVISION | optional，仅 NQ 官方 Hub 语料的独立 commit/tag，空用代码固定 commit；其他 URL 发布、共享 wiki、本地导入留空 |
| CORPUS_PATH | optional，official：本地原格式文件/目录，记录全部 SHA256且不声明完整；wiki18_100w：可填独立下载脚本生成的完整 ZIP，按固定 commit 的大小/SHA256 核验；格式见各数据集文件 |
| CORPUS_CHUNK_WORDS | int≥0，official 默认 1024，长文按空白分词固定切段，0 保留全文；wiki18 忽略并保持原段落/ID；改变须新 VERSION/索引 |
| CORPUS_LIMIT | int≥0，0 处理全部语料、正数限制预处理输出前 N 段；仅供 smoke 并标子集，不减少下载量 |
| SELECTION / SEED / LIMIT | original 或 shuffle / 打乱种子 / 选题数量 0 全部，先保护与去重再打乱截取 |
| HOPS | MuSiQue 的[2,3,4]非空无重复子集，默认[3,4]，仅选择 answerable train |
| COVERAGE_POLICY | MuSiQue/旧 HotpotQA 的 complete 或 all，控制支持文本覆盖要求；FlashRAG 没有伪覆盖开关 |
| PROTECTED_QUESTIONS | list，额外保护的 JSONL 路径，行含 query/question；自身全部 dev/test 始终保护 |
| QUESTIONS_DIR | str，01_questions 产物，采集时校验 train 成员、快照和语料身份 |
| DATASETS | dict，混合的注册来源→prepared 目录，字段顺序决定 RATIO；不能和旧三个显式父路径同时传入 |
| RATIO | str，冒号分隔非负整数，与配置来源数一致，至少一项>0；允许 0，按轨迹数无放回采样 |

## 12. 教师采集

这些是顶层 SA_参数，不是 GENERATION__评测字段。新 QA/MuSiQue 固定 native，学生可选 official 或 official-read、top-5/512，默认 BM25。[NQ](datasets/nq.md#dpr) 可用 RETRIEVER=dpr-nq，EMBEDDING_DEVICE 默认 cpu。BCP34–38/41 按各自 schema 开放。

| 参数 | 意义与约束 |
|---|---|
| `PROFILE` | 同一模式下的采集版本名。只允许字母、数字、下划线、连字符；沿用原名称即可续收，代码和生成配置变化自动记录历史 |
| `BENCHMARK_DIR` | 已准备的 benchmark 根目录，含 prepared/questions.jsonl、清单、语料和索引 |
| `PROMPT_DATE`（仅 41） | YYYY-MM-DD，与 46 的 GENERATION__PROMPT_DATE 对齐。空值首次取运行机器日期，续收沿用归档日期；显式改日期会改变 system，须新建 PROFILE |
| `RETRIEVER` | NQ 可选 `bm25` 或 `dpr-nq`。BCP 采集模式可选 `bm25`（默认）或 `qwen3-embedding-8b`（本地查询编码 + CPU FAISS 内积排序）。BM25 在完整官方数据上使用 Lucene。切换检索器须新 PROFILE |
| `VECTOR_INDEX_DIR` | NQ DPR 留空使用默认目录。BCP 向量模式必填：33 下载的官方分片快照根目录，或已准备的转换/自编码索引目录；与当前语料版本匹配。BM25 留空 |
| `EMBEDDING_MODEL_PATH` | NQ DPR 留空使用索引内的 model/。BCP 向量模式必填：本地 Qwen3-Embedding-8B 模型 commit 目录，与向量清单匹配；不是教师模型、学生模型或 snippet tokenizer。BM25 留空 |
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
| `CANDIDATE_ORDER` | 默认 failure-count：按累计采集失败 + 答案判错次数升序，次数相同按入队顺序；original：启动按原入库顺序，本轮重试排队尾。新题为 0 次优先，次数跨启动累计；完整定义、旧库迁移和预览见 [采集调度](20_data.md#scheduling) |
| `QUESTION_RETRIES` | 非负整数，默认 0。本次运行每题首次采集失败后额外完整执行的上限；2 表示本次最多 3 次。按 CANDIDATE_ORDER 重新入队，完成即停止；仅 RETRY_FAILED=true 生效 |
| `MAX_RECOVERABLE_TOOL_ERRORS` | 单次整题尝试内允许追加的工具调用错误反馈总数，非负整数。仅 36/37 的 text 路径可设非零；native 默认且必须 0。0 不追加恢复反馈，第一次违规即失败，但固定边界指引、严格协议和证据检查仍生效。仅 official/official-read 支持非零值；与 RETRY_FAILED 无关 |
| `MAX_CONSECUTIVE_TOOL_ERRORS` | 正整数，默认 2。连续允许追加的错误反馈数，成功执行工具后清零；累计总数不清零。仅总数非零时生效，关闭恢复时仍须填写正整数 |
| `TEACHER_PROTOCOL`（仅 36/37） | native（默认）使用原生教师、文本学生；text 使用旧文本采集。切换须新 PROFILE；native 必须 MAX_RECOVERABLE_TOOL_ERRORS=0，详见 [教师协议](20_data.md#teacher) |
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

### 本地轨迹裁判

03_judge 及 39 使用以下顶层字段，区别于 benchmark 的 JUDGE__块。

| 39 检验参数 | 意义 |
|---|---|
| `COLLECTION_DIR` / `RUN_NAME` | 源采集目录及检验标签；每次检验生成新时间戳目录，不覆盖旧结果 |
| `URLS` / `MODEL` | 本地模型端点列表及服务名称；所有端点先校准，再按题序轮转分配 |
| `WORKERS` | 并发校验请求数；可大于端点数，由模型服务批处理 |
| `ATTEMPTS` | 网络或格式失败的最多尝试次数；有效 B 判定不重试 |
| `MAX_TOKENS` / `TIMEOUT` | 单次校验生成预算、超时秒数；截断或超时按未知处理 |
| `ENABLE_THINKING` | 本地模型模板开关，默认 false；模型须支持 OpenAI 兼容 chat completions 和该模板参数 |

## 13. 参数联动

| 变更 | 必须联动 |
|---|---|
| 模型/tokenizer | 新计长 prepared→训练 MODEL_PATH/FAMILY→新实验，不能只换权重路径 |
| 长度/质量/错误桶 | 从原输入或 verified 准备新 PROFILE，改训练目录/max_length |
| 题库/语料/标题权重 | 新 VERSION 及匹配索引，再改采集/测试 BENCHMARK_DIR |
| 多卡 | CUDA_VISIBLE_DEVICES、NPROC_PER_NODE、DISTRIBUTED_BACKEND 与对应 DISTRIBUTED 一致 |
| 裁判 | 保留原 EVALUATION_DIR，修改裁判配置后新建 scores，不重采预测 |
| Beacon delay | 训练 BEACON_TRAIN_MODE 与生成 BEACON_MODE 独立；strict 状态及缓存约束不能关闭 |
| 同题对照 | 86 导出 QUESTION_SELECTION，LIMIT 为累计上限（-1 全量），固定清单续测留空时按题库顺序补题，填新清单时按清单追加未测 ID，核验实际 ID/顺序 |

详细报告参数在[70](70_artifacts.md)；在线 SUMMARY/SCORER 字段在[BrowseComp](datasets/browsecomp.md)；向量资源字段在[BrowseComp-Plus](datasets/browsecomp-plus.md)。
