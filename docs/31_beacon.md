# 31 Beacon 完整实验指南

多数据集 Beacon 入口是 `scripts/beacon/<dataset>/sh/{00_train,01_evaluate}.sh`，mixed 训练入口同级。它们复用本页的 Beacon 参数和共享压缩逻辑；新 QA 数据、固定 official-read 与独立 held-out 保护见 [统一手册](datasets/README.md)。

MuSiQue DeepSeek 训练使用本页 `11_train_research.sh`：设 DATASET_NAME=`musique-deepseek-trajectories`，DATASET_DIR 指向 data/50 的 prepared 版本。共享助手监督与观测压缩规则，完整准备和筛选见 [28 MuSiQue](28_musique_deepseek.md)；独立 BCP 测试沿用现有 official-read 配置。

HotpotQA DeepSeek 训练使用本页现有 `11_train_research.sh`，设 DATASET_NAME=`hotpotqa-deepseek-trajectories`，DATASET_DIR 指向 45 的 prepared。共享助手监督与观测压缩规则，详见 [27](27_hotpotqa_deepseek.md)；训练后 BCP 使用 48 official 并设 GENERATION__ALLOW_VISIT=true。

BrowseComp-Plus 同轮多调用的协议、计数、停止条件和兼容策略统一见 [24 工具调用](24_browsecomp_tool_calls.md)。所有方法默认支持，无需单独开关。

36/37 的 official/official-read 现默认使用原生教师采集，再转换为原有文本学生协议；训练编码和对应 official 评测入口保持一致，不改用 46 浏览器协议。配置与转换契约见 [23 official 教师](23_official_teacher.md)。

与 46 浏览器评测对齐的数据使用 41 采集（qwen-native，DeepSeek 原生工具调用接入 search/open/find），经 39 检验、40 计长划分后训练；40 默认版本名为 `qwen_native_v1_flash_qwen35_L16384_s42`。Beacon 与 Plain 读取同一 prepared，原始输入 token 和监督标签一致，工具正文压缩区域从 Qwen 模板定位。训练与 46 共用模板和长观测处理，逐轮验证前缀。训练后使用 Beacon 的 46，设置 `SA_OVERLAP=filter`，空 PROMPT_DATE 继承训练数据日期；配置不一致会报错。旧文本 prepared 必须重建，见 [22 采集手册](22_trajectory_collection.md)。

拟合诊断可将 SA_OVERLAP 改为 train，只评测实际训练原题；off 保留全部并输出训练/非训练分组。40 按错误桶抽样、88 统计及参数配方统一见 [26](26_trajectory_quality.md)。

使用新教师轨迹时，在 `scripts/beacon/sh/11_train_research.sh` 设置 `SA_DATASET_NAME=browsecomp-plus-deepseek-trajectories`，`SA_DATASET_DIR` 指向 40 脚本产生的 prepared 版本。与 Plain 可共享只读 prepared 文件，训练目录和检查点保持独立。采集、检验和评测隔离规则见 [22 轨迹采集与校验](22_trajectory_collection.md)。

本文字段名称表示逻辑参数：SH 中普通变量加 `SA_` 前缀，例如 `MODEL_PATH` 对应 `SA_MODEL_PATH`；嵌套键用双下划线，例如 `TRAINING.max_length` 对应 `SA_TRAINING__MAX_LENGTH`。环境变量如 `HF_ENDPOINT` 不加前缀。实际可编辑名称、类型与默认值见 [60 参数](60_parameters.md)。

## 1. 实验顺序

安装环境 → 准备本地模型 → 准备一种训练数据 → 准备三个 benchmark → 校验训练计划 → 训练 → 三项测试 → 三项独立评分 → 检查产物。

公共前置步骤按 [10 环境准备](10_environment.md) 和 [20 数据准备](20_data.md) 执行。每个 SH 文件顶部包含完整待改参数；执行时只传脚本文件名。

## 2. 选择数据并修改训练脚本

| 训练数据 | 入口 | `SA_DATASET_DIR` 指向 |
|---|---|---|
| OpenSeeker | `scripts/beacon/sh/10_train_openseeker.sh` | `artifacts/datasets/openseeker/prepared/<PROFILE>` |
| Research | `scripts/beacon/sh/11_train_research.sh` | `artifacts/datasets/research/prepared/<PROFILE>` |
| [BrowseComp-Plus SFT](21_browsecomp_sft.md) | `scripts/beacon/sh/11_train_research.sh`，设 `SA_DATASET_NAME=browsecomp-sft` | `artifacts/datasets/browsecomp-sft/prepared/<PROFILE>` |
| [DeepSeek 教师轨迹](22_trajectory_collection.md) | `scripts/beacon/sh/11_train_research.sh`，设 `SA_DATASET_NAME=browsecomp-plus-deepseek-trajectories` | `artifacts/datasets/browsecomp-plus-deepseek-trajectories/prepared/<PROFILE>` |
| [混合数据](20_data.md#5-可选混合-openseeker-与-research) | `scripts/beacon/sh/11_train_research.sh`，设 `SA_DATASET_NAME=mixed` | `artifacts/datasets/mixed/prepared/<PROFILE>` |

BrowseComp-Plus SFT 支持保留原始 system 与调用协议：预处理设 `SA_SYSTEM_PROMPT_MODE=original`，训练使用新数据版本，49 号原始协议评测使用 `SA_GENERATION__PROMPT_PROFILE=original`。主分片默认按官方任务适配，辅助分片独立处理；46/48/49 分别为浏览器/官方任务/原始协议入口。详见 [原始 system 训练与推理](21_browsecomp_sft.md#保留原始-system-的训练与推理)。

在选定文件中修改：

1. `SA_MODEL_PATH`：本地基座路径，与该数据 manifest 的 tokenizer 身份完全相同。
2. `SA_DATASET_DIR`：对应 prepared 版本，不能交叉使用数据身份。
3. `SA_MODEL_FAMILY`：默认 qwen35；使用 Qwen3 时改 qwen3 并重新按其 tokenizer 预处理。
4. `SA_RUN_NAME`：如 `qwen35_L16384_s42`；创建目录时自动加 UTC 时间和随机后缀。
5. `TRAINING`：学习率、长度、梯度累积、训练轮数/步数、随机种子、保存与评估间隔。
6. `ENVIRONMENT`：GPU 编号；多卡同步 `NPROC_PER_NODE`、`DISTRIBUTED_BACKEND`，ZeRO 配置位于本文件 `DISTRIBUTED`。

## 3. Beacon 专用参数

默认 `beacon_layout_policy='configured'`，`beacon_information_mode='whole'`，`beacon_window_enabled=false`，按完整工具观测区段压缩；默认固定比例 `beacon_ratio=16`。只压缩工具观测体，保留原始 system、问题和 assistant 监督协议。

| 目标 | 修改项 | 联动要求 |
|---|---|---|
| 固定压缩比例 | `SA_BEACON__BEACON_RATIO` | 训练与测试读取同一 checkpoint 配置 |
| 延迟一轮训练 | `SA_BEACON__BEACON_TRAIN_MODE=delay` | 默认 immediate；需 strict writer。生成评测另设 `SA_GENERATION__BEACON_MODE=delay`，详见 5.3 |
| 随机压缩训练 | `beacon_compression_mode='random'`、`beacon_compression_ratios` | 推理仍使用固定 `beacon_ratio` |
| 窗口布局 | `beacon_information_mode='window'`、`beacon_window_enabled=true`、`beacon_window`、`beacon_stride` | 保持 `beacon_layout_policy='configured'`；stride 不大于 window |
| 兼容整段布局 | `SA_TRAINING__BEACON_LAYOUT_POLICY='whole'` | 会规范化部分布局字段；先检查归档 train.yaml |
| 输出蒸馏 | `beacon_output_distill_weight`、teacher 参数 | 大于 0 会额外加载 teacher；预留内存与显存 |
| 显存优化 | `beacon_checkpoint_blocks`、`beacon_checkpoint_loss`、CPU offload | 训练默认开启；不用普通 gradient_checkpointing 代替 |

逐项默认值和字段说明见 [60 参数手册](60_parameters.md)。Beacon 多卡训练支持 DDP 和 ZeRO-2。推荐 46/47 评测入口默认使用 `sample`；旧入口默认 `greedy`。设置 `SA_GENERATION__DECODING=sample` 可启用按题设种子的采样，并用 `SA_GENERATION__TEMPERATURE` 和 `SA_GENERATION__TOP_P` 调整采样。

## 4. 校验计划与训练

先将选定文件 `SA_PLAN_ONLY=true` 后运行；要求 prepared 数据已存在，程序校验来源、协议、tokenizer、长度与划分，归档配置但不加载模型。计划目录的 `operation=plan`，不能直接用于测试。

将同一文件 `SA_PLAN_ONLY=false` 后运行正式训练。例如选择 OpenSeeker：

```bash
bash scripts/beacon/sh/10_train_openseeker.sh
```

选择 Research 则运行：

```bash
bash scripts/beacon/sh/11_train_research.sh
```

每次正式运行建立新实验，保存 `train.yaml`、`experiment.json`、脚本副本、日志和模型。默认 LoRA 结束后自动合并，成功的 `models/model/train_summary.json` 中 `final_model_path` 是测试使用的模型。最终模型模式要求训练成功。若最终合并失败，可另选该实验中已完整保存的周期检查点。

## 5. 配置测试

正式对照实验使用下面两个统一入口，完整生成、评分与参数说明集中在对应评测文档。

| Benchmark | 推荐入口 | 共享行为 |
|---|---|---|
| BrowseComp-Plus | `scripts/beacon/sh/46_run_browsecomp_plus.sh` | [32 评测说明](32_browsecomp_plus_vllm.md)：与 Baseline/Plain 使用相同 Qwen 原生浏览器、BM25/向量检索和预算 |
| HotpotQA | `scripts/beacon/sh/47_run_hotpotqa.sh` | [37 评测说明](37_hotpotqa_vllm.md)：统一 benchmark 提示词、BM25、答案/支持事实指标 |

填写 `SA_TRAINING_RUN`；`SA_CHECKPOINT` 留空使用成功训练的最终模型，或填写同实验的 `checkpoint-200`。周期检查点也可来自运行中或失败的正式训练，文件完整性要求见 [33 检查点](33_checkpoint_evaluation.md)。`SA_PROMPT_DATA` 在推荐提示词下留空。混合训练实验也能直接使用推荐提示词。

```bash
bash scripts/beacon/sh/46_run_browsecomp_plus.sh
bash scripts/beacon/sh/47_run_hotpotqa.sh
```

Beacon 使用本地模型与 fast tokenizer，通过原生模板定位工具正文的 token 区间，仅压缩这些区间。问题、system、assistant 推理、工具调用和协议边界保留。BM25 与向量模式使用相同区域标记。`SA_GENERATION__NUM_WORKERS` 是本地模型副本数，每张可见 GPU 加载一份模型；不使用 vLLM `serve`。

### 5.1 增量推理与延迟检查

Beacon 评测默认在同一题内复用压缩记忆，46/47、旧工具协议、48/49 和训练数据评测共用此实现，无需修改启动参数或重新训练。每道新题清空复用记录，跨题、跨进程和续测时均不共享记忆。

1. 每轮仍用原协议渲染完整提示词，按压缩前 token 数检查上下文预算；仅向模型传入未缓存的后缀，并把新增工具正文区间转换为后缀内的相对位置。
2. 如果已生成的 token 与重新渲染的历史完全一致，直接接续其状态。否则尝试工具正文压缩完成时的检查点，只重算其后的模板、assistant 内容和新工具结果。工具调用 JSON/XML 格式变化不会迫使模型再次压缩前面的旧文档。
3. 复用要求原始 token 前缀及压缩区间同时一致，且检查点不能切开压缩段。观测遮蔽、历史改写、边界分词变化或压缩标记变化导致校验失败时，自动完整重算。线性循环状态不能按 token 裁短，因此不以任意最长公共前缀回滚。

方法语义保持一致：全注意力层仍只提交工具正文的 Beacon K/V，并拼接到历史 K/V；线性注意力层仍由原有 writer 从 Beacon 激活提交持久状态，原生状态消融与 question memory 设置继续沿用检查点。检查点共享只读全注意力 K/V，单独复制线性循环/卷积状态，避免生成过程污染回退状态；不会复制整段全注意力历史。

解码期间复用按容量增长的静态 RoPE 表，单 token 查询省去恒为可见的因果 mask，命中 EOS、停止串或输出预算后不再执行多余的下一步前向。动态 RoPE 和训练路径保留原计算方式。持久 K/V 仍按原实现保存为 RoPE 前状态，压缩后的重新编号规则不变。

在 `predictions.jsonl` 中检查以下字段：

| 字段 | 含义 |
|---|---|
| `generation_config.beacon_cross_turn_cache` | 是否启用本次跨轮缓存实现 |
| `turn_stats[].input_tokens` | 完整提示词的原始 token 数，仍用于预算对齐 |
| `turn_stats[].cached_input_tokens` | 本轮实际复用的原始输入 token 数；首轮或校验失败时为 0 |
| `turn_stats[].latency_s` | 本轮生成时间，包含新增输入的预填充、压缩和解码 |
| `seconds` | 整题时间，包含工具执行及提示词编码，不包含模型加载 |

immediate 模式本轮未缓存的原始提示词 token 数为 `input_tokens - cached_input_tokens`；delay 还有压缩提交和输出重放，不能用这个差值代表全部前向计算量。旧工具协议仅在启用逐轮统计的评测中输出 `turn_stats`；同时可查看日志中的 `cached_input_tokens`。完整提示词的 CPU 渲染和分词仍会执行，缓存优化减少的是模型重复前向。Beacon 仍使用本地自定义后端，因此延迟不保证等于 vLLM 的 Baseline/Plain。

开发时可用 `ModelGenerator(..., beacon=True, reuse_beacon_cache=False)` 对照完整历史重算；这是 Python 验证接口，正常 SH 入口默认自动复用。对照需固定模型、同题清单、检索器、输出预算和解码参数，并比较实际输出 token 数、工具轮数和逐轮延迟。浮点计算分块变化可能产生微小数值差异，采样轨迹不要求逐 token 相同。回归命令（使用已安装训练依赖的环境）：

```bash
python -m pytest -q tests/test_beacon_generation.py tests/test_beacon_qwen35_linear_memory.py tests/test_beacon_repetition_penalty.py tests/test_beacon_evaluation.py
```

可用无需下载模型的 CPU 微基准对比增量路径与完整重算：

```bash
python tests/benchmark_beacon_generation.py
```

该脚本使用两层、hidden size 32 的 Qwen3.5 混合小模型，单线程执行 12 轮，每轮新增 256 个工具正文 token，采用 intersect/whole、ratio=16，每轮最多输出 4 token；预热后交替测量 5 次并核对输出相同。结果写入 `artifacts/beacon_incremental_benchmark.json`，包含耗时、前向 token 数、压缩次数和环境版本。这项微基准用于检查重复计算消除后的收益；正式 4B 模型的 GPU 延迟仍须按实际题目、工具轮数和输出长度测量。

单 worker 离线评测（包括 42/44/46/47/48/49）默认每 30 秒输出心跳，覆盖模型加载、检索初始化和单题执行。日志包含 `done`、`heartbeat`、当前阶段、阶段耗时 `stage_elapsed` 和累计耗时 `elapsed`；旧工具协议及 official/original 入口还显示当前题号、轮次和生成/工具阶段。原生浏览器入口显示当前题号，暂不细分题内阶段。心跳同步写入 `console.log`，表示进程仍在输出状态，不保证底层计算没有阻塞。每题结束后仍立即输出完成进度；正常结束或异常退出时心跳线程会停止。

首次将 `LIMIT` 设为 1–5；正式运行改 `-1`。默认 `SCORE_AFTER_GENERATION=false` 只生成，可独立安排裁判资源。跨方法请固定相同题集、日期、预算、检索器和观测窗口；压缩配置取自所选权重。

### 5.2 Beacon 子模式：立即压缩与延迟一轮

Beacon 的训练方法与推理子模式分开配置。所有 Beacon 生成入口默认 `SA_GENERATION__BEACON_MODE=immediate`；改成 `delay` 即可使用已有检查点做延迟一轮实验，无需重新训练。该参数不改变训练 forward、loss、Beacon 载体或压缩比例，也不引入未来 query 条件输入、query 评分、TE 或 AM。

| 参数/条件 | 默认值 | 含义与限制 |
|---|---|---|
| `SA_GENERATION__BEACON_MODE` | `immediate` | `immediate`：工具正文在 assistant 生成前压缩；`delay`：本轮新正文先供 assistant 完整生成一次，随后压缩并重放输出。只接受这两个值。 |
| 延迟长度 | 固定一轮 | 一轮指一次模型 completion，结束于停止符、EOS 或 MAX_NEW_TOKENS。不是每篇文档一轮，也不是每个工具调用一轮。同批新增工具结果共同延迟，不提供多轮延迟参数。 |
| `beacon_preserve_native_linear_state` | 检查点配置 | `delay` 必须为 false；true 会保留扫描原文后的原生状态，与本模式的 strict 提交约束冲突，启动时拒绝。 |
| `reuse_beacon_cache` | Python 接口为 true | `delay` 必须开启，用于追踪本题新增区域与匹配检查点。SH 无需额外配置。 |
| `beacon_ratio` | 检查点配置，推荐训练入口为 16 | 仍表示每多少个工具正文 token 对应一个 Beacon；delay 不改变比例。 |
| `OBSERVATION_WINDOW` | BCP 推荐入口为 0 | 控制历史工具观测的文本保留，与压缩时机分开。跨模式对照保持一致；已有原生训练契约仍优先执行。 |

执行流程：

1. 选择与当前提示词匹配的已提交检查点，独立保存读取新正文前的状态。没有可复用状态时，从提示词重建。
2. 在临时分支读取本轮新增正文原文，生成一条 assistant 消息。旧的 token 前缀与区域标记均未改变的正文维持压缩语义；如果因模板重渲染而重算，也不会再次获得原文阅读机会。
3. 丢弃临时分支的全部 KV、线性循环状态和卷积状态。从原检查点重新按现有 Beacon 方法压缩正文，strict writer 仅接收压缩前状态与 Beacon 激活。
4. 在正式压缩状态上 teacher-force 重放刚才的输出，只重算模型状态，不重新采样、不调用工具。最后一个尚未前向的生成 token 与普通增量路径一样，留到下一轮处理。
5. 保存压缩正文边界和生成前缀检查点，然后返回本轮输出，由 Agent 正常执行工具或结束任务。

因此下一轮工具结果进入模型之前，上一批正文已经完成压缩。为统一缓存语义，即使本轮返回最终答案也会完成压缩提交与重放，不专门跳过收尾。没有新增正文时直接走普通增量生成路径。新题清空跟踪；历史正文改变时按当前提示词重新识别新增区域；生成、提交或重放失败时清空本题检查点，异常继续向上报告。

**线性状态边界**：临时 reader 可以扫描原文，最终持久化状态不会直接继承其原生末态。但原文信息仍可经 Beacon 和已生成的 assistant 文本进入正式状态。这不承诺原文从未经过线性层计算，也不承诺 assistant 没有记下原文事实。

**成本与结果解读**：delay 增加一次正文压缩前向与一次输出重放，临时分支还需容纳原文 KV。它用于验证“先完整阅读一次再压缩”的效果，不保证降低峰值显存或延迟。`turn_stats[].latency_s` 包含临时生成、压缩提交和重放；`input_tokens - cached_input_tokens` 只表示本轮未缓存的原始提示词长度，不能在 delay 下当作全部模型前向 token 数。采样只发生在临时生成阶段，重放不消耗采样 RNG。

使用时在同一 Beacon SH 入口中修改：

```bash
export SA_GENERATION__BEACON_MODE=delay
export SA_RUN_NAME=beacon_delay_bcp4b
```

参数覆盖 Beacon 40/42/44、46/47/48/49，以及 tools/84 的 Beacon 模式。CLI 共用 `--beacon-mode delay`；Python 使用 `ModelGenerator(..., beacon=True, beacon_mode='delay')`。直接调用模型还须先用 `BeaconGenerationState.prepare` 登记完整原始 token 与 regions，再把返回的后缀、对应状态和复用标记传入 `beacon_generate`；推荐使用 ModelGenerator 管理这些细节。Plain/Baseline 不支持 delay。

对照实验只改变 BEACON_MODE 与 RUN_NAME，固定检查点、同题清单、检索器、提示词、预算和解码参数，同时比较准确率、工具次数、输出长度、整题耗时与峰值显存。模式写入评测 generation 配置和 generator metadata；续测必须沿用原模式，旧记录缺少该字段时按 immediate 兼容。

实现集中在 `models/beacon_delay.py`；共用生成入口负责分派，`evaluation/beacon_generation.py` 负责新增区域跟踪与检查点。验证：

```bash
python -m pytest -q tests/test_beacon_delay.py tests/test_beacon_generation.py tests/test_beacon_qwen35_linear_memory.py
```

测试覆盖 Qwen3/Qwen3.5、append/intersect、贪心/采样、严格提交状态、多轮复用、历史改写及失败恢复。正式 4B 模型的质量、显存和 GPU 耗时仍需在 Linux 实验环境测量。

### 5.3 Delay 训练与验证损失

训练入口 `10_train_openseeker.sh`、`11_train_research.sh` 新增独立参数：

```bash
export SA_BEACON__BEACON_TRAIN_MODE=delay
export SA_BEACON__BEACON_PRESERVE_NATIVE_LINEAR_STATE=false
```

`beacon_train_mode` 默认 immediate，可选 delay，保存到 train.yaml 的 beacon 配置、模型 config 和 adapter 配套配置。旧检查点缺少该字段时默认为 immediate。启动日志的布局描述打印 train_mode。它控制所有带 labels 的模型前向，包括 Trainer 训练和验证 loss；生成不由这个字段切换，仍需在评测脚本显式设置 `SA_GENERATION__BEACON_MODE`。这样可以比较 immediate→immediate、immediate→delay、delay→immediate、delay→delay 四组训练/推理组合。

训练中的“一轮”使用现有轨迹的 assistant labels 确定：两个工具正文区间之间有 assistant 监督目标，则划分为不同轮次；只有未监督的工具头、文档分隔符或工具边界，则属于同批观测。子文档切分和同轮多调用不会各自多延迟一轮。该规则使用原始 labels，不受 loss_segments 的权重或开启状态影响。自定义数据若把中间 assistant 的 labels 全设为 -100，则无法从现有输入识别该轮，会合并为同批；标准数据集保留 assistant 标签，不存在这个歧义。

对每批正文 D 及其后 assistant 段 A，训练前向执行：

1. 从已经提交的历史状态分出可微 reader，正常读取 D 原文及 A 的真实 token；在此分支计算 A 的 CE，沿用全局 target shift、片段权重和有效目标归一化，不采样新轨迹。
2. 恢复读取 D 前的状态，只从现有 Beacon 表示提交 KV 和 strict writer 状态；原文 reader 的循环/卷积末态不被继承。
3. 重放 A 的真实 token，构建下一轮使用的压缩后状态；这遍不重复计算 CE。后续轮的 CE 可以经这条状态链反传到旧 Beacon 和 writer。

| 损失 | delay 训练的读出位置 |
|---|---|
| 主 CE | 原文分支，仅计算一次；首次检索前的 CE 按普通路径计算 |
| 输出 KL 蒸馏 | 压缩后的重放分支，直接监督压缩状态下的预测；首次检索前按普通路径。沿用原有选点、温度和文档依赖权重，每个选点只读出一次 |
| information 续写 | 正式 Beacon 压缩窗口，沿用原有目标与配置，不在原文分支重复计算 |
| writer readout 蒸馏 | 正式压缩提交时，保持原有 question-memory 条件和权重 |

压缩和重放保留 autograd 图，不使用推理阶段的 no_grad，也不 detach 历史状态。兼容 block/loss checkpoint、CPU activation offload、固定/随机比例；随机比例仍是一条样本只采一次，两个分支一致。没有压缩区域时回到普通前向。delay 要求 enable_beacon=true 且 preserve_native_linear_state=false，非法组合在配置校验时拒绝。

训练只剩最后一个工具轮次时，该轮原文 CE 不会直接训练它自己的 Beacon，因为它的提交发生在这段 CE 之后；它通过后续轮损失、可选压缩后输出 KL 或辅助损失获得监督。因此仅有单轮观测、关闭全部辅助损失的样本，不能仅靠该段 CE 学到自身压缩表示。训练数据应包含多轮轨迹，或按实验目标开启辅助监督。训练成本和激活内存会增加，CPU 小模型验证不等于已验证正式 4B GPU 收益。

实现与推理共同归于 `models/beacon_delay.py`。训练测试验证逐轮原文 CE、严格提交状态、跨轮梯度、checkpoint/offload、批内多正文分组和压缩后 KL：

```bash
python -m pytest -q tests/test_beacon_delay_training.py tests/test_beacon_delay.py tests/test_beacon_output_distillation.py tests/test_beacon_checkpoint_blocks.py
```

## 6. 评分与兼容入口

46/47 均支持三种模式：`EVALUATION_DIR` 为空时生成；同时启用 `SCORE_AFTER_GENERATION=true` 时接着评分；填写同方法同 benchmark 的成功测试根目录时只评分。题集和 limit 自动沿用原测试，结果写入新的 `scores/` 子目录。BrowseComp-Plus 支持 local/openai 裁判；HotpotQA 默认只算官方指标，可额外开启本地语义裁判。详细参数见对应评测文档与 [60 参数](60_parameters.md)。

保留以下入口用于在线任务或复现旧实验。旧协议与推荐原生浏览器协议不同，请分别记录结果，续测时沿用原入口及原配置。

| 用途 | 生成 | 独立评分 |
|---|---|---|
| 在线 BrowseComp | `40_test_browsecomp.sh` | `41_score_browsecomp.sh` |
| 旧 BrowseComp-Plus 工具协议 | `42_test_browsecomp_plus.sh` | `43_score_browsecomp_plus.sh` |
| 旧 HotpotQA 训练提示词 | `44_test_hotpotqa.sh` | `45_score_hotpotqa.sh` |

这些文件均位于 `scripts/beacon/sh/`。在线环境见 [11 摘要服务](11_sglang_summary.md)。旧 43 使用本地裁判目录，旧 45 默认开启本地语义裁判；统一 47 默认关闭语义裁判。评分失败/缺失生成保持在分母内；不完整裁判不能作为完整成绩。续测与中断恢复见 [36](36_browsecomp_plus_resume.md)。

## 7. 归档与排查

实验归档在 `artifacts/experiments/beacon/<dataset>/<run>/`。依次检查根 `job.json` 的状态、`console.log`、模型训练摘要、各测试 `evaluation.json` 和评分指标。

使用 `scripts/tools/sh/81_prediction_report.sh` 检查预测轨迹；将 `METHOD='beacon'` 并填写对应 benchmark 和测试目录。目录规范见 [70 产物规范](70_artifacts.md)。遇到失败保留原记录，修正参数后重新运行，程序不自动覆盖或继续旧训练。
