# 31 Beacon 完整实验指南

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

本轮实际预填充 token 数为 `input_tokens - cached_input_tokens`。旧工具协议仅在启用逐轮统计的评测中输出 `turn_stats`；同时可查看日志中的 `cached_input_tokens`。完整提示词的 CPU 渲染和分词仍会执行，缓存优化减少的是模型重复前向。Beacon 仍使用本地自定义后端，因此延迟不保证等于 vLLM 的 Baseline/Plain。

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
