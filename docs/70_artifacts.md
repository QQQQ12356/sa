# 70 产物目录、命名与归档规范

多数据集产物按 `benchmarks/<dataset>/<VERSION>`、`datasets/<source>/{questions,collections,prepared}` 和方法训练实验分类；prepared manifest 的 isolation 冻结完整 held-out 题哈希，mixed manifest 合并保护集合与父版本指纹。完整目录树见 [多数据集产物审计](datasets/README.md#5-隔离和产物审计)。

MuSiQue 的固定语料与索引位于 `artifacts/benchmarks/musique/<version>/`；训练题、采集状态、判分和 SFT 独立位于 `artifacts/datasets/musique-deepseek-trajectories/`。benchmark prepared/questions 为 dev/test 排除列表，dataset questions 为 train 教师题。完整目录与恢复规则见 [28 产物](28_musique_deepseek.md#7-产物恢复与验证)。

HotpotQA 教师数据独立存于 `artifacts/datasets/hotpotqa-deepseek-trajectories/`，分为 raw、questions、collections/official-read、prepared 和 jobs；语料仍由 BENCHMARK_DIR 引用。完整目录、身份与恢复说明见 [27 产物](27_hotpotqa_deepseek.md#6-产物与恢复)。

40 新增 prepared/error_buckets.json，manifest.error_sampling 保存抽样与监督契约，measurements/rejected 保存各行错误计数、split 和拒绝理由；采集及检验行新增冻结 error_history。88 的 reports/<run>/error_buckets.json、error_buckets.csv 汇总数据/prepare/模型评分。新评测 overlap.json 保存 mode、训练原题与模糊重合题，summary.metrics.json.training_overlap 保存分组结果。字段和分母口径集中见 [26](26_trajectory_quality.md#6-产物与验证)。

BrowseComp-Plus 同轮多调用的协议、计数、停止条件和兼容策略统一见 [24 工具调用](24_browsecomp_tool_calls.md)。所有方法默认支持，无需单独开关。

当前采集范围记录在 `collection.json.question_selection`：限定时保存选题策略、MAX_QUESTIONS 和题目哈希列表，全部题目时为 null（旧库缺字段同义）。jobs 和 summary.json 记录可用题数、所选题数和上限；progress.json 与 summary.json 的 unique_questions_this_run 记录本次不同题目数，重试不重复计数。同一 PROFILE 可调整范围，state.sqlite 增量加入所选题目并保留范围外历史，范围变化写入 identity_history。summary.json.completed 为当前范围内可复用数，completed_total 为全库可复用数；trajectories.jsonl/failures.jsonl 保留全库导出。规则见 [22 限定问题数](22_trajectory_collection.md#限定参与采集的问题数)。

36/37 默认采用原生教师 → 当前文本协议学生：TEACHER_PROTOCOL=native，将 schema 放入 API tools，保存原始调用与本地执行记录，再统一转换为原有 official 学生文本。使用新 PROFILE=flash_native_tools_v3，MAX_RECOVERABLE_TOOL_ERRORS 必须为 0；旧文本采集需显式设 text 并恢复旧 PROFILE。完整参数、提示词、转换、归档和兼容操作集中见 [23 official 教师](23_official_teacher.md)。

41 的默认目录为 `collections/qwen-native/flash_browser_tools/`；归档保存 baseline 基础 system、提示词日期、浏览器 schema、实际 API tools、上下文策略、检索配置和高亮资源指纹。`api_messages` 保留 DeepSeek 原生调用历史，`messages` 为 `qwen-native-browser-v1` 结构化轨迹。prepared manifest 另存 native_system、native_encoding、native_environment，Plain/Beacon 训练和 46 据此核对模板及环境。旧 v3 API 记录可转换，但旧文本 prepared 须重建为新版本；默认新名称为 `qwen_native_v1_flash_qwen35_L16384_s42`。完整字段见 [22 采集手册](22_trajectory_collection.md)。

教师采集使用独立来源 `artifacts/datasets/browsecomp-plus-deepseek-trajectories/`：`collections/<mode>/<profile>/` 保存可恢复状态，每次检验位于其 `judgments/<run>/`，训练数据位于 `prepared/<profile>/`。训练仍按 `artifacts/experiments/<method>/browsecomp-plus-deepseek-trajectories/<run>/` 隔离。文件内容及恢复规则集中见 [22 核心产物](22_trajectory_collection.md#7-核心产物与检查)。

全部六种采集模式均在 collection.json、identity_history.json 和 jobs/*/job.json 中归档检索器、向量索引路径、embedding 模型路径、查询设备和校验开关；index 保存实际索引及模型来源，逐题 collection_revision 对应生成配置。旧 BM25 记录缺少顶层字段时按 index 元数据或旧 BM25 默认值兼容。

采集续收允许代码与生成配置更新，state.sqlite 保留旧尝试和正确性状态；已正确题不重复采集。来源、模式、system、题集/语料以及检索器和索引来源仍须一致。切换 BM25/向量或替换索引来源须新 PROFILE，不应删除原数据库或覆盖原索引以规避检查。详见 [22 续收规则](22_trajectory_collection.md#4-去重恢复与并行)。

失败记账保存在 `state.sqlite.collection_outcomes`，汇总视图为 `collection_failure_counts`；每条新结果的 `collection_attempt` 标识整题尝试，39 的判分文件保留该编号。原始轨迹和历史尝试继续保留，首次旧库升级前产生 `state.sqlite.before-failure-history-v1.bak`。调度策略写入 `collection.json.candidate_order` 和配置历史，采集根目录 `summary.json.failure_history` 保存全库累计计数。

每次采集的 `jobs/<run>/queue_summary.json`、`candidates.jsonl`、`questions.jsonl` 是启动时的队列快照；87 工具的同类报告保存在 `reports/queue_<run>/`，另含操作 job、日志和脚本。默认内存预览不改原库，落库迁移也不重写轨迹 JSONL；正常续收再重建导出。字段、迁移边界及 496 题示例统一见 [25 调度与迁移](25_collection_scheduling.md)。

`80_dataset_report.sh` 的 HTML 统一保存在输入目录或 JSONL 父目录的 `reports/<run>/dataset.html`，同目录归档报告脚本、参数和日志，不改写数据文件；用法见 [22 HTML 轨迹报告](22_trajectory_collection.md#8-html-轨迹报告)。

89 旧轨迹兼容工具在输入目录旁生成新 PROFILE，保存 legacy_zero.json（原/新 SHA256、原因及每文件处理数量）和 legacy_error_assumption 行级标记；prepared 保留划分并重算可恢复的统计，旧摘要另存 original_error_buckets.json。89 不复制或修改采集数据库；采集输入仅生成供 39 使用的快照。操作及人工假设与真实计数的区别见 [26](26_trajectory_quality.md#221-89将旧-unknown-历史计数显式按-0-兼容)。

Beacon 推理子模式记录在评测 `generation.beacon_mode` 和生成器元数据 `beacon_mode` 中，取值 immediate/delay；模型的 `beacon_config` 继续描述原有压缩表示。旧评测缺少该字段按 immediate 解释，续测不允许切换模式。delay 的输出轨迹来自原文临时分支，缓存检查点来自严格压缩后的重放分支；临时 KV/线性状态不归档、不跨题保留。逐轮耗时包含原文生成、压缩提交与输出重放，缓存 token 计数不包括额外重算。机制与参数统一见 [31 §5.2](31_beacon.md#52-beacon-子模式立即压缩与延迟一轮)。

## 1. 总体规则

Beacon 训练子模式保存为 train.yaml 中的 `beacon.beacon_train_mode` 及模型/adapter 配置中的 `beacon_train_mode`，默认 immediate，延迟训练为 delay；训练摘要也记录此值。它与评测 `generation.beacon_mode` 独立，比较结果时同时核对训练与生成模式。训练/验证 loss 的 delay 执行语义见 [31 §5.3](31_beacon.md#53-delay-训练与验证损失)。

所有新产物位于项目根目录 `artifacts/`，被版本控制忽略。相对路径以项目根解析；Linux 本地模型和已有数据可用绝对路径作为输入。原始外部输入只读取。

实验标签采用英文字母、数字、下划线和连字符。程序为每次操作追加 UTC 时间和随机后缀，如 `qwen35_L16384_s42_20261106T083000123456Z_a1b2c3`。固定数据版本名由操作者明确填写；禁止覆盖已生成 prepared 数据或索引。

## 2. 标准目录

```text
artifacts/
├── environments/train/                   独立 Linux Python 环境和实际依赖清单
├── cache/                                Hub、Torch、XDG 缓存
├── reports/benchmarks/<导出记录>/          benchmark_scores.xlsx、export_manifest.json 及操作归档
├── models/<model_name>/<commit>/          模型快照、下载清单和文件摘要
│   └── download_manifest.json
├── models/jobs/<下载记录>/                 模型下载操作的日志和来源
├── datasets/
│   ├── openseeker/
│   │   ├── raw/<polar或zephyr>/<commit>/  原文件、exports/、下载清单
│   │   ├── prepared/<profile>/            规范化数据或派生筛选版本
│   │   │   └── reports/<报告记录>/         HTML 和报告操作清单
│   │   └── jobs/<数据操作记录>/            下载/处理/筛选的配置与日志
│   └── research/
│       ├── raw/research/<commit>/
│       ├── prepared/<profile>/
│       └── jobs/<数据操作记录>/
├── benchmarks/<benchmark>/<version>/
│   ├── jobs/<准备阶段记录>/                download / prepare / index 操作日志
│   ├── vendor/OpenSeeker/                 仅 BrowseComp：固定版本在线工具
│   ├── questions.jsonl                    仅 BrowseComp：解密题目
│   ├── questions.manifest.json            仅 BrowseComp：来源与摘要
│   ├── raw/                               离线题目与独立全量语料
│   ├── official/                          离线固定版本官方评测资产
│   ├── assets.json                        离线版本和来源清单
│   ├── prepared/                          离线规范化题目/语料与清单
│   └── index.sqlite                       离线持久化 BM25 索引
└── experiments/
    ├── plain/<dataset_name>/<run>/
    ├── beacon/<dataset_name>/<run>/
    └── baseline/untrained/
```

Plain/Beacon 的训练实验内部结构：

```text
<run>/
├── job.json                              操作身份、完成/失败状态、代码摘要、环境白名单
├── source_launcher.sh                    操作者实际编辑的 SH 参数与环境副本
├── source_script.py                      同名 PY 执行适配器副本
├── console.log                           标准输出和错误日志
├── experiment.json                       方法、数据身份、模型、manifest、数据指纹
├── train.yaml                            最终训练配置
├── launch.json                           内部分布式进程参数，用户无需修改
├── models/model/
│   ├── resolved_config.json              trainer 实际解析配置
│   ├── train_summary.json                最终模型和适配器路径
│   ├── final*/                           完整模型、适配器及合并产物
│   └── checkpoint-*/ ...                 trainer 约定的周期保存与指标
└── evaluation/<benchmark>/<evaluation>/
    ├── job.json
    ├── source_script.py
    ├── console.log
    ├── evaluation.json                   测试身份、检查点来源、预测路径及摘要
    ├── results/
    │   ├── manifest.json                 题目、选择范围、模型、工具及代码来源
    │   ├── predictions.jsonl             离线两项预测
    │   └── result_tool<N>.jsonl           在线 BrowseComp 预测
    ├── reports/<报告记录>/                预测 HTML 和报告清单
    └── scores/<score>/
        ├── job.json
        ├── source_script.py
        ├── console.log
        └── results/                      官方指标、EM/F1、裁判逐题记录与 summary.metrics.json
```

Baseline 使用同样的 `evaluation/<benchmark>/...` 结构，直接位于 `baseline/untrained/` 下，没有训练层或模型复制。

## 3. 身份和来源校验

| 阶段 | 校验内容 | 防止的问题 |
|---|---|---|
| 预处理 | 原文件摘要、tokenizer 指纹、编码协议、来源和长度 | 同名数据内容不一致 |
| 训练 | 数据身份、协议、tokenizer 名称、长度上限、划分存在与训练非空 | 清单来源与训练配置不一致、静默截断 |
| 方法测试 | 方法与数据身份匹配，训练提示词数据摘要。默认最终模型要求训练成功；周期模式校验检查点属于指定正式训练实验且模型权重文件齐全。 | 误用计划目录、跨实验检查点或缺失权重 |
| 基座测试 | baseline 无 TRAINING_RUN，原始 Qwen3.5 配置且无 Beacon/adapter | 基座与训练后模型混淆 |
| 离线测试 | 题目/语料摘要，索引来源、标题权重和完整性 | 检索资产与题目版本不符 |
| 评分 | 测试完成、方法/benchmark 匹配、预测和测试 manifest 摘要不变、题目版本与 LIMIT 相同 | 给错方法评分、修改预测后复用旧身份 |

测试记录保存模型路径，不复制完整权重。保留模型和训练数据原位置；如跨服务器迁移导致绝对路径失效，应从准备和训练阶段创建新的可追溯记录。当前不提供自动重写历史清单工具。

## 4. 状态与重试

`job.json` 的 `status` 为 `running`、`complete` 或 `failed`；操作类型另区分 `plan` 与 `train`。正常异常会写入 failed 并保留错误类型、日志和结束时间；操作系统强制终止可能保留 running，需结合日志判断，不能当作成功。

- 训练计划不产生模型；设置 SA_PLAN_ONLY=false 后重新执行创建正式训练记录。
- 训练和测试失败后不自动续写旧目录；修正参数，重新运行生成新的记录。
- 原始下载以固定 commit 归档，可以重试；预处理/索引部分失败时保留原文件与日志，选择新版本重建。
- 评分可针对同一次成功测试重复执行，每次使用新 score 目录。裁判错误未消除时结果不完整。
- 不使用“最新目录”或模糊模型扫描；目录由使用者从上一步输出明确复制。

## 5. 存储管理

可清理与实验无关的下载缓存，但不能删除正在使用的模型、父 prepared 数据、原始公开划分输入或 benchmark 版本。代码仓库只保留源码、配置和编号文档；大文件不提交。归档对外分享时应同时保留指标、来源清单、脚本副本和日志，并自行检查服务返回内容中的敏感数据。

## 6. Excel 汇总报告

运行 `scripts/tools/sh/82_benchmark_excel.sh`，在 `artifacts/reports/benchmarks/<导出记录>/` 创建 `benchmark_scores.xlsx`、`export_manifest.json` 和标准 job/脚本/日志归档。清单记录纳入与跳过的摘要、逐题源文件 SHA256、工作簿 SHA256、各表行数及文本截断/清理数量。默认只纳入完成的评分，不重新执行评分和预测来源校验。汇总范围、完整参数及字段说明见 [82 Excel 导出](82_benchmark_excel.md)。


Baseline 的 official/original 及 read 对照继续使用 baseline/untrained/evaluation/browsecomp-plus 下的独立时间戳目录，协议和读取能力记入 evaluation.json；不写入 Plain/Beacon 的训练目录。入口说明见 [32](32_browsecomp_plus_vllm.md#6-baseline-独立协议测试)。


固定同题清单默认导出到 `artifacts/evaluation_sets/browsecomp-plus/<对照名称>/selection.json`，不可覆盖；每个使用它的评测根目录另存 `question_selection.json` 快照，SHA256 写入 evaluation.json 和 results/manifest.json。清单不包含模型或答案，归档与生命周期见 [32 第 7 节](32_browsecomp_plus_vllm.md#7-从-plain-导出固定题目清单对齐-baseline)。
