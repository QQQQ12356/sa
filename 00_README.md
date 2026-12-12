# SearchAgent 实验手册

多数据集核心入口现统一为 `scripts/data/<dataset>/sh/00_assets.sh → 01_questions.sh → 02_collect.sh → 03_judge.sh → 04_prepare_sft.sh`，支持 **HotpotQA、NQ、TriviaQA、2WikiMultiHopQA 和原 MuSiQue**；各方法使用 `scripts/{plain,beacon,baseline}/<dataset>/`。新流程固定与 MuSiQue 相同的 official-read 提示词，保护原始 dev/test，支持比例为 0 的跨数据集混合训练和独立评测。优先阅读 [多数据集核心手册](docs/datasets/README.md) · [详细参数](docs/datasets/parameters.md) · [混合训练](docs/datasets/mixing.md)。NQ/TriviaQA 评测独立 test，HotpotQA/2Wiki 使用公开 dev；新检索环境统一报告 answer-only EM/F1。

以下编号入口继续保留用于已有实验复现。新实验推荐使用按数据集分类的目录，旧 HotpotQA abstracts 与新 Wikipedia passages 的语料和评分口径见核心手册。

MuSiQue 教师轨迹使用与 HotpotQA 同级的 **46 资源下载/预处理/索引 → 47 训练题选择 → 48 DeepSeek 采集 → 49 本地判分 → 50 SFT 筛选**，默认 3/4-hop；来源为 `musique-deepseek-trajectories`。完整操作和全部参数集中在 [28 MuSiQue 核心手册](docs/28_musique_deepseek.md)。首次本地构建 SQLite 索引；已有兼容快照可显式下载，不能当作官方预建索引。

HotpotQA 训练轨迹使用独立的 **42 → 43 → 44 → 45** 入口：复用现有 abstracts/SQLite BM25，DeepSeek 原生教师执行 search/get_document，输出 official-read SFT 数据。完整操作、参数和证据覆盖说明集中在 [27 HotpotQA DeepSeek](docs/27_hotpotqa_deepseek.md)。数据身份为 `hotpotqa-deepseek-trajectories`；不依赖 Search-R1，原 HotpotQA 47 测试继续保留。

采集文档导航：[22 全模式采集与校验](docs/22_trajectory_collection.md) · [23 official 原生教师与文本学生](docs/23_official_teacher.md) · [25 续收调度与旧库迁移](docs/25_collection_scheduling.md) · [26 质量筛选与拟合](docs/26_trajectory_quality.md) · [35 检索索引](docs/35_browsecomp_plus_dense.md)。36/37 默认原生教师采集，保留现有学生文本协议，旧采集可选择 text 续收。

在 Linux/cu126 环境中进行训练和正式评测；Windows 可编辑代码并运行不依赖 CUDA 的测试。先完成环境与共享数据准备，再修改对应 Bash 入口中的参数。

| 方法 | 训练/模型来源 | BrowseComp-Plus | HotpotQA |
|---|---|---|---|
| Baseline | 原始本地 Qwen3.5-4B | `scripts/baseline/sh/46_run_browsecomp_plus.sh` | `scripts/baseline/sh/47_run_hotpotqa.sh` |
| Plain | [Plain 训练](docs/30_plain.md)实验及可选检查点 | `scripts/plain/sh/46_run_browsecomp_plus.sh` | `scripts/plain/sh/47_run_hotpotqa.sh` |
| Beacon | [Beacon 训练](docs/31_beacon.md)实验及可选检查点 | `scripts/beacon/sh/46_run_browsecomp_plus.sh` | `scripts/beacon/sh/47_run_hotpotqa.sh` |

三种方法的推荐评测入口共享题集、提示词、工具和默认预算。BrowseComp-Plus 支持官方 Lucene BM25 与 Qwen3-Embedding-8B；HotpotQA 使用 SQLite BM25。Baseline/Plain 由本机 vLLM 推理，Beacon 在 cu126 环境中本地加载压缩模型。Beacon 的压缩配置从训练检查点读取。完整步骤分别见 [BrowseComp-Plus](docs/32_browsecomp_plus_vllm.md) 和 [HotpotQA](docs/37_hotpotqa_vllm.md)。

Beacon 评测默认题内增量复用压缩记忆，避免每轮重新压缩旧工具正文；复用校验、自动回退与延迟检查见 [Beacon 增量推理](docs/31_beacon.md#51-增量推理与延迟检查)。

Beacon 支持 `immediate`（默认立即压缩）与 `delay`（新增工具正文先供 assistant 生成一轮，再压缩并重放）两个推理子模式。编辑 Beacon 测试脚本的 `SA_GENERATION__BEACON_MODE`，无需重新训练。delay 不使用未来 query 引导，要求 strict 线性状态提交，并增加重建开销。机制、参数限制和实验口径集中见 [31 子模式说明](docs/31_beacon.md#52-beacon-子模式立即压缩与延迟一轮)；参数索引见 [60](docs/60_parameters.md)，结果归档见 [70](docs/70_artifacts.md)。

Plain/Beacon 的 BrowseComp-Plus 浏览器实验使用 46，官方任务对齐实验使用 48，原始 SFT 协议实验使用 49；入口固定协议。BrowseComp-Plus SFT 主/辅助分片分别处理，见 [数据接入](docs/21_browsecomp_sft.md#主分片的官方任务对齐)。Baseline 对应增加 48 official、49 original、50 official-read、51 original-read 独立入口；配置与检查见 [32](docs/32_browsecomp_plus_vllm.md#6-baseline-独立协议测试)。

Plain 与 baseline 的同题对照：用 `scripts/tools/sh/86_question_selection.sh` 导出实际选题清单，再在方法脚本设置 `SA_GENERATION__QUESTION_SELECTION`、`LIMIT=-1`。步骤见 [32 固定同题对照](docs/32_browsecomp_plus_vllm.md#7-从-plain-导出固定题目清单对齐-baseline)。

DeepSeek 采集 qwen-native BCP 轨迹：编辑 `scripts/data/sh/41_collect_browsecomp_plus_browser.sh`，通过外部环境传入 `DEEPSEEK_API_KEY`，执行 41 → 39 本地检验 → 40 计长划分。41 共用 baseline 46 的基础提示词与 NativeBrowser，使用原生工具调用并保留稳定请求前缀以复用缓存；默认目录为 `collections/qwen-native/flash_browser_tools`。首次用 1–5 题检查工具观测及缓存统计；旧文本采集版本须保留并使用新 PROFILE。详细步骤见 [22 采集手册](docs/22_trajectory_collection.md)。

轨迹续收默认按“累计采集失败 + 答案判错次数”升序选题，新题优先，同次数按入队顺序。已有正确轨迹继续复用；旧库自动备份并增量迁移。已有 496 题等历史采集可先运行 `scripts/tools/sh/87_collection_queue.sh` 在内存副本中预览迁移与候选顺序，再沿用原 PROFILE 续收；步骤、参数和历史计数边界见 [25 调度与迁移](docs/25_collection_scheduling.md)。

训练使用新的 `qwen-native-browser-v1` 结构化数据版本：40、Plain/Beacon 训练和 46 共用 Qwen 模板、逐轮 token 前缀检查及长观测策略。已有原生 v3 API 历史可转换，旧文本 prepared 需要重新计长。新协议训练后的 46 自动继承空的提示词日期，并拒绝不匹配的检索、预算或 tokenizer 配置；Baseline 对照需手动采用相同设置。

34–38、41 六种教师轨迹采集入口均可选择 `bm25` 或 `qwen3-embedding-8b`，默认 BM25；向量模式填写本地模型和索引路径，切换检索器须新 PROFILE。参数与续收步骤统一见 [22 采集手册](docs/22_trajectory_collection.md#33-全部模式选择-bm25-或-qwen3-embedding-8b)，资产准备见 [35 检索手册](docs/35_browsecomp_plus_dense.md)。36/37 默认原生教师调用、文本学生，MAX_RECOVERABLE_TOOL_ERRORS=0；旧文本恢复仅在 TEACHER_PROTOCOL=text 下可用，详见 [23 official 教师](docs/23_official_teacher.md)。

BrowseComp-Plus 的所有评测与轨迹收集路径均允许同轮多个工具调用，按顺序执行并在全部结果返回后继续。无需新增开关；TOOL_COUNT 按调用对象计数。协议、参数、旧归档兼容及回归检查集中见 [24 工具调用](docs/24_browsecomp_tool_calls.md)。

轨迹质量与拟合诊断：40 支持 ERROR_METRIC、ERROR_KEEP_RATIOS、ERROR_SAMPLE_SPLITS、SAMPLE_SEED 和 RECOVERY_POLICY；默认沿用原质量规则。评测可用 OVERLAP=train 检查训练原题、filter 排除重合题、off 查看全部及分组分数。新增 `scripts/tools/sh/88_trajectory_bucket_report.sh` 输出各错误桶的数据量、保留量和已有模型评分 JSON/CSV。参数、配方与结果口径统一见 [26 质量筛选与拟合](docs/26_trajectory_quality.md)。

旧轨迹缺少历史计数而被归入 unknown 时，可显式运行 `scripts/tools/sh/89_assume_legacy_error_zero.sh`，在新副本中将三项未知历史计数按 0 兼容，并保留假设标记、文件指纹和原划分。不会修改原数据或自动影响未来采集。参数及三种输入阶段的后续操作见 [26 旧轨迹兼容](docs/26_trajectory_quality.md#221-89将旧-unknown-历史计数显式按-0-兼容)。

## 文档导航

Beacon 训练也支持 delay：在 `scripts/beacon/sh/10_train_openseeker.sh` 或 `11_train_research.sh` 设置 `SA_BEACON__BEACON_TRAIN_MODE=delay`，使用 strict writer。训练/验证 loss 与生成评测分别配置；生成时仍设置 `SA_GENERATION__BEACON_MODE=delay`。原文 CE、可微压缩提交、无重复 CE 的重放、压缩后 KL 和梯度语义详见 [31 Delay 训练](docs/31_beacon.md#53-delay-训练与验证损失)。

按用途保留以下核心文档，参数含义以参数手册与对应专题为准；每份 Bash 脚本列出该入口的实际默认值。

| 分类 | 核心文档 | 阅读目的 |
|---|---|---|
| 安装 | [10 环境](docs/10_environment.md) | cu126、Java、独立 vLLM 环境及依赖 |
| 多数据集 | [统一流程](docs/datasets/README.md) · [数据集参数](docs/datasets/parameters.md) · [混合训练](docs/datasets/mixing.md) | 四套新 QA 与 MuSiQue、训练/评测隔离、零权重配方 |
| 数据 | [20 数据准备](docs/20_data.md) · [21 BrowseComp-Plus SFT](docs/21_browsecomp_sft.md) · [35 检索索引](docs/35_browsecomp_plus_dense.md) | 模型、训练集、题集、BM25 和向量索引 |
| HotpotQA 教师 | [27 HotpotQA DeepSeek](docs/27_hotpotqa_deepseek.md) | 42–45 独立全流程、参数、覆盖核查与 official-read 训练 |
| 教师轨迹 | [22 DeepSeek 采集与本地校验](docs/22_trajectory_collection.md) · [23 official 教师](docs/23_official_teacher.md) · [24 工具调用](docs/24_browsecomp_tool_calls.md) · [25 调度与迁移](docs/25_collection_scheduling.md) · [26 质量筛选与拟合](docs/26_trajectory_quality.md) | 六种模式；41 采集 search/open/find 浏览器轨迹，39 检验，40 准备训练数据；含参数、续收、报告及评测隔离 |
| 训练 | [30 Plain](docs/30_plain.md) · [31 Beacon](docs/31_beacon.md) | 训练计划、配置和压缩参数 |
| 评测 | [32 BrowseComp-Plus](docs/32_browsecomp_plus_vllm.md) · [37 HotpotQA](docs/37_hotpotqa_vllm.md) | 三方法的生成、评分与公平对照 |
| 评测维护 | [33 检查点](docs/33_checkpoint_evaluation.md) · [34 训练轨迹评测](docs/34_training_data_evaluation.md) · [36 续测与恢复](docs/36_browsecomp_plus_resume.md) | 周期权重、训练诊断和扩充题数 |
| 参数与结果 | [60 参数](docs/60_parameters.md) · [70 产物](docs/70_artifacts.md) · [82 Excel 导出](docs/82_benchmark_excel.md) | 参数类型/含义、实验归档和结果汇总 |
| 在线 BrowseComp | [31 在线入口](docs/31_beacon.md#5-配置测试) · [11 摘要服务](docs/11_sglang_summary.md) | 仅在线搜索与页面摘要实验需要 |

## 代码与验证

- `scripts/<方法>/<dataset>/{sh,py}`：按数据集分类的新入口；原 `scripts/<方法>/{sh,py}` 保留用于已有实验。编辑 SH，PY 负责类型解析与调用。
- `search_comp/experiments/`：共享配置、模型来源、评测调度与归档。
- `search_comp/evaluation/`：模型生成、工具协议、答案解析与续测。
- `search_comp/offline/`：语料、检索器、浏览器和评分。
- `search_comp/workflows/`：准备、运行、评分与报告的实现。
- `tests/`：配置契约、工具流程、检索和模型测试。新产物统一位于 `artifacts/`。

正式依赖环境中执行 `python -m pytest -q`。只检查本次评测对齐可执行：

```bash
python -m pytest -q tests/test_beacon_evaluation.py tests/test_experiment_contracts.py tests/test_shell_config.py
```

这些测试使用模拟模型和检索器核对路由、预算与结果；需要 `json5`，不需要下载权重或索引。真实模型、Java/Lucene、FAISS 和多 GPU 验证须在 Linux 实验环境执行。
