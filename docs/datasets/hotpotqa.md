# HotpotQA（hotpotqa）

采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](../60_parameters.md#get-document)。

公共配置：[环境](../10_environment.md) · [数据处理](../20_data.md) · [训练](../30_training.md) · [测试](../40_evaluation.md) · [参数](../60_parameters.md)。本文件只维护该数据集的来源、划分、入口和特例。

## 1. 数据与评测范围

| 项目 | 设置 |
|---|---|
| 数据源 | FlashRAG 的 `hotpotqa` 子目录，固定问答 commit 与语料配置见 [数据处理](../20_data.md#3-qa-资源与选题) |
| 发布 train / dev / test 数量 | 90,447 / 7,405 / 无公开有答案 test，实际数量以下载/预处理 manifest 为准 |
| 教师收集 | 原 train，先排除全部 dev/test 规范化同题 |
| 独立评测 | dev |
| 语料/索引 | 官方 2017 Wikipedia abstracts / SQLite FTS5 BM25 |
| 轨迹身份 | `hotpotqa-deepseek-trajectories` |
| 指标 | answer-only、答案别名取最佳 EM/F1；不是支持事实/joint 分数 |

多跳问答。公开 dev 保留为独立评测，调参使用原 train 内划出的轨迹 validation。

## 2. 官方证据资源

默认下载 [HotpotQA 官方 Wikipedia abstracts](https://hotpotqa.github.io/wiki-readme.html) 中的 `enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2`。这是官方 fullwiki 检索语料；流式读取内层 bz2 JSONL，去掉 HTML，保留标题、正文、句子和来源 URL，跳过空正文。MD5 为 `01edf64cd120ecc03a2745352779514c`，归档后额外保存 SHA256。默认按 1024 词处理长文。

已有资源可在 00_assets 设 CORPUS_PATH 指向该归档、解压后的 bz2/JSONL 文件或目录，CORPUS_REVISION 留空。可选共享 wiki18_100w 的版本切换方法见 [公共数据说明](../20_data.md#共享-wiki-与本地资源)。新旧入口可使用同一官方 abstracts 发布，但问答格式、prepared 身份、评测指标与索引契约仍须各自配套。

## 3. 数据处理入口

编辑 `scripts/data/hotpotqa/sh/00_assets.sh`，保持 VERSION=official_v1、CORPUS_SOURCE=official，依次修改 PHASE 为 download-data、download-corpus、prepare、index，每次运行同一个文件。已有兼容索引时用 download-index 替代 index，必须显式配置 INDEX_REPO。

已有本统一入口 prepared 和兼容 SQLite 索引时，可设 PHASE=verify、HF_HUB_OFFLINE=1 校验后继续，无需重新准备。旧编号流程的 v1 环境与已 Judge 轨迹按[已有 abstracts 实验](#legacy)继续，不迁移到本节的新目录。

```bash
bash scripts/data/hotpotqa/sh/00_assets.sh
# 索引完成后，先编辑各文件中的模型/服务路径，再按顺序执行
bash scripts/data/hotpotqa/sh/01_questions.sh
bash scripts/data/hotpotqa/sh/02_collect.sh
bash scripts/data/hotpotqa/sh/03_judge.sh
bash scripts/data/hotpotqa/sh/04_prepare_sft.sh
```

| 阶段字段 | 本入口默认值 / 修改方式 |
|---|---|
| BENCHMARK_DIR | `artifacts/benchmarks/hotpotqa/official_v1` |
| 选题 PROFILE | `hotpotqa_official_train_v1`；SELECTION=shuffle、SEED=42、LIMIT=0 全部合格 train |
| 采集 PROFILE | `hotpotqa_official_v1`；QUESTIONS_DIR 填 01 输出，TARGET_COUNT 先用 5，凭据由外部 DEEPSEEK_API_KEY 提供 |
| 裁判 | COLLECTION_DIR 填 02 输出，URLS/MODEL 匹配本地裁判服务；只用完整 verified.jsonl |
| SFT PROFILE | `hotpotqa_official_corpus_read_qwen35_L16384_s42`；INPUTS 填 03 输出，MODELS 与后续训练 MODEL_PATH 一致 |

采集使用 native teacher，搜索固定 top-5/512，默认允许读取索引段全文。覆盖不足的失败或不正确回答不进入合格训练；不保证语料包含每题答案。预算、续收、错误桶和隔离规则统一见 20 与 60。

## 4. 训练与测试入口

```bash
# 先 PLAN_ONLY=true 检查，再按需改 false 正式训练
bash scripts/plain/hotpotqa/sh/00_train.sh
bash scripts/beacon/hotpotqa/sh/00_train.sh
# 各自填模型/训练实验；Plain/Baseline需先以对应脚本 serve PORT 启服务
bash scripts/baseline/hotpotqa/sh/01_evaluate.sh
bash scripts/plain/hotpotqa/sh/01_evaluate.sh
bash scripts/beacon/hotpotqa/sh/01_evaluate.sh
```

Plain/Beacon 的 DATASET_NAME 为 `hotpotqa-deepseek-trajectories`，DATASET_DIR 指向 04 输出。混合训练时也可在 01_evaluate 中填 mixed 实验的 TRAINING_RUN。默认 official-read，可切换为 official，沿用原 dev；测试前核验 train 指纹与完整目标题集，OVERLAP=off 不关闭保护。评分/续测及端口配置见 40。

<a id="legacy"></a>

## 5. 已有 abstracts 实验

旧流程保留在 `scripts/data/sh/`，与本文件的新统一入口分开：

| 阶段 | 旧入口 |
|---|---|
| fullwiki dev、独立 Wikipedia abstracts、SQLite | `32_prepare_hotpotqa.sh`，PHASE=download→prepare→index，VERSION 默认 v1 |
| 原始 HotpotQA train 下载/选题 | `42_prepare_hotpotqa_deepseek.sh`，PHASE=download→prepare；来源 hotpotqa/hotpot_qa |
| 采集/裁判/SFT | `43_collect_hotpotqa_deepseek.sh` → `44_judge_hotpotqa_deepseek.sh` → `45_prepare_hotpotqa_deepseek_sft.sh` |
| 三方法测试 | `scripts/<method>/sh/47_run_hotpotqa.sh`，共享 benchmark 提示词，官方 HotpotQA 评分 |

42 的 COVERAGE_POLICY=complete 只保留支持句在 abstracts 中全部核验的 train 题，all 保留并标记未确认覆盖；PROTECTED_QUESTIONS 补充其他题集。43 默认使用 native/official-read，来源仍是 hotpotqa-deepseek-trajectories，选题/采集/SFT 的旧 PROFILE 不带 flashrag。

已有 43 采集且 44 Judge 完成时，直接将完整检验目录的 verified.jsonl 填入 45 的 INPUTS，MODELS 填实际训练 tokenizer，使用未存在的 SFT PROFILE 即可继续。无需重跑 32/42/43/44，也无需迁移到新 official_v1。统一入口 03_judge/04_prepare_sft 与旧 44/45 共用核心实现；若使用它们，显式把 COLLECTION_DIR/INPUTS 改为旧产物路径，不能沿用其默认的新采集路径。

NQ 等数据集沿用同样的采集→Judge→SFT 阶段；NQ 默认复用已处理的 wiki18_100w，资源阶段只做 verify。来源题格式与覆盖规则仍按各数据集保留，见[已有产物复用](../20_data.md#沿用旧-hotpotqa-的阶段与已有产物)。

旧 47 使用答案、支持事实和 joint 指标，可按脚本开启本地语义裁判；不能与新统一入口的 answer-only 分数直接等同。原题、语料、索引必须成套，禁止将新旧 prepared/index 交叉填写。两套语料版本、PROFILE 和指标在报告中明确区分。
