# 2WikiMultiHopQA（2wikimultihopqa）

采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](../60_parameters.md#get-document)。

公共配置：[环境](../10_environment.md) · [数据处理](../20_data.md) · [训练](../30_training.md) · [测试](../40_evaluation.md) · [参数](../60_parameters.md)。本文件只维护该数据集的来源、划分、入口和特例。

## 1. 数据与评测范围

| 项目 | 设置 |
|---|---|
| 数据源 | FlashRAG 的 `2wikimultihopqa` 子目录，固定问答 commit 与语料配置见 [数据处理](../20_data.md#3-qa-资源与选题) |
| 发布 train / dev / test 数量 | 15,000 / 12,576 / 无公开有答案 test，实际数量以下载/预处理 manifest 为准 |
| 教师收集 | 原 train，先排除全部 dev/test 规范化同题 |
| 独立评测 | dev |
| 语料/索引 | 官方 para_with_hyperlink 段落 / SQLite FTS5 BM25 |
| 轨迹身份 | `2wikimultihopqa-deepseek-trajectories` |
| 指标 | answer-only、答案别名取最佳 EM/F1；不是支持事实/joint 分数 |

本发布使用 15,000 条训练子集，不是原始全量训练集；公开 dev 作为独立评测，不随机并回 train。

## 2. 官方证据资源

默认下载 [2WikiMultiHopQA 官方项目](https://github.com/Alab-NII/2wikimultihop) 提供的 `para_with_hyperlink.zip`（约 1.90 GB 压缩包）。流式读取其中段落 JSONL 的 title 与 sentences；mentions/超链接元数据不进入正文或提示词。全部段落按标题+正文稳定哈希去重，长文按 1024 词固定切分，未使用 QA 的 supporting_facts 或答案筛文档。

资源是官方段落发布，不声明为完整 Wikipedia。问答依然使用 FlashRAG 的 15,000 题 train 子集和原 dev，故本入口报告 answer-only，不能冒充原始全量训练或官方多指标结果。已有归档或解压的原格式 JSONL 可通过 CORPUS_PATH 指定，CORPUS_REVISION 留空。切换共享 wiki18_100w 见 [公共配置](../20_data.md#共享-wiki-与本地资源)。

## 3. 数据处理入口

编辑 `scripts/data/2wikimultihopqa/sh/00_assets.sh`，保持 VERSION=official_v1、CORPUS_SOURCE=official，依次修改 PHASE 为 download-data、download-corpus、prepare、index，每次运行同一个文件。已有兼容索引时用 download-index 替代 index，必须显式配置 INDEX_REPO。

已有本版本 prepared 和兼容 SQLite 索引时，设 PHASE=verify、HF_HUB_OFFLINE=1 校验后继续，无需重新下载/预处理/建索引；已有选题、采集或 verified 可直接从 02、03 或 04 开始。沿用已有 wiki 版本时保持原 VERSION、CORPUS_SOURCE=wiki18_100w 和下游路径。采集/Judge/SFT 与旧 HotpotQA 共用核心实现。

```bash
bash scripts/data/2wikimultihopqa/sh/00_assets.sh
# 索引完成后，先编辑各文件中的模型/服务路径，再按顺序执行
bash scripts/data/2wikimultihopqa/sh/01_questions.sh
bash scripts/data/2wikimultihopqa/sh/02_collect.sh
bash scripts/data/2wikimultihopqa/sh/03_judge.sh
bash scripts/data/2wikimultihopqa/sh/04_prepare_sft.sh
```

| 阶段字段 | 本入口默认值 / 修改方式 |
|---|---|
| BENCHMARK_DIR | `artifacts/benchmarks/2wikimultihopqa/official_v1` |
| 选题 PROFILE | `2wikimultihopqa_official_train_v1`；SELECTION=shuffle、SEED=42、LIMIT=0 全部合格 train |
| 采集 PROFILE | `2wikimultihopqa_official_v1`；QUESTIONS_DIR 填 01 输出，TARGET_COUNT 先用 5，凭据由外部 DEEPSEEK_API_KEY 提供 |
| 裁判 | COLLECTION_DIR 填 02 输出，URLS/MODEL 匹配本地裁判服务；只用完整 verified.jsonl |
| SFT PROFILE | `2wikimultihopqa_official_corpus_read_qwen35_L16384_s42`；INPUTS 填 03 输出，MODELS 与后续训练 MODEL_PATH 一致 |

采集使用 native teacher，搜索固定 top-5/512，默认允许读取索引段全文。覆盖不足的失败或不正确回答不进入合格训练；不保证语料包含每题答案。预算、续收、错误桶和隔离规则统一见 20 与 60。

## 4. 训练与测试入口

```bash
# 先 PLAN_ONLY=true 检查，再按需改 false 正式训练
bash scripts/plain/2wikimultihopqa/sh/00_train.sh
bash scripts/beacon/2wikimultihopqa/sh/00_train.sh
# 各自填模型/训练实验；Plain/Baseline需先以对应脚本 serve PORT 启服务
bash scripts/baseline/2wikimultihopqa/sh/01_evaluate.sh
bash scripts/plain/2wikimultihopqa/sh/01_evaluate.sh
bash scripts/beacon/2wikimultihopqa/sh/01_evaluate.sh
```

Plain/Beacon 的 DATASET_NAME 为 `2wikimultihopqa-deepseek-trajectories`，DATASET_DIR 指向 04 输出。混合训练时也可在 01_evaluate 中填 mixed 实验的 TRAINING_RUN。默认 official-read，可切换为 official，沿用原 dev；测试前核验 train 指纹与完整目标题集，OVERLAP=off 不关闭保护。评分/续测及端口配置见 40。
