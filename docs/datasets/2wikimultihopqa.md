# 2WikiMultiHopQA（2wikimultihopqa）

公共配置：[环境](../10_environment.md) · [数据处理](../20_data.md) · [训练](../30_training.md) · [测试](../40_evaluation.md) · [参数](../60_parameters.md)。本文件只维护该数据集的来源、划分、入口和特例。

## 1. 数据与评测范围

| 项目 | 设置 |
|---|---|
| 数据源 | FlashRAG 的 `2wikimultihopqa` 子目录，固定 commit 与共享语料见 [数据处理](../20_data.md#3-qa-资源与选题) |
| 发布 train / dev / test 数量 | 15,000 / 12,576 / 无公开有答案 test，实际数量以下载/预处理 manifest 为准 |
| 教师收集 | 原 train，先排除全部 dev/test 规范化同题 |
| 独立评测 | dev |
| 语料/索引 | wiki18_100w passages / SQLite FTS5 BM25 |
| 轨迹身份 | `2wikimultihopqa-deepseek-trajectories` |
| 指标 | answer-only、答案别名取最佳 EM/F1；不是支持事实/joint 分数 |

本发布使用 15,000 条训练子集，不是原始全量训练集；公开 dev 作为独立评测，不随机并回 train。

## 2. 数据处理入口

编辑 `scripts/data/2wikimultihopqa/sh/00_assets.sh`，保持 VERSION=flashrag_v1，依次修改 PHASE 为 download-data、download-corpus、prepare、index，每次运行同一个文件。已有兼容索引时用 download-index 替代 index，必须显式配置 INDEX_REPO。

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
| BENCHMARK_DIR | `artifacts/benchmarks/2wikimultihopqa/flashrag_v1` |
| 选题 PROFILE | `2wikimultihopqa_flashrag_train_v1`；SELECTION=shuffle、SEED=42、LIMIT=0 全部合格 train |
| 采集 PROFILE | `2wikimultihopqa_flashrag_v1`；QUESTIONS_DIR 填 01 输出，TARGET_COUNT 先用 5，凭据由外部 DEEPSEEK_API_KEY 提供 |
| 裁判 | COLLECTION_DIR 填 02 输出，URLS/MODEL 匹配本地裁判服务；只用完整 verified.jsonl |
| SFT PROFILE | `2wikimultihopqa_flashrag_official_read_qwen35_L16384_s42`；INPUTS 填 03 输出，MODELS 与后续训练 MODEL_PATH 一致 |

采集固定与 MuSiQue 相同的 native teacher/official-read、top-5/512 和全文读取。覆盖不足的失败或不正确回答不进入合格训练；不保证语料包含每题答案。预算、续收、错误桶和隔离规则统一见 20 与 60。

## 3. 训练与测试入口

```bash
# 先 PLAN_ONLY=true 检查，再按需改 false 正式训练
bash scripts/plain/2wikimultihopqa/sh/00_train.sh
bash scripts/beacon/2wikimultihopqa/sh/00_train.sh
# 各自填模型/训练实验；Plain/Baseline需先以对应脚本 serve PORT 启服务
bash scripts/baseline/2wikimultihopqa/sh/01_evaluate.sh
bash scripts/plain/2wikimultihopqa/sh/01_evaluate.sh
bash scripts/beacon/2wikimultihopqa/sh/01_evaluate.sh
```

Plain/Beacon 的 DATASET_NAME 为 `2wikimultihopqa-deepseek-trajectories`，DATASET_DIR 指向 04 输出。混合训练时也可在 01_evaluate 中填 mixed 实验的 TRAINING_RUN。固定 official-read 和原 dev；测试前核验 train 指纹与完整目标题集，OVERLAP=off 不关闭保护。评分/续测及端口配置见 40。
