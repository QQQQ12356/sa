# NQ（nq）

公共配置：[环境](../10_environment.md) · [数据处理](../20_data.md) · [训练](../30_training.md) · [测试](../40_evaluation.md) · [参数](../60_parameters.md)。本文件只维护该数据集的来源、划分、入口和特例。

## 1. 数据与评测范围

| 项目 | 设置 |
|---|---|
| 数据源 | FlashRAG 的 `nq` 子目录，固定问答 commit 与语料配置见 [数据处理](../20_data.md#3-qa-资源与选题) |
| 发布 train / dev / test 数量 | 79,168 / 8,757 / 3,610，实际数量以下载/预处理 manifest 为准 |
| 教师收集 | 原 train，先排除全部 dev/test 规范化同题 |
| 独立评测 | test |
| 语料/索引 | 官方 NQ train+validation 来源页面证据池 / SQLite FTS5 BM25 |
| 轨迹身份 | `nq-deepseek-trajectories` |
| 指标 | answer-only、答案别名取最佳 EM/F1；不是支持事实/joint 分数 |

采用 FlashRAG 发布的开放域 Natural Questions 版本；dev 与 test 均受保护，默认只在 test 报独立结果。

## 2. 官方证据资源

默认从 [Google 官方 HF 数据集](https://huggingface.co/datasets/google-research-datasets/natural_questions) 下载 `default/train-*.parquet` 与 `default/validation-*.parquet` 全部文档分片，固定 commit `e8103d566bef4154c2c12b17c6095ec5275840cc`；不重复读取 dev 配置。来源参考 [Natural Questions 官方项目](https://github.com/google-research-datasets/natural-questions)。下载包含原始 HTML/标注等字段，预处理仅读取 id、document、question，正文由非 HTML tokens 组成；不读取 annotations 答案。所有来源页统一去重并按 1024 词切分，不按当前问题挑页或按答案挑段。

这是官方来源页的检索池，包含 train+validation 的文档；训练问题仍只来自开放域 NQ train，dev/test 问题受保护。它不等同于完整维基或标准 DPR wiki18_100w 设置，也不保证覆盖 FlashRAG 开放域版本所有题目。官方 Parquet 体积较大，准备下载缓存、输出 JSONL、索引及预处理暂存空间；CORPUS_LIMIT 不缩小下载。

CORPUS_REVISION 仅控制官方语料的 Hub commit/tag，与问答 REVISION 独立；换 commit 用新 VERSION。已有官方格式文件可设 CORPUS_PATH 为 Parquet 或原始 NQ JSONL/JSONL.GZ 文件/目录，保留 document/question/id 或 document_text/question_text/example_id 字段；本地路径优先，CORPUS_REVISION 留空。读取 Parquet 需要训练依赖中的 pyarrow。可选共享 wiki18_100w 见 [公共配置](../20_data.md#共享-wiki-与本地资源)，其 aria2/curl 加速续传和本地 ZIP 导入见[下载入口](../20_data.md#download-resume)。

<a id="association"></a>

### MuSiQue 关联题保护与旧版本升级

NQ 的 download-data 自动取得 MuSiQue 官方 dev/test 单跳种子排除文件；已有资源可单独运行 PHASE=download-associations。固定镜像仓库 `qingfei1/R-Search_datasets`、commit `0b1476360b0ba9d16e36fbedee35c25bba173432`，文件 `data/corpus/musique/dev_test_singlehop_questions_v1.0.json`，SHA256 `013be00ab914799891e5ae40de6cdc1baf03aaffd1f3ce4bf0de796020069613`。原始使用要求见 [MuSiQue Data](https://github.com/StonyBrookNLP/musique#data)；natural_questions 组有 1,202 条发布记录，保护还合并其他组的同文本种子。

新 official_v1 在 prepare 时按规范化问题排除，读取官方页面后再补原始 NQ ID 排除，选题前再次复查。original_nq_ids 仅用于本地来源和隔离，不能加入教师提示词或索引文本。使用有限 CORPUS_LIMIT 的 smoke 环境仅能恢复已读文档的 ID。

已有 flashrag_v1 可在原 00_assets 设置 VERSION=flashrag_v1、CORPUS_SOURCE=wiki18_100w、PHASE=download-associations 后运行。无需覆盖原 prepared/index；随后用新 PROFILE 重跑 01_questions，重新采集或从未触及关联题的 verified 生成新 SFT。若已有选题含种子，采集会拒绝，不能沿用该选题 PROFILE。旧 verified 重新准备 SFT 时若仍含关联题也会拒绝；应重新选题/采集，不能通过改 JSON 或仅补 manifest 解除限制。新资源与旧 wiki 轨迹应使用不同 PROFILE，并如实记录可恢复 ID 的覆盖范围。

## 3. 数据处理入口

编辑 `scripts/data/nq/sh/00_assets.sh`，保持 VERSION=official_v1、CORPUS_SOURCE=official，依次修改 PHASE 为 download-data、download-corpus、prepare、index，每次运行同一个文件。已有兼容索引时用 download-index 替代 index，必须显式配置 INDEX_REPO。

```bash
bash scripts/data/nq/sh/00_assets.sh
# 索引完成后，先编辑各文件中的模型/服务路径，再按顺序执行
bash scripts/data/nq/sh/01_questions.sh
bash scripts/data/nq/sh/02_collect.sh
bash scripts/data/nq/sh/03_judge.sh
bash scripts/data/nq/sh/04_prepare_sft.sh
```

| 阶段字段 | 本入口默认值 / 修改方式 |
|---|---|
| BENCHMARK_DIR | `artifacts/benchmarks/nq/official_v1` |
| 选题 PROFILE | `nq_official_train_v1`；SELECTION=shuffle、SEED=42、LIMIT=0 全部合格 train |
| 采集 PROFILE | `nq_official_v1`；QUESTIONS_DIR 填 01 输出，TARGET_COUNT 先用 5，凭据由外部 DEEPSEEK_API_KEY 提供 |
| 裁判 | COLLECTION_DIR 填 02 输出，URLS/MODEL 匹配本地裁判服务；只用完整 verified.jsonl |
| SFT PROFILE | `nq_official_corpus_read_qwen35_L16384_s42`；INPUTS 填 03 输出，MODELS 与后续训练 MODEL_PATH 一致 |

采集固定与 MuSiQue 相同的 native teacher/official-read、top-5/512 和索引段完整读取。覆盖不足的失败或不正确回答不进入合格训练；不保证语料包含每题答案。预算、续收、错误桶和隔离规则统一见 20 与 60。

## 4. 训练与测试入口

```bash
# 先 PLAN_ONLY=true 检查，再按需改 false 正式训练
bash scripts/plain/nq/sh/00_train.sh
bash scripts/beacon/nq/sh/00_train.sh
# 各自填模型/训练实验；Plain/Baseline需先以对应脚本 serve PORT 启服务
bash scripts/baseline/nq/sh/01_evaluate.sh
bash scripts/plain/nq/sh/01_evaluate.sh
bash scripts/beacon/nq/sh/01_evaluate.sh
```

Plain/Beacon 的 DATASET_NAME 为 `nq-deepseek-trajectories`，DATASET_DIR 指向 04 输出。混合训练时也可在 01_evaluate 中填 mixed 实验的 TRAINING_RUN。固定 official-read 和原 test；测试前核验 train 指纹与完整目标题集，OVERLAP=off 不关闭保护。评分/续测及端口配置见 40。
