# TriviaQA（triviaqa）

采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](../60_parameters.md#get-document)。

公共配置：[环境](../10_environment.md) · [数据处理](../20_data.md) · [训练](../30_training.md) · [测试](../40_evaluation.md) · [参数](../60_parameters.md)。本文件只维护该数据集的来源、划分、入口和特例。

## 1. 数据与评测范围

| 项目 | 设置 |
|---|---|
| 数据源 | FlashRAG 的 `triviaqa` 子目录，固定问答 commit 与语料配置见 [数据处理](../20_data.md#3-qa-资源与选题) |
| 发布 train / dev / test 数量 | 78,785 / 8,837 / 11,313，实际数量以下载/预处理 manifest 为准 |
| 教师收集 | 原 train，先排除全部 dev/test 规范化同题 |
| 独立评测 | test |
| 语料/索引 | 官方 RC Wikipedia+web 证据池 / SQLite FTS5 BM25 |
| 轨迹身份 | `triviaqa-deepseek-trajectories` |
| 指标 | answer-only、答案别名取最佳 EM/F1；不是支持事实/joint 分数 |

参考答案可能有多个别名。原 train/dev/test 依发布保留，裁判接收别名，独立评分取最佳 EM/F1。

## 2. 官方证据资源

默认下载 [TriviaQA 官方 RC 发布](https://nlp.cs.washington.edu/triviaqa/) 的 `triviaqa-rc.tar.gz`（约 2.67 GB 压缩包），只读取 `evidence/wikipedia/*.txt` 与 `evidence/web/*.txt`。所有证据均进入统一检索池，含与当前问题无关的文本；不读取 qa JSON 中的答案或利用问题→gold 文档映射缩小检索。首行作为标题，原始文本按固定 1024 词分段；归档与各段身份可追溯。

这是 RC 发布的证据池，不等于完整 Wikipedia 或全网检索，也不等同于原始每题绑定证据的 RC 评分。问答使用 FlashRAG 开放域划分，需在报告中说明检索设置。已有完整归档可设 CORPUS_PATH 指向该 tar.gz，CORPUS_REVISION 留空；校验文件 SHA256 后本地处理。切换共享 wiki18_100w 见 [公共配置](../20_data.md#共享-wiki-与本地资源)。

## 3. 数据处理入口

编辑 `scripts/data/triviaqa/sh/00_assets.sh`，保持 VERSION=official_v1、CORPUS_SOURCE=official，依次修改 PHASE 为 download-data、download-corpus、prepare、index，每次运行同一个文件。已有兼容索引时用 download-index 替代 index，必须显式配置 INDEX_REPO。

已有本版本 prepared 和兼容 SQLite 索引时，设 PHASE=verify、HF_HUB_OFFLINE=1 校验后继续，无需重新下载/预处理/建索引；已有选题、采集或 verified 可直接从 02、03 或 04 开始。沿用已有 wiki 版本时保持原 VERSION、CORPUS_SOURCE=wiki18_100w 和下游路径。采集/Judge/SFT 与旧 HotpotQA 共用核心实现。

```bash
bash scripts/data/triviaqa/sh/00_assets.sh
# 索引完成后，先编辑各文件中的模型/服务路径，再按顺序执行
bash scripts/data/triviaqa/sh/01_questions.sh
bash scripts/data/triviaqa/sh/02_collect.sh
bash scripts/data/triviaqa/sh/03_judge.sh
bash scripts/data/triviaqa/sh/04_prepare_sft.sh
```

| 阶段字段 | 本入口默认值 / 修改方式 |
|---|---|
| BENCHMARK_DIR | `artifacts/benchmarks/triviaqa/official_v1` |
| 选题 PROFILE | `triviaqa_official_train_v1`；SELECTION=shuffle、SEED=42、LIMIT=0 全部合格 train |
| 采集 PROFILE | `triviaqa_official_efficient_v2`；QUESTIONS_DIR 填 01 输出，TARGET_COUNT 先用 5，凭据由外部 DEEPSEEK_API_KEY 提供 |
| 裁判 | COLLECTION_DIR 填 02 输出，URLS/MODEL 匹配本地裁判服务；只用完整 verified.jsonl |
| SFT PROFILE | `triviaqa_official_efficient_v2_read_qwen35_L16384_s42`；INPUTS 填 03 输出，MODELS 与后续训练 MODEL_PATH 一致 |

采集使用 native teacher，搜索固定 top-5/512，默认允许读取索引段全文。覆盖不足的失败或不正确回答不进入合格训练；不保证语料包含每题答案。预算、续收、错误桶和隔离规则统一见 20 与 60。

02 默认使用 `SA_TEACHER_TASK_PROMPT=qa-efficient-v2`，与 NQ 的 V2 共用模板。也支持 `qa-efficient-v3` 和 `official`。仅 Teacher 用户消息变化，学生和评测继续使用官方模板。切换模板时新建采集 PROFILE，同步更新 03 的 COLLECTION_DIR、04 的 INPUTS 和输出 PROFILE。续收旧版请恢复 `official` 与 `triviaqa_official_v1`，旧 prepared 仍可通过 DATASET_DIR 指定。

04 默认仅排除训练集中搜索超过 20 次的轨迹。将 SA_TRAJECTORY_QUALITY_FILTER 的 mode 改为 audit 可仅统计，空对象关闭。详见[共用过滤规则](nq.md#trajectory-quality)。Plain 和 Beacon 指向同一个 04 输出。

## 4. 训练与测试入口

```bash
# 先 PLAN_ONLY=true 检查，再按需改 false 正式训练
bash scripts/plain/triviaqa/sh/00_train.sh
bash scripts/beacon/triviaqa/sh/00_train.sh
# 各自填模型/训练实验；Plain/Baseline需先以对应脚本 serve PORT 启服务
bash scripts/baseline/triviaqa/sh/01_evaluate.sh
bash scripts/plain/triviaqa/sh/01_evaluate.sh
bash scripts/beacon/triviaqa/sh/01_evaluate.sh
```

Plain/Beacon 的 DATASET_NAME 为 `triviaqa-deepseek-trajectories`，DATASET_DIR 指向 04 输出。混合训练时也可在 01_evaluate 中填 mixed 实验的 TRAINING_RUN。默认 official-read，可切换为 official，沿用原 test；测试前核验 train 指纹与完整目标题集，OVERLAP=off 不关闭保护。评分/续测及端口配置见 40。

Baseline、Plain 和 Beacon 默认只生成。设 `SA_SCORE_AFTER_GENERATION=true` 或填写已有 `SA_EVALUATION_DIR` 可评分。额外设 `SA_JUDGE__LLM_JUDGE=true` 启用语义准确率，主答案和各别名均可接受。默认 local 使用本地模型目录，openai 使用模型名、服务地址与环境变量 OPENAI_API_KEY。两种模式均保留 EM/F1。
