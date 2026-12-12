# 多数据集轨迹、训练与独立评测

本目录是多数据集流程的核心手册。参数统一见 [参数表](parameters.md)，混合配方见 [混合训练](mixing.md)。已有 [MuSiQue 细节](../28_musique_deepseek.md)、[原 HotpotQA abstracts 实验](../27_hotpotqa_deepseek.md)、[教师协议](../23_official_teacher.md)继续保留。

## 1. 数据源与评测口径

新增四套同级入口：HotpotQA、NQ、TriviaQA、2WikiMultiHopQA；另为原 MuSiQue 流程提供同样的目录布局。四套新入口采用 [FlashRAG 数据发布](https://huggingface.co/datasets/RUC-NLPIR/FlashRAG_datasets)，默认固定 commit `bcafb8dd07d453be3cbeeeb3f78be1841bddf92c`，直接读取 JSONL，不执行远程数据集代码。

| 数据集目录 | 发布中的 train / dev / test 数量 | 采集来源 | 独立评测来源 | 训练数据身份 |
|---|---|---|---|---|
| `hotpotqa` | 90,447 / 7,405 / 无公开有答案 test | train | dev | `hotpotqa-deepseek-trajectories` |
| `nq` | 79,168 / 8,757 / 3,610 | train | test | `nq-deepseek-trajectories` |
| `triviaqa` | 78,785 / 8,837 / 11,313 | train | test | `triviaqa-deepseek-trajectories` |
| `2wikimultihopqa` | 15,000 / 12,576 / 无公开有答案 test | train | dev | `2wikimultihopqa-deepseek-trajectories` |
| `musique` | 沿用原 MuSiQue-Ans v1.0 发布 | answerable train，可选 hops | answerable、有答案 dev | `musique-deepseek-trajectories` |

上述数量来自发布说明，实际数量及去重剔除量记录在本地 manifest。2Wiki 使用该发布的 15,000 条训练子集，不等同于原始全量训练集；NQ 指该发布的开放域问答版本。这里不声称下载量或引用量排名。HotpotQA、2Wiki 的公开 dev 在本流程中保留为独立评测集，不用于调参或教师训练；若要调参，使用 train 内划出的轨迹 validation。

四套新流程统一使用该快照中的 `retrieval-corpus/wiki18_100w.zip`，将 Wikipedia passage 作为与问题无关的检索语料。所有数据集共享 Hub 缓存下载文件，每个 benchmark 生成自己的 prepared 语料和 SQLite BM25 索引。完整语料和索引会占用较大磁盘空间，下载、预处理和建索引是显式独立阶段。原 MuSiQue 继续使用候选段落池，其语料范围与 Wikipedia passages 不同。

语料只是正文和标题；数据集的 `golden_answers`、metadata、supporting facts 不进入教师请求或语料。因为 passage 切分和检索器不同，这里的分数是本项目检索环境下的 **answer-only EM/F1**，不作为官方全文检索榜单结果或 HotpotQA supporting-fact/joint 分数。原 `scripts/*/sh/47_run_hotpotqa.sh` 的官方 HotpotQA 评分流程继续保留，不能混用两个环境的 prepared/index。

## 2. 目录与运行原则

```text
scripts/data/<dataset>/{sh,py}/
  00_assets       下载题目、下载语料、预处理、构建/下载索引
  01_questions    选择受保护的 train 题目
  02_collect      DeepSeek 原生工具调用采集
  03_judge        独立本地裁判，输出 verified.jsonl
  04_prepare_sft  质量筛选、tokenizer 计长、轨迹分组划分
scripts/{plain,beacon}/<dataset>/{sh,py}/
  00_train        单数据集训练或配置检查
  01_evaluate     独立 held-out 生成、评分与续测
scripts/baseline/<dataset>/{sh,py}/01_evaluate
scripts/data/mixed/{sh,py}/00_mix
scripts/{plain,beacon}/mixed/{sh,py}/00_train
```

`<dataset>` 是上表中的目录名。每个 SH 独立可编辑，PY 仅解析同名 SH 的类型并调用共享实现。新 QA 资源默认 VERSION=flashrag_v1，选题、采集和 SFT 默认 PROFILE 也带 flashrag，避免与旧 HotpotQA v1/同名采集冲突。新目录无需修改旧脚本；MuSiQue 的 46–50 和原训练入口继续可用。训练参数类型已提取到共享 `training_entry.py`，避免不同数据集各自复制 Python 训练逻辑。

正式下载、采集、训练、评测在 Linux 运行；Windows 用于编辑和 CPU 测试。先按 [环境手册](../10_environment.md)准备环境和本地模型/tokenizer。所有相对路径以项目根目录为准，包含空格的 shell 路径应加引号。只编辑 SH 参数后运行 SH，不直接运行 PY，不附加任意命令行参数；Baseline/Plain 评测额外支持 `serve PORT`。

## 3. 从下载到训练：以 NQ 为例

1. 编辑 `scripts/data/nq/sh/00_assets.sh`。保持相同 `SA_VERSION=flashrag_v1`，按下面顺序逐次修改 `SA_PHASE` 并执行同一文件：

   ```bash
   bash scripts/data/nq/sh/00_assets.sh
   # 顺序：download-data → download-corpus → prepare → index
   ```

   `download-data` 下载该数据集全部公开划分，便于先建立保护范围；`download-corpus` 下载共享语料；`prepare` 生成分离的 train、protected 和 evaluation 题集，并流式转换语料；`index` 构建 FTS5 BM25。下载阶段设 `HF_HUB_OFFLINE=0`；本地阶段可改为 1。改变数据源版本、语料子集或标题权重时，使用新 VERSION。

   若已有同一数据集、同一语料、同一索引版本的项目 SQLite 快照，可用 `download-index` 替代 `index`，必须填写 `INDEX_REPO`。仓库根目录需包含 `index.sqlite` 和 `index.manifest.json`，程序检查实际文件哈希、嵌入元数据、语料哈希、文档数和标题权重。**没有默认官方 SQLite 下载地址**；DPR/FAISS/Lucene 文件不能直接填到此处。

2. 编辑 `01_questions.sh` 的 `BENCHMARK_DIR`、PROFILE、选择顺序、LIMIT 等，执行：

   ```bash
   bash scripts/data/nq/sh/01_questions.sh
   ```

   自动排除全部 dev/test 中的规范化同题和 train 重复题。可通过 `PROTECTED_QUESTIONS` 再提供其他 benchmark 的 JSONL 题集。选题产物只含原 train 成员，采集前会复核内容和语料身份。

3. 编辑 `02_collect.sh` 的题集、语料、片段 tokenizer、教师模型和预算；从外部环境传入 `DEEPSEEK_API_KEY`，执行：

   ```bash
   bash scripts/data/nq/sh/02_collect.sh
   ```

   默认先收 5 条。四个新数据集与 MuSiQue 共用完全相同的原生教师 `TEACHER_SYSTEM`、API 工具 schema、学生 `official-read` 系统提示词和任务格式。检索固定 BM25、top-5、512-token 片段，支持 `search/get_document`。不保证 Wikipedia 中覆盖每个答案，缺证据的失败轨迹和错误答案不进入合格训练样本。

4. 启动本地裁判服务，编辑 `03_judge.sh` 的 `COLLECTION_DIR`、`URLS` 和 `MODEL`，执行 `03_judge.sh`。程序保留原始 API 历史、证据引用校验、独立判分和失败历史；只有完整本地校验任务输出的、指纹匹配的 `verified.jsonl` 可作为 SFT 输入。答案别名会一起提供给裁判。

5. 编辑 `04_prepare_sft.sh` 的 INPUTS 和 MODELS。MODELS 必须是后续训练使用的同一个本地 tokenizer 路径；默认最长 16,384 tokens，超长过滤，不截断。执行 `04_prepare_sft.sh`。轨迹 validation/test 默认各占 2%，它们都是原始 train 题的教师示范，用于拟合诊断，**不是上表独立 benchmark 的 dev/test**。

6. 编辑 `scripts/plain/nq/sh/00_train.sh` 或 `scripts/beacon/nq/sh/00_train.sh`，填写 DATASET_DIR 和 MODEL_PATH。默认 `PLAN_ONLY=true`，先检查完整训练配置；正式训练改为 false，运行同一 SH。训练前会再次拒绝 train 与冻结保护题集的同题重合。压缩/蒸馏配置见 [Plain](../30_plain.md) 和 [Beacon](../31_beacon.md)。

所有数据集的步骤和文件名一致。MuSiQue 的 `00_assets` 和 `01_questions` 继续使用原 MuSiQue 参数（HOPS、COVERAGE_POLICY 等），详见 [原核心手册](../28_musique_deepseek.md)。

## 4. 三种方法的 held-out 评测

编辑对应方法 `scripts/<method>/nq/sh/01_evaluate.sh`：Baseline 填原始 MODEL_PATH，Plain/Beacon 填本方法 TRAINING_RUN，CHECKPOINT 可留空使用成功训练后的最终权重。混合训练时也填写 mixed 训练实验的 TRAINING_RUN，可分别在多个数据集评测。

Baseline/Plain 使用本机 vLLM，按 [vLLM 环境说明](../10_environment.md)准备服务。例如两个终端分别执行：

```bash
bash scripts/plain/nq/sh/01_evaluate.sh serve 8020
bash scripts/plain/nq/sh/01_evaluate.sh
```

PORT 必须出现在该文件的 `GENERATION__VLLM_URLS` 中；Baseline 端口以其 SH 默认值为准。Beacon 在本地加载模型，直接运行 SH。三方法的新入口默认预算、解码和提示词一致：greedy、32,768 上下文、每轮 8,192 新 tokens、200 轮和 200 工具调用。Beacon 的压缩参数来自训练检查点，可选 immediate/delay。

`SCORE_AFTER_GENERATION=true` 会在生成后计算答案 EM/F1；false 只生成。填写 EVALUATION_DIR 后只对已有生成评分；RESUME_FROM 可以续测，遵守 [续测规则](../36_browsecomp_plus_resume.md)。所有问题保留在评分分母中，缺失、失败和空答案计零；多个参考答案取最佳 EM/F1。输入数据不含支持句级金标准，因此不输出支持事实分数。

新入口的评测在生成前强制核对训练数据与本次完整 held-out 题集，同时核对训练时记录的文件 SHA256；训练文件变化或发现原题重合均直接报错，即使 OVERLAP=off 或只生成部分题也不会绕过。修正训练数据后重新训练，不应通过删评测题提高分数。旧的独立 HotpotQA 47 实验保留原有行为；使用带 isolation 的新训练产物时也会执行保护检查。

## 5. 隔离和产物审计

| 层级 | 固定的边界 |
|---|---|
| 原始划分 | 按固定发布读取原 train/dev/test，不把公开 dev/test 随机混入 train |
| 选题 | 所有 dev/test 优先保护；在 LIMIT 和 shuffle 之前去除重合 train；额外保护文件记录 SHA256 |
| 采集 | 请求只含系统/任务提示词、当前问题与实际工具观测；参考答案留在本地归档 |
| SFT | 复核 verified 文件和选题快照，检查题目、答案及上游 train 身份；冻结完整保护题哈希 |
| 混合 | 合并所有父版本保护题，包括权重为 0 的来源；先处理 held-out，再按比例取 train |
| 训练/评测 | 训练前校验冻结保护集合；评测前检查实际 train 文件和完整目标评测题集 |

保护使用已有 `question_key` 的文本规范化后哈希，不是语义近似去重；改写题可能仍相关。共享 Wikipedia 知识正文是开放域检索设定的一部分，问题/答案划分保护与文档可检索性是不同边界。该流程不保证基础模型预训练未见过公开基准。

产物均位于 `artifacts/`：

```text
benchmarks/<dataset>/<VERSION>/
  raw/{source.json,data.manifest.json,corpus.manifest.json,<dataset>/*.jsonl}
  prepared/{train.jsonl,protected.jsonl,questions.jsonl,corpus.jsonl,manifest.json}
  index.sqlite + index.manifest.json
datasets/<dataset>-deepseek-trajectories/
  questions/<PROFILE>/
  collections/official-read/<PROFILE>/  # state.sqlite、API 轨迹、judgments
  prepared/<PROFILE>/                 # train/validation/test、isolation、tokenizer 指纹
experiments/{plain,beacon}/<dataset-source>/<RUN>/
  evaluation/<benchmark>/<RUN>/
```

MuSiQue raw/prepared 布局沿用原手册。共享语料的缓存绝对路径记录在 corpus 下载清单中；迁移机器后重新执行 download-corpus 解析新机器缓存，并使用新的 VERSION，或保留原路径。不可通过手改 manifest 绕过指纹；改变源数据、选择条件、语料或预处理方式时应建立新版本。

## 6. 验证

```bash
python -m pytest -q tests/test_qa_datasets.py tests/test_mixed_data.py tests/test_musique_deepseek.py tests/test_hotpotqa_deepseek.py tests/test_shell_config.py tests/test_experiment_contracts.py
```

新测试用真实小型 ZIP、SQLite BM25 和模拟 API，贯通四个数据集的下载身份、预处理、训练题保护、采集、独立裁判、SFT 计长及训练配置验证，并检查零权重保护和全部独立入口。它们不下载完整 Wikipedia，也不启动真实 DeepSeek/vLLM/GPU 训练；完整数据与模型实验需在正式 Linux 环境执行。
