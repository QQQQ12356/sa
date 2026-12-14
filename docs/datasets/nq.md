# NQ（nq）

采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](../60_parameters.md#get-document)。

公共配置：[环境](../10_environment.md) · [数据处理](../20_data.md) · [训练](../30_training.md) · [测试](../40_evaluation.md) · [参数](../60_parameters.md)。本文件只维护该数据集的来源、划分、入口和特例。

## 1. 数据与评测范围

| 项目 | 设置 |
|---|---|
| 数据源 | FlashRAG 的 `nq` 子目录，固定问答 commit 与语料配置见 [数据处理](../20_data.md#3-qa-资源与选题) |
| 发布 train / dev / test 数量 | 79,168 / 8,757 / 3,610，实际数量以下载/预处理 manifest 为准 |
| 教师收集 | 原 train，先排除全部 dev/test 规范化同题 |
| 独立评测 | test |
| 语料/索引 | wiki18_100w 默认使用 SQLite FTS5 BM25，可选 [DPR](#dpr)。官方页面池只支持 BM25 |
| 轨迹身份 | `nq-deepseek-trajectories` |
| 指标 | answer-only、答案别名取最佳 EM/F1；不是支持事实/joint 分数 |

采用 FlashRAG 发布的开放域 Natural Questions 版本；dev 与 test 均受保护，默认只在 test 报独立结果。

## 2. 复用现有 wiki18_100w 环境

NQ 入口默认 `VERSION=flashrag_v1`、`CORPUS_SOURCE=wiki18_100w`、`PHASE=verify`、`HF_HUB_OFFLINE=1`，衔接已经下载并处理好的资源。`flashrag_v1` 是已有版本的默认目录名，不是对本机产物的自动探测；实际版本名不同，修改 00 的 VERSION，并同步 01/02 和三种方法评测入口的 BENCHMARK_DIR。

verify 校验 prepared 问答/语料指纹、保护清单、SQLite 索引及 TITLE_WEIGHT，不下载、不重做 prepare、不重建 index；会生成独立校验 job 记录。原 wiki 的 100 词 passage 和 ID 保持不变，不转换为官方 NQ 页面池。需要已有 `prepared/manifest.json`、`questions.jsonl`、`train.jsonl`、`protected.jsonl`、`corpus.jsonl`、`index.sqlite` 和 `index.manifest.json`。只有原始 ZIP 或只有处理后的语料还不够：缺哪个阶段就只补哪个阶段，索引文件必须是本项目兼容的 SQLite 索引。

已完成的阶段直接跳过：已有合格选题时从 02_collect 开始；已有轨迹时从 03_judge 开始；已有完整 verified 时从 04_prepare_sft 开始。续收沿用原 QUESTIONS_DIR 和采集 PROFILE，不能仅为匹配新默认名而重命名已有目录或改 manifest。

### 100 词检索与相邻段落读取

新运行的 NQ `wiki18_100w` prepare 保留每段正文、顺序和 docid，另外写入 `passage_context`（文章连续分组与段内位置）。分组从 ZIP 的原始记录顺序生成：只有原始标题完全相同且来源段落数字 ID 连续时才延续；标题变化、ID 间断/逆序均开始新组。使用清理前的标题，避免引号清理把不同标题合并。这是原始段落库的保守连续分组，不声称恢复了 Wikipedia 页面 ID；不会把分隔开的同名组拼接起来。

新 prepared/index manifest 保存 `reading_context.version=wiki18-neighbors-v1`，窗口为前后各一段。SQLite 为文章分组和段落位置建立联合索引；读取按这些元数据定位，不在运行时猜测 docid±1，也不扫描所有同名段落。搜索的 FTS 文本、top-5、512-token 前缀和排名不变。

在这个版本的索引上，`get_document(B)` 返回 `[A]`、`[B]`、`[C]` 标记的正文（按原文顺序）以及 `context_docids`。文章首尾只返回存在的同组段落，最多三段。正文不重复放入元数据；`visited_docids` 记录所有实际返回的段落，`retrieved_docids` 仍只记录搜索结果。模型可以引用任一返回段落的 ID，也可以继续读取该 ID；采集、Judge/SFT 证据校验和独立测试使用同一返回格式。

旧 prepared/index 没有 `reading_context` 时仍只读取命中段落。`PHASE=verify` 不会给旧索引补邻接关系，也不会改变旧实验。启用此行为须新建环境，例如：

1. 编辑 `scripts/data/nq/sh/00_assets.sh`：`VERSION=wiki18_context_v1`、`CORPUS_SOURCE=wiki18_100w`、`CORPUS_CHUNK_WORDS=0`。下载阶段 `HF_HUB_OFFLINE=0`，依次执行 `PHASE=download-data`、`download-corpus`，复用原固定 ZIP 缓存；再执行 `prepare`、`index`，完成后恢复 `PHASE=verify` 和离线模式。
2. 将 01/02 及 baseline/plain/beacon 测试脚本的 `BENCHMARK_DIR` 改为 `artifacts/benchmarks/nq/wiki18_context_v1`，01 选题与 02 采集使用新 PROFILE，例如 `nq_wiki18_context_train_v1`、`nq_wiki18_context_v1`；同步 02 的 `QUESTIONS_DIR`。
3. 03 Judge 和 04 SFT 改用新采集目录与新输出 PROFILE。重新采集轨迹；旧轨迹不能通过改 manifest 变成已经读过相邻段落的轨迹。

此过程需要重新生成 prepared 语料和索引，因为旧产物没有显式段落位置。语料与索引的哈希包含映射身份，现有验证与续跑检查会拒绝混用。训练/测试对照需报告读取窗口；与旧单段读取属于不同的工具设置。

### 可选：官方 NQ 页面证据池

仅在明确需要该实验设置时，使用另一 VERSION（例如 official_v1），设置 CORPUS_SOURCE=official、CORPUS_CHUNK_WORDS=1024，从 download-data/download-corpus/prepare/index 建立新环境，并同步下游路径和新 PROFILE。不要在已有 wiki 版本内切换来源。

此配置从 [Google 官方 HF 数据集](https://huggingface.co/datasets/google-research-datasets/natural_questions) 下载 `default/train-*.parquet` 与 `default/validation-*.parquet` 全部文档分片，固定 commit `e8103d566bef4154c2c12b17c6095ec5275840cc`；不重复读取 dev 配置。来源参考 [Natural Questions 官方项目](https://github.com/google-research-datasets/natural-questions)。下载包含原始 HTML/标注等字段，预处理仅读取 id、document、question，正文由非 HTML tokens 组成；不读取 annotations 答案。所有来源页统一去重并按 1024 词切分，不按当前问题挑页或按答案挑段。

这是官方来源页的检索池，包含 train+validation 的文档；训练问题仍只来自开放域 NQ train，dev/test 问题受保护。它不等同于完整维基或标准 DPR wiki18_100w 设置，也不保证覆盖 FlashRAG 开放域版本所有题目。官方 Parquet 体积较大，准备下载缓存、输出 JSONL、索引及预处理暂存空间；CORPUS_LIMIT 不缩小下载。

CORPUS_REVISION 仅控制官方语料的 Hub commit/tag，与问答 REVISION 独立；换 commit 用新 VERSION。已有官方格式文件可设 CORPUS_PATH 为 Parquet 或原始 NQ JSONL/JSONL.GZ 文件/目录，保留 document/question/id 或 document_text/question_text/example_id 字段；本地路径优先，CORPUS_REVISION 留空。读取 Parquet 需要训练依赖中的 pyarrow。可选共享 wiki18_100w 见 [公共配置](../20_data.md#共享-wiki-与本地资源)，其 aria2/curl 加速续传和本地 ZIP 导入见[下载入口](../20_data.md#download-resume)。

<a id="association"></a>

### MuSiQue 关联题保护与旧版本升级

NQ 的 download-data 自动取得 MuSiQue 官方 dev/test 单跳种子排除文件；已有资源可单独运行 PHASE=download-associations。固定镜像仓库 `qingfei1/R-Search_datasets`、commit `0b1476360b0ba9d16e36fbedee35c25bba173432`，文件 `data/corpus/musique/dev_test_singlehop_questions_v1.0.json`，SHA256 `013be00ab914799891e5ae40de6cdc1baf03aaffd1f3ce4bf0de796020069613`。原始使用要求见 [MuSiQue Data](https://github.com/StonyBrookNLP/musique#data)；natural_questions 组有 1,202 条发布记录，保护还合并其他组的同文本种子。

新 official_v1 在 prepare 时按规范化问题排除，读取官方页面后再补原始 NQ ID 排除，选题前再次复查。original_nq_ids 仅用于本地来源和隔离，不能加入教师提示词或索引文本。使用有限 CORPUS_LIMIT 的 smoke 环境仅能恢复已读文档的 ID。

已有 flashrag_v1 可在原 00_assets 设置 VERSION=flashrag_v1、CORPUS_SOURCE=wiki18_100w、PHASE=download-associations 后运行。无需覆盖原 prepared/index；随后用新 PROFILE 重跑 01_questions，重新采集或从未触及关联题的 verified 生成新 SFT。若已有选题含种子，采集会拒绝，不能沿用该选题 PROFILE。旧 verified 重新准备 SFT 时若仍含关联题也会拒绝；应重新选题/采集，不能通过改 JSON 或仅补 manifest 解除限制。新资源与旧 wiki 轨迹应使用不同 PROFILE，并如实记录可恢复 ID 的覆盖范围。

<a id="dpr"></a>
### 可选：用预构建 DPR 索引检索 NQ

已有 BM25 环境可以原样使用。DPR 复用 NQ 选题、数据隔离和工具协议，搜索、正文与引用 ID 来自配套的 Wiki-DPR。FlashRAG 的文档顺序与 Wiki-DPR 不同，两者不能按行号或 ID 互查。入口要求完整的 `wiki18_100w` 基础环境。

**1. 准备一次。** 按[环境说明](../10_environment.md)安装训练与检索依赖。确认 `00_assets.sh` 已通过校验，并让 `00_dpr.sh` 的 `SA_BENCHMARK_DIR` 指向相同的版本。默认运行以下命令即可下载并处理。

```bash
bash scripts/data/nq/sh/00_dpr.sh
```

| `SA_PHASE` | 行为 |
|---|---|
| `all`（默认） | 下载后建立独立正文库，成功后写入清单 |
| `download` | 只下载固定版本的压缩索引、28 个无向量文本分片和问题编码器 |
| `prepare` | 校验下载文件，按固定分片顺序将 FAISS 位置、原始 ID、标题和正文流式写入 passages.sqlite |
| `verify` | 离线检查校验值和首尾记录，在 CPU 上执行一次固定查询并回读正文（无需 API） |

资源来自 [Wiki-DPR](https://huggingface.co/datasets/facebook/wiki_dpr/tree/0ae2454140a2d6864475c83f26e6dc9cd4ab9ce4) 和 [DPR Question Encoder](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base)。总下载约 10.9 GB，其中 FAISS 索引约 2.87 GB。建议为下载文件、SQLite 正文库和临时写入预留 40 GB 以上，另计公共下载缓存。模型卡标注 CC BY-NC 4.0，使用前请核对许可。仅准备阶段需要 Parquet 文本，运行时无需联网。

**2. 切换采集。** 在 `scripts/data/nq/sh/02_collect.sh` 编辑以下字段。已有 `01_questions` 结果可以复用。

```bash
export SA_RETRIEVER=dpr-nq
export SA_TEACHER_TASK_PROMPT=nq-efficient-v3
export SA_ALLOW_VISIT=false
export SA_PROFILE=nq_wiki18_dpr_efficient_v3
export SA_EMBEDDING_DEVICE=cpu
```

索引目录留空时读取 `<BENCHMARK_DIR>/vector_indexes/dpr-nq`，模型目录留空时读取索引下的 `model/`。自定义 `SA_VECTOR_INDEX_DIR` 时同步修改准备、采集和评测入口。问题编码可改用 `cuda:0`，FAISS 在 CPU 上按内积检索，`nprobe=64`。同一进程的采集线程共享编码器并串行搜索。输出仍为 Top-5、每段最多 512 tokens。

**3. 评测与回退。** Baseline、Plain、Beacon 的 `nq/sh/01_evaluate.sh` 使用 `SA_GENERATION__RETRIEVER=dpr-nq` 和 `SA_GENERATION__EMBEDDING_DEVICE=cpu`，目录参数同样加 `GENERATION__`。判分时把 `03_judge.sh` 的 `SA_COLLECTION_DIR` 指向新 PROFILE，SFT 的 `SA_INPUTS` 指向相应的 verified.jsonl。回到 BM25 时恢复 `bm25` 和原 PROFILE，保留 DPR 目录即可。

**实验口径。** 固定索引覆盖 21,015,300 条。DPR 的 `get_document` 返回对应的单段正文，不使用 FlashRAG 邻段。比较结果时同时报告检索器和证据库。若校验失败，检查下载文件及版本，换环境使用新目录。下载支持[项目统一的续传设置](../20_data.md#download-transport)。

<a id="teacher-prompt"></a>
## NQ 采集提示词与续收

只需编辑 [02_collect.sh](../../scripts/data/nq/sh/02_collect.sh)。上面的 DPR 示例对应仅搜索的 `official` 实验。脚本默认仍用 BM25 和 `official-read`，两种模式均支持 V3。提示词全文集中在 [qa_prompt.py](../../search_comp/data/qa_prompt.py)。

| 变量 | 默认值 | 作用 |
|---|---|---|
| `SA_TEACHER_TASK_PROMPT` | `nq-efficient-v2` | 选择 Teacher 用户提示词。可选 `nq-efficient-v3` 或原始 `official`。其他值会报错 |
| `SA_RETRIEVER` | `bm25` | V3 按检索器选择一句查询建议。BM25 强调实体名与词项，`dpr-nq` 使用原版 V3 的自然语言语义检索说明 |
| `SA_ALLOW_VISIT` | `true` | `true` 提供 search 和 get_document，目录为 official-read。仅搜索用 `false`，目录为 official。与提示词选择独立 |
| `SA_PROFILE` | `nq_wiki18_efficient_v2` | 采集目录名。切换任务提示词或检索器时使用新名称，避免跨实验复用轨迹 |

**V3 的行为目标**是先发起一次聚焦搜索，核对实体、关系、时间、数量及比较条件。单篇可靠证据充分时即可结束。缺少关键信息时定向补查，只有独立的信息需求才并行。候选答案出现在片段中不能单独证明结论。回答保留 Explanation、Exact Answer、Confidence，引用仅放在解释中，短答案只写完整回答所需的内容。

这套指导不新增次数限制、强制停止或过滤。原有 `SA_MAX_TURNS=100`（单题轮次）、`SA_TOOL_COUNT=200`（单题累计工具调用数，并行调用逐个计数）、`SA_MAX_TOKENS=8192`（单次生成上限）和 `SA_MAX_TOTAL_TOKENS=65536`（单题累计生成上限）保持原值。

**新实验**可复用原 QUESTIONS_DIR。DPR 示例的 03_judge 输入为 `artifacts/datasets/nq-deepseek-trajectories/collections/official/nq_wiki18_dpr_efficient_v3`。04_prepare_sft 的 `SA_INPUTS` 填本次 Judge 输出的 verified.jsonl 路径数组，另选未占用的 SFT PROFILE。

**V3 相对 V2 的变化**

- 追加搜索前明确缺少什么证据。检索结果反复重合、没有可行的新查询方向时停止，并在 Explanation 说明未解决的问题。
- 排名题核对时间、比较范围和统计口径。仅有历史记录时，不据此断言当前排名。
- Exact Answer 按题意只保留名称、日期、百分比或必要单位。解释性括号和辅助统计放入 Explanation，省略会产生误导的限定词仍需保留。

新采集默认 V2。续收旧 BM25 V3 时恢复 `nq-efficient-v3` 和 `nq_wiki18_efficient_v3`。复用旧训练数据时将 DATASET_DIR 指回原 prepared 目录（例如 `nq_wiki18_read_qwen35_L16384_s42`）。

**旧实验续收**需恢复原检索器、工具权限和采集 PROFILE。DPR 仅搜索实验中，V2 使用 `nq-efficient-v2` 和 `nq_wiki18_dpr_efficient_v2`，原始版本使用 `official` 和 `nq_wiki18_dpr_v1`。同目录切换任务模板会触发身份冲突。已有轨迹直接进入 Judge 或 SFT 时无需重新采集。

**核对生效情况**可查看 collection.json 的 `native_teacher.task_prompt` 和轨迹的 `teacher_task_prompt`、`teacher_retriever`。旧版缺少任务模板字段时按 `official` 处理。`teacher_prompt_version` 记录原生系统提示词版本。实际发给 Teacher 的用户指令在 `api_messages[1].content`，转换后的 `messages[1].content` 保留学生的 official 模板。HTML 中请查看原始记录。评测入口不读取采集提示词。

## 3. 数据处理入口

编辑 `scripts/data/nq/sh/00_assets.sh`，VERSION 指向已有 wiki 环境，保持 CORPUS_SOURCE=wiki18_100w、PHASE=verify。首次准备才依次运行 download-data、download-corpus、prepare、index；下载阶段 HF_HUB_OFFLINE=0。仅缺关联清单时用 download-associations 补齐后再回到 verify。已有语料但缺索引时只运行 index；download-index 仅用于显式配置的兼容 INDEX_REPO。

```bash
bash scripts/data/nq/sh/00_assets.sh
# 可选：首次切换到 DPR 时运行 bash scripts/data/nq/sh/00_dpr.sh
# 校验通过后，编辑各文件中的模型/服务路径；已有产物可从对应阶段继续
bash scripts/data/nq/sh/01_questions.sh
bash scripts/data/nq/sh/02_collect.sh
bash scripts/data/nq/sh/03_judge.sh
bash scripts/data/nq/sh/04_prepare_sft.sh
```

| 阶段字段 | 本入口默认值 / 修改方式 |
|---|---|
| BENCHMARK_DIR | `artifacts/benchmarks/nq/flashrag_v1`；实际已有版本不同则同步修改 |
| 选题 PROFILE | `nq_wiki18_train_v1`；SELECTION=shuffle、SEED=42、LIMIT=0 全部合格 train；已有选题无需重跑 |
| 采集 PROFILE | `nq_wiki18_efficient_v2`；QUESTIONS_DIR 填 01 输出或已有选题，TARGET_COUNT 先用 5，凭据由外部 DEEPSEEK_API_KEY 提供；续收需匹配原提示词和 PROFILE |
| 裁判 | COLLECTION_DIR 填 02 输出，URLS/MODEL 匹配本地裁判服务；只用完整 verified.jsonl |
| SFT PROFILE | `nq_wiki18_efficient_v2_read_qwen35_L16384_s42`；INPUTS 填 03 输出，MODELS 与后续训练 MODEL_PATH 一致 |

采集使用 native teacher，搜索固定 top-5/512，默认允许读取索引段全文。覆盖不足的失败或不正确回答不进入合格训练；不保证语料包含每题答案。预算、续收、错误桶和隔离规则统一见 20 与 60。

与旧 HotpotQA 的对应关系是：资源准备对应 32，01_questions 对应 42 的 prepare，02/03/04 分别对应 43/44/45；采集、Judge、SFT 使用同一核心实现。NQ 不具备旧 HotpotQA 的 supporting_facts/context，因此不伪造 complete 支持句覆盖筛选，保留自身 dev/test 与 MuSiQue 关联题保护。

<a id="trajectory-quality"></a>
## 轨迹质量过滤（04_prepare_sft）

在 [04_prepare_sft.sh](../../scripts/data/nq/sh/04_prepare_sft.sh) 编辑 `SA_TRAJECTORY_QUALITY_FILTER`。它只影响本次 NQ 数据准备。原始 verified 文件、Teacher 搜索预算、Judge 结果和学生消息均保持不变。适用于原版、V2、V3 的 native official 和 official-read。每次准备使用新的 `SA_PROFILE`，训练时将 DATASET_DIR 指向选定的 prepared 目录。

### 使用步骤

1. 将 `SA_INPUTS` 指向完整 Judge 任务的 verified.jsonl，填写本地 `SA_MODELS` 和未占用的 `SA_PROFILE`。脚本默认指向 V2，其他实验应使用对应判分目录。不同工具模式分开准备。
2. 选择下面一行配置，在 Linux 运行 `bash scripts/data/nq/sh/04_prepare_sft.sh`。首次建议用 audit 对比保留量，正式训练可用 filter。若审计结果合适，切换 filter 时也要换 PROFILE。
3. 在 `artifacts/datasets/nq-deepseek-trajectories/prepared/<PROFILE>/` 查看报告和最终划分。先检查 train 数量及被排除的困难题，再选择训练目录。

```bash
# 脚本默认。只排除 train 中搜索超过 20 次的候选，恰好 20 次可保留
export SA_TRAJECTORY_QUALITY_FILTER='{"mode":"filter","splits":["train"],"max_search_calls":20}'

# 只统计。下面的阈值是复核示例，任一超限都会标记，不影响去重或抽样
export SA_TRAJECTORY_QUALITY_FILTER='{"mode":"audit","max_search_calls":20,"max_post_citation_search_calls":10,"max_duplicate_doc_ratio":0.7}'

# 只排除人工复核过的完整轨迹 ID，示例 ID 请替换
export SA_TRAJECTORY_QUALITY_FILTER='{"mode":"filter","exclude_ids":["nq:train:train_48605"]}'

# 恢复原流程。关闭本过滤器，保留原有合法性、计长及错误桶规则
export SA_TRAJECTORY_QUALITY_FILTER='{}'
```

### 参数与计算口径

参数使用单个 JSON 对象，非空配置必须指定 mode。未填写的上限不参与筛选，所有上限均为包含边界的最大允许值。任一超限或命中排除清单即标记。整数上限允许 0，不接受负数。拼错字段会报错。

| JSON 字段 | 默认或范围 | 含义 |
|---|---|---|
| `mode` | `audit` / `filter` | audit 可不设阈值，仅计算指标。filter 至少设置一个上限或非空排除清单 |
| `splits` | `["train"]` | 对所列划分生效，可选 train、validation、test。默认保留验证和测试的原有分布 |
| `max_search_calls` | 脚本默认 20 | 单条轨迹累计 search 次数。同轮三个查询计三次，get_document 不计入 |
| `max_search_rounds` | 可选整数 | 包含 search 的 Assistant 回合数。同轮并行只计一轮，纯读取回合不计 |
| `max_generated_tokens` | 可选整数 | 采集记录的 Teacher 生成 Token 数。与学生 tokenizer 计量的完整序列 MIN_LENGTH/MAX_LENGTH 分开判断。设置此上限时缺失值标记为 missing_generated_tokens |
| `max_duplicate_doc_ratio` | 可选 0～1 | 同一轨迹内（搜索返回条数 − 不同 docid 数）除以搜索返回条数。按实际命中数计算，不计文档读取 |
| `max_post_citation_search_calls` | 可选整数 | Explanation 引用的文档首次全部可见的整批工具结果返回后，又追加的 search 次数。同批并行不算追加；读取正文和实际展示的邻段也可补齐引用 |
| `max_exact_answer_words` | 可选整数 | 对提取的 prediction 按空白分词计数。多实体列表和带限定条件的答案可能较长，建议先审计 |
| `exclude_ids` | 默认空列表 | 精确匹配原记录的完整 id，不是题目哈希或序号。同一 id 的多条候选均受影响，仍遵循 splits |

### 决策顺序与报告

1. 原有 verified 哈希、题集隔离、协议、引用可见性及计长检查照常执行。可测量轨迹写入 normalized.jsonl。原有长度等拒绝原因优先。
2. 按 question_id 和 SEED 确定划分，再对范围内的合格候选执行质量规则。被过滤的候选不占同题名额。合格候选继续按原规则去重并按错误桶抽样。audit 统计的是去重前候选，不能直接用标记数推算最终训练行数。
3. `trajectory_quality.json` 与 manifest.json 的 `trajectory_quality_filter` 保存配置和汇总。counts 中 measured 是可测量候选数，in_scope 是指定划分内通过前置筛选的数量，flagged 是其中命中至少一条规则的数量，rejected 是实际因本过滤器排除的数量。matches 按规则累计，可重复计数。
4. `measurements.jsonl` 的 `trajectory_quality` 包含 metrics、flags、in_scope 和 rejected。metrics 对应各上限去掉 max_ 的名称，另含 unique_doc_count。范围外也保留指标和命中项。实际排除的记录写入 `rejected.jsonl`，其 rejection 为 `trajectory_quality_filtered`。关闭时不新增质量报告或字段。

20 次是便于隔离长尾的初始值，不能证明答案是否正确。引用收齐后可能仍需排除冲突，重复率也受检索器影响。这些指标不能验证文档是否支持结论，也不调用额外的语义 Judge。对版本歧义、证据不足或推理错误的短轨迹，可复核后使用 exclude_ids。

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

Plain/Beacon 的 DATASET_NAME 为 `nq-deepseek-trajectories`，DATASET_DIR 指向 04 输出。混合训练时也可在 01_evaluate 中填 mixed 实验的 TRAINING_RUN。默认 official-read，可切换为 official，沿用原 test；测试前核验 train 指纹与完整目标题集，OVERLAP=off 不关闭保护。评分/续测及端口配置见 40。

### NQ 测试集语义评分

在 Baseline、Plain 或 Beacon 对应的 `nq/sh/01_evaluate.sh` 中编辑下列参数。默认只生成。启用评分后始终保留 EM/F1，语义裁判默认关闭。对已有结果重评时，将 `SA_EVALUATION_DIR` 填为包含 `evaluation.json` 的评测根目录，无需重新生成。

```bash
export SA_SCORE_AFTER_GENERATION=true
export SA_JUDGE__LLM_JUDGE=true
export SA_JUDGE__JUDGE_BACKEND=local
export SA_JUDGE__JUDGE_MODEL=/models/Qwen3.5-4B
```

本地模式请填写实际裁判模型目录。使用 OpenAI 时改为 `openai` 并将模型改为 API 模型名（例如 `gpt-5-mini`），核对 `SA_JUDGE__JUDGE_URL`，在运行环境中设置 `OPENAI_API_KEY`。远程模式会向该端点发送问题、标准答案、别名和提取出的候选答案，可能产生费用。不要把密钥写进会归档的脚本。

裁判先用正反例预检，再对每个有效答案判定一次。匹配任一参考答案的语义即可得分。未完成、缺失和空答案直接记零。有效负例不重试，调用失败或标签无效最多尝试 `SA_JUDGE__JUDGE_ATTEMPTS` 次。仍无法判定时保留该题在分母中，记录空标签，标记评分未完成并报错。

查看评测目录下的 `scores/judge_*/results/`。汇总文件 `summary.metrics.json` 包含 `em`、`f1`、`llm_judge_accuracy`（均为 0 到 1）、`judge_errors` 和 `complete`。`per_question.json` 的 `judge_score` 和 `score_source` 记录逐题结果，`judge.jsonl` 保留裁判尝试记录。存在有效候选时，预检结果写入 `judge_preflight.json`。
