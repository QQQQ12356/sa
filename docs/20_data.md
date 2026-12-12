# 20 模型、训练数据与 benchmark 准备

新增 HotpotQA/NQ/TriviaQA/2Wiki 与 MuSiQue 的同级资源、选题、轨迹和混合流程，统一见 [多数据集核心手册](datasets/README.md)、[参数表](datasets/parameters.md) 和 [混合训练](datasets/mixing.md)。本页的旧编号入口继续保留。

MuSiQue **train 教师数据**使用 [28 MuSiQue 核心手册](28_musique_deepseek.md) 的 46–50 独立流程。46 按 `download-data → download-corpus → prepare → index` 准备固定候选段落池；已有兼容索引可用 `download-index`。47 默认选 3/4-hop，48 采集，49 判分，50 按完整长度和错误桶筛选。

HotpotQA **train 教师数据**使用 [27 HotpotQA DeepSeek](27_hotpotqa_deepseek.md) 的 42–45 独立流程；复用本页 32 已建好的 abstracts/BM25。42 只准备训练题并核查支持句，不改 dev 题和语料。

本地采集轨迹的 40 质量配方与 88 错误桶统计集中在 [26 轨迹质量](26_trajectory_quality.md)。默认关闭分桶抽样，RECOVERY_POLICY=exclude；按错误次数保留比例和历史 unknown 均有明确配置。

BrowseComp-Plus 同轮多调用的协议、计数、停止条件和兼容策略统一见 [24 工具调用](24_browsecomp_tool_calls.md)。所有方法默认支持，无需单独开关。

已有采集的失败次数优先级、状态库迁移及 87 离线预览见 [25 调度与迁移](25_collection_scheduling.md)，不影响训练 prepared 的协议和筛选规则。

教师轨迹来源 `browsecomp-plus-deepseek-trajectories` 的完整流程见 [22 轨迹采集与校验](22_trajectory_collection.md)：41 采集与 46 对齐的 search/open/find 浏览器轨迹；34–38 采集其他协议；六种采集模式均可选择 BM25 或 Qwen3-Embedding-8B；39 本地检验；40 计长和划分。索引和模型准备见 [35 检索手册](35_browsecomp_plus_dense.md)。切换检索器或索引来源须新建采集 PROFILE；原 BM25 数据保持默认设置即可续收。该来源与上游 browsecomp-sft 分开保存，不能互换数据身份。

36/37 默认采用原生教师 → 当前文本协议学生：TEACHER_PROTOCOL=native，将 schema 放入 API tools，保存原始调用与本地执行记录，再统一转换为原有 official 学生文本。使用新 PROFILE=flash_native_tools_v3，MAX_RECOVERABLE_TOOL_ERRORS 必须为 0；旧文本采集需显式设 text 并恢复旧 PROFILE。完整参数、提示词、转换、归档和兼容操作集中见 [23 official 教师](23_official_teacher.md)。

本文字段名称表示逻辑参数：SH 中普通变量加 `SA_` 前缀，例如 `MODEL_PATH` 对应 `SA_MODEL_PATH`；嵌套键用双下划线，例如 `TRAINING.max_length` 对应 `SA_TRAINING__MAX_LENGTH`。环境变量如 `HF_ENDPOINT` 不加前缀。实际可编辑名称、类型与默认值见 [60 参数](60_parameters.md)。

## 1. 准备模型

编辑 `scripts/data/sh/01_download_model.sh` 的 `REPO_ID`、`REVISION`、`MODEL_NAME` 和 `HF_ENDPOINT` 后运行：

```bash
bash scripts/data/sh/01_download_model.sh
```

程序将 revision 解析为实际 commit，保存至 `artifacts/models/<MODEL_NAME>/<commit>/`，保留文件摘要。将终端输出的本地目录填入所有预处理脚本的 `SA_MODELS` 及训练脚本的 `SA_MODEL_PATH`。二者使用完全相同的路径字符串。裁判模型可用同一下载脚本另取一个 `MODEL_NAME` 准备。

如果模型已在 Linux 本地，不必下载；直接填写真实目录。

## 2. 下载训练数据

| 数据身份 | 下载入口 | `SA_SOURCE` | 上游数据 |
|---|---|---|---|
| OpenSeeker | `scripts/data/sh/10_download_openseeker.sh` | `polar`，可改 `zephyr` | `PolarSeeker/OpenSeeker-v1-Data` / `Zephyr271828/openseeker_v1_sft` |
| Research | `scripts/data/sh/11_download_research.sh` | 固定 `research` | `AmanPriyanshu/tool-reasoning-sft-RESEARCH-OpenSeeker-v1-Data` |
| BrowseComp-Plus SFT | `scripts/data/sh/12_download_browsecomp_sft.sh` | 固定 `browsecomp-sft` | `AmanPriyanshu/tool-reasoning-sft-RESEARCH-grill-lab-browsecomp-plus-runs-data-cleaned-rectified` |

编辑 `REVISION` 和镜像设置，再运行选定文件：

```bash
bash scripts/data/sh/10_download_openseeker.sh
bash scripts/data/sh/11_download_research.sh
```

每个下载清单记录实际 commit、原文件大小与摘要、导出的全部 `jsonl_inputs`。Parquet 保留原件并导出 JSONL；后续通过清单读取所有 shard。已有相同 commit 的原始快照可续用，操作日志仍独立保存。

BrowseComp-Plus SFT 下载入口保留两个 Parquet 原件，清单通过 `parquet_inputs` 指向原件。预处理直接批量读取 Parquet，节省额外的 JSONL 导出空间。接入步骤与字段说明见 [BrowseComp-Plus SFT](21_browsecomp_sft.md)。

## 3. 预处理与划分

| 数据身份 | 入口 | 默认筛选 | 默认数据版本 |
|---|---|---|---|
| OpenSeeker | `scripts/data/sh/20_prepare_openseeker.sh` | `Correct`，观测不限 | `qwen35_L16384_s42` |
| Research | `scripts/data/sh/21_prepare_research.sh` | 正确性不限，有工具观测 | `qwen35_L16384_s42` |
| BrowseComp-Plus SFT | `scripts/data/sh/25_prepare_browsecomp_sft.sh` | 默认辅助分片，有工具观测，排除保护题 | `browsecomp_sft_planner_qwen35_L16384_s42` |

依次修改：

1. `SA_SNAPSHOT_DIR`：填写下载输出的 commit 目录。也可留空并用 `SA_INPUTS` 列出本地 JSONL/Parquet；二者互斥。
2. `SA_MODELS`：填写后续训练使用的 Linux 本地 tokenizer 路径；不会加载模型权重。
3. `SA_PROFILE`：选择新的数据版本名；改变来源、tokenizer、长度、筛选或划分时使用新版本。
4. `SA_MIN_LENGTH`、`SA_MAX_LENGTH`：限制完整轨迹 token 长度，超长整条过滤，禁止截断。
5. `SA_CORRECTNESS`、`SA_OBSERVATIONS`：按标签和工具观测筛选。OpenSeeker 与 Research 均支持 `Correct`、`Incorrect`、`any`；Research 默认仍为 `any`。
6. `SA_VAL_FRACTION`、`SA_TEST_FRACTION`、`SA_SEED`：默认约 96% / 2% / 2%，按问题哈希分组，避免同题跨集合。

```bash
bash scripts/data/sh/20_prepare_openseeker.sh
bash scripts/data/sh/21_prepare_research.sh
```

仅运行所需数据入口。结果位于 `artifacts/datasets/<dataset>/prepared/<PROFILE>/`，包含 `normalized.jsonl`、三个划分、拒绝记录、计长记录和 `manifest.json`。公开的 validation/test 问题优先保留原划分，实际比例为近似值。Research 保留轨迹不是独立 benchmark 标准答案。

Research 优先读取原始字段 `trajectory_correctness`，该字段缺失时兼容旧字段 `trajectory correctness`。OpenSeeker 读取 `trajectory correctness`。规范化统一保存为 `correctness`；筛选不重新判断答案对错。

| `SA_CORRECTNESS` | 保留条件 | 修改提示 |
|---|---|---|
| `Correct` | 标签精确等于 `Correct` | 区分大小写；缺失、空值或未知标签会被过滤 |
| `Incorrect` | 标签精确等于 `Incorrect` | 仅保留明确标记的错误轨迹；缺失标签不视为错误 |
| `any` | 不按正确性过滤 | 包含缺失/未知标签；仍应用长度、工具观测和去重规则 |

例如，仅保留 Research 的正确轨迹时，在 `21_prepare_research.sh` 中设置 `export SA_CORRECTNESS=Correct`，并填写新的 `SA_PROFILE`。若原始数据没有对应标签，筛选结果可能为空；可查看原预处理版本的 manifest.correctness、筛选计数及 rejected.jsonl。不要根据 demonstration_final_response 或 answer_source 推断正确性。

## 4. 可选：重新筛选

使用 `scripts/data/sh/22_select_openseeker.sh`、`scripts/data/sh/23_select_research.sh` 或 `scripts/data/sh/26_select_browsecomp_sft.sh`。设置父版本 `SA_PREPARED`、新 `SA_PROFILE`、`SA_TOKENIZER`、长度和筛选条件后直接运行。Research 二次筛选同样支持 `SA_CORRECTNESS=Correct/Incorrect/any`，使用父版本 normalized.jsonl 中已有的 correctness 标签。程序不重新分词，恢复公开划分并记录父版本。父版本只按预处理时的 tokenizer 计过长度；新增 tokenizer 必须重新预处理。

筛选结果不复制全量 normalized 文件；如要继续扩大/改变范围，应仍从拥有 normalized 文件的原始预处理版本筛选。保留父目录及其原始输入，保证公开划分可恢复。

如果旧版 Research 预处理未识别 `trajectory_correctness`，请使用相同原始数据和新的 `SA_PROFILE` 重新运行 `21_prepare_research.sh`，以重新读取标签。

## 5. 可选：混合 OpenSeeker 与 Research

先完成所需来源的预处理。任选 OpenSeeker、Research、BrowseComp-Plus SFT 中两个或三个来源。若两边需要不同的正确性或工具观测条件，先各自筛选，再把选好的两个目录填入 [24_mix_datasets.sh](../scripts/data/sh/24_mix_datasets.sh)。可使用原始 prepared 版本或 22/23 二次筛选产物。每个父目录需要 `manifest.json`、`train.jsonl`、`validation.jsonl` 和 `test.jsonl`。

| SH 变量 | 作用及修改提示 |
|---|---|
| `PYTHON_BIN` | Linux Python 解释器，默认使用当前环境中的 `python`。也可在启动前设为环境的 `bin/python` 绝对路径。 |
| `SA_OPENSEEKER_PREPARED` | OpenSeeker 父版本路径，来源可为 polar、zephyr 或 combined。留空跳过。 |
| `SA_RESEARCH_PREPARED` | Research 父版本路径，来源为 `research`。留空跳过。 |
| `SA_BROWSECOMP_SFT_PREPARED` | BrowseComp-Plus SFT 父版本路径，填写 25 或 26 的产物。留空跳过。 |
| `SA_PROFILE` | 输出版本名。调整父版本、比例、长度或 seed 后使用新名称。 |
| `SA_TOKENIZER` | 各父版本清单中共同的 tokenizer 键，须与训练的 `SA_MODEL_PATH` 一致。混合时比较计长身份与 tokenizer 指纹。 |
| `SA_MAX_LENGTH` | 完整轨迹 token 上限，正整数。超长整条排除。调高上限只能使用父划分里已有的轨迹。 |
| `SA_RATIO` | 按训练**轨迹数**指定各来源的非负整数比例，至少一项大于 0。按 OpenSeeker、Research、BrowseComp-Plus SFT 顺序填写，跳过空目录。例如 `1:1`、`1:0` 或 `2:0:1`。 |
| `SA_SEED` | 整数随机种子，控制无放回抽样和训练文件顺序。固定父文件、参数和 Python 环境时可复现。 |

```bash
bash scripts/data/sh/24_mix_datasets.sh
```

程序按问题文本归一化后的哈希处理跨源重合，优先级为 `test > validation > train`。同一问题只保留最高优先级划分内的轨迹。即使高优先级轨迹超长，同题的低优先级轨迹也会被排除。保留下来的验证和测试轨迹全量写出。比例为 0 的来源不贡献训练样本，允许其训练文件为空；仍校验其清单和 tokenizer，并保留其验证/测试题的隔离约束。若要完全移除某来源，清空对应目录并省略比例项。

训练集仅根据正比例来源计算约分后可组成的最大整数批次，正比例来源不足以形成一批时会报错。例如可用量为 101 / 40，比例为 `2:1` 时输出 80 / 40 条，`1:0` 时输出 101 / 0 条。比例约束样本数，各来源 token 占比会随长度分布变化。

输出为 `artifacts/datasets/mixed/prepared/<PROFILE>/`，包含三个划分和 `manifest.json`。清单记录父目录及文件摘要、目标比例、实际训练样本数之比、各划分的来源样本数及 token 数，以及跨划分冲突和超长排除数。混合沿用父版本中已保存的轨迹和计长，保留每条轨迹的 system 与工具定义。

训练时编辑对应方法的 `scripts/plain/sh/11_train_research.sh` 或 `scripts/beacon/sh/11_train_research.sh`，设置 `SA_DATASET_NAME=mixed`、`SA_DATASET_DIR` 为输出目录、`SA_MODEL_PATH` 为混合时的 tokenizer 键，并把 `SA_TRAINING__MAX_LENGTH` 设为至少等于混合上限。实验存放在 `artifacts/experiments/<方法>/mixed/`。评测时填写该实验的 `SA_TRAINING_RUN`。Beacon 若使用训练提示词，再通过 `SA_PROMPT_DATA` 选择具有统一 system 和工具定义的规范化 JSONL，例如确认提示词一致的一个父版本训练文件。详见 [checkpoint 评测](33_checkpoint_evaluation.md)。

## 6. 可选：检查数据

使用 `scripts/tools/sh/80_dataset_report.sh` 浏览 prepared、DeepSeek 采集/检验目录或单个 JSONL，默认 `SPLIT=auto`。报告用法和参数集中见 [22 HTML 轨迹报告](22_trajectory_collection.md#8-html-轨迹报告)，输出位于输入目录或文件父目录的 `reports/`。HTML 只展示选取的数据，不重新判分或分词；完整计长分布和筛选计数仍以原 manifest.json 为准。

## 7. 准备 BrowseComp

编辑 `scripts/data/sh/30_prepare_browsecomp.sh` 的 `SA_VERSION`、镜像和可选 `SA_CSV`，保持 `SA_PHASE='download'` 后运行：

```bash
bash scripts/data/sh/30_prepare_browsecomp.sh
```

题目从官方加密 CSV 解密，生成 `questions.jsonl` 及来源清单；OpenSeeker 工具固定至代码声明的 commit，保存在该 benchmark 版本的 `vendor/OpenSeeker/`。BrowseComp 使用在线搜索，不建立本地语料索引。

## 8. 准备 BrowseComp-Plus

使用 `scripts/data/sh/31_prepare_browsecomp_plus.sh`。对齐官方检索资产的默认版本是 `v2`，三个阶段使用同一个 `SA_VERSION`。

| 执行顺序 | 修改 `SA_PHASE` | 行为 |
|---|---|---|
| 1 | `download` | 下载官方题目、独立语料、预建 Lucene BM25、原生浏览器高亮 JAR 和评测资产。 |
| 2 | `prepare` | 验证 Parquet 快照，解密题目和答案，解析文档标题与正文，合并官方 qrels。 |
| 3 | `index` | 建立按原始 docid 读取正文的 SQLite 文档库。正式 BM25 排序使用第 1 步的 Lucene 索引。 |

每次编辑一个阶段后执行同一文件：

```bash
bash scripts/data/sh/31_prepare_browsecomp_plus.sh
```

首次下载时，`SA_QUERY_REVISION`、`SA_CORPUS_REVISION` 和 `SA_INDEX_REVISION` 留空会解析各自仓库的 `main`。后续下载复用 `assets.json` 中的 commit；也可在首次下载前填写用于对照的 commit。这三项和分片 SHA256 会随准备产物记录。对齐测试应使用完整的 830 题和 100,195 篇文档。Lucene 文件位于 `raw/indexes/bm25/`。

Baseline/Plain 原生浏览器使用 `raw/lucene/` 中的 Lucene 9.9.1 高亮模块。已有 `v2` 资产时，可重跑同版本的 `download` 补齐这三个文件。31 会复用已有快照 commit。

题目 Parquet 只读取 `query_id`、`query` 和 `answer`，语料 Parquet 只读取 `docid`、`url` 和 `text`。预处理以原始 docid 关联官方 qrels，模型生成时接收题目，通过工具访问文档。已有 `v1` 或自定义数据目录的 SQLite FTS5 BM25 仍可用于原流程。自定义路径用 `SA_DATA` / `SA_CORPUS` 指定；题目已解密时设 `SA_DECRYPTED=true`。切换检索索引后需重新生成预测。

BrowseComp-Plus 的 Qwen3-Embedding-8B 资产和测试配置见 [向量检索准备](35_browsecomp_plus_dense.md)。

## 9. 准备 HotpotQA

使用 `scripts/data/sh/32_prepare_hotpotqa.sh`，同样按 `download → prepare → index` 分三次编辑并运行：

```bash
bash scripts/data/sh/32_prepare_hotpotqa.sh
```

使用 fullwiki dev 题目与独立维基摘要语料，校验官方语料 MD5。程序不会将题目提供的候选 context 作为检索语料，也不会将答案或 supporting facts 注入模型提示词。本地小语料结果会标记为非正式全量语料。

`SA_VERSION` 决定写入 `artifacts/benchmarks/hotpotqa/<版本>/` 的目录名。完成索引后，把该目录填入 [三种方法各自的 47 号脚本](37_hotpotqa_vllm.md)。修改 `SA_TITLE_WEIGHT` 建索引时，评测的 `SA_GENERATION__TITLE_WEIGHT` 使用相同值。

## 10. 复用规则

三种方法共享同一 benchmark 版本，保证题目、语料和索引一致。数据目录禁止覆盖；操作失败后保留日志，原始下载可重试，部分 prepared/index 建议保留后改用新版本重建。进入训练与测试前，把生成的准确目录填入方法脚本。
