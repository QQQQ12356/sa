# 26 轨迹质量筛选、错误桶统计与拟合评测

MuSiQue 教师轨迹的 50 号 SFT 入口使用本页相同的错误桶、完整计长和分组划分规则，来源为 `musique-deepseek-trajectories`。训练题选择用 47，最终长度/错误桶选择用 50；参数与证据边界见 [28 MuSiQue](28_musique_deepseek.md)。

HotpotQA 教师轨迹的 45 号准备入口使用同一错误桶和完整计长规则，来源为 `hotpotqa-deepseek-trajectories`。其支持句覆盖、引用验证与答案判分边界见 [27 HotpotQA DeepSeek](27_hotpotqa_deepseek.md)。

本文集中说明 40 prepare 的质量配方、88 错误桶统计、训练后评测的题目范围。采集与检验主流程见 [22](22_trajectory_collection.md)，原生教师转换见 [23](23_official_teacher.md)，工具错误反馈见 [24](24_browsecomp_tool_calls.md)，整题重试及数据库迁移见 [25](25_collection_scheduling.md)。

## 1. 先选择要回答的问题

| 目标 | 入口与设置 |
|---|---|
| 模型是否学会了训练题 | Plain/Beacon 对应协议的 46/48/49，`OVERLAP=train` |
| 模型在未训练题上的效果 | 同一入口，`OVERLAP=filter` |
| 完整题集与训练/非训练分组分数 | 同一入口，`OVERLAP=off` |
| 控制轨迹内工具调用质量 | 40，`ERROR_METRIC=tool_recovery` |
| 减少首次答对题、保留多次答错后成功的题 | 40，`ERROR_METRIC=incorrect_count` |
| 查看每个错误桶的数据量、保留量、正确率 | `scripts/tools/sh/88_trajectory_bucket_report.sh` |

采集来自 benchmark 题目；教师最终答对的题不一定代表完整题集。使用这些题训练后，排除训练题会改变剩余题目的难度分布。`train` 是拟合诊断，`off` 是混合题集统计，`filter` 才排除实际训练重合题。三种结果都记录范围，比较不同训练配方时还需固定共同题目清单，见 [32](32_browsecomp_plus_vllm.md#7-从-plain-导出固定题目清单对齐-baseline)。

## 2. prepare 参数与默认行为

编辑 `scripts/data/sh/40_prepare_browsecomp_plus_trajectories.sh`，然后运行：

```bash
bash scripts/data/sh/40_prepare_browsecomp_plus_trajectories.sh
```

脚本不接受追加命令行参数。每次选择新 `PROFILE`，拒绝覆盖旧 prepared；修改配方后重新运行 40，再用新 prepared 训练；通用二次筛选器拒绝该来源，以免绕过抽样与监督契约。INPUTS 仍必须是完整本地检验的 verified.jsonl，来源、模式、complete 和 SHA256 检查继续生效；最终答案判错或未知的轨迹不会因分桶设置被放入训练。

| 参数 | 类型 / 默认值 | 含义及边界 |
|---|---|---|
| `ERROR_METRIC` | str / `tool_recovery` | 错误计数口径，见下节；每次配方选择一种 |
| `ERROR_KEEP_RATIOS` | JSON object / `{}` | **桶内保留比例**。`{}` 关闭分桶抽样；显式配置时未列出的桶保留 0。值为有限数，范围 [0,1]，不接受布尔值 |
| `ERROR_SAMPLE_SPLITS` | JSON list / `["train"]` | 应用分桶比例的划分；可选 train、validation、test，非空且不可重复。其他 split 保留所有通过基础校验的轨迹 |
| `SAMPLE_SEED` | int / `42` | 桶内排序抽样种子；独立于原有 `SEED` |
| `RECOVERY_POLICY` | str / `exclude` | `exclude` 排除带工具错误恢复反馈的轨迹；`mask` 接纳通过重验的恢复轨迹，并屏蔽非法调用轮的损失 |
| `SEED` | int / `42` | 原有按 question_id 哈希划分 train/validation/test 的种子。改变 SAMPLE_SEED 不改变同题所属 split |
| `VAL_FRACTION` / `TEST_FRACTION` | float / `0.02`、`0.02` | 原有哈希区间比例，均非负，和小于 1；小样本可能没有 validation/test |
| `MIN_LENGTH` / `MAX_LENGTH` | int / `1`、`16384` | 完整轨迹 token 范围；先计长、过滤再抽样，超长不截断 |
| `INPUTS` / `PROFILE` / `MODELS` / `WORKERS` | 见 [22](22_trajectory_collection.md#5-校验与训练准备参数) | 检验输入、新版本名、训练 tokenizer 列表和 CPU 计长进程数 |

所有新参数使用 `SA_` 环境变量前缀，如 `SA_ERROR_METRIC`。默认 `{}` + `exclude` 保持原有质量规则；同题候选的选择和输出顺序现在固定，不依赖输入排列。

### 2.1 四种错误口径

| ERROR_METRIC | 计数对象 | 依据 |
|---|---|---|
| `tool_recovery` | **当前轨迹内**收到的工具调用恢复反馈数 | 重验每条 `tool_call_error` 及其前一条非法 assistant 调用；若声明 recovered_tool_errors，必须与反馈数一致 |
| `incorrect_count` | **当前整题尝试之前**，完整生成后被裁判判错的尝试数 | 冻结的 error_history |
| `collection_fail_count` | 当前尝试之前，归档为 failed 的采集尝试数 | 冻结的 error_history，可能含格式、预算、执行或服务失败 |
| `failure_count` | incorrect_count + collection_fail_count | 冻结的 error_history；适合控制综合采集难度，不能直接解释为语义答错次数 |

`tool_recovery` 只统计明确的协议恢复反馈。当前非零反馈主要来自 official/official-read 的 `TEACHER_PROTOCOL=text`；native 仍要求 MAX_RECOVERABLE_TOOL_ERRORS=0。浏览器返回无效游标等错误观测不等于此计数，不能通过搜索文本中的 error 字样估算。没有恢复反馈的已知协议轨迹在此口径为 0。

`collection_attempt - 1` 不代表答错次数。没有归档结果的中断 claim、裁判请求重试、同一结果反复判分都不能直接累加为答错。

### 2.2 历史快照与 unknown

新采集结果保存 `error_history`：版本 attempt-history-v1、before_attempt、逐次历史 outcomes、counts、complete 和 outcomes_sha256。只包含当前尝试之前的结果；后来继续采集不会修改已导出的 verified 输入。

39 对没有快照的旧轨迹，在 collection lock 内读取 state.sqlite 的**内存副本**并补充快照，不修改原数据库或原轨迹文件。若原始数据没有数据库，则不能补造历史；已有快照也不会被最新累计计数覆盖。旧数据可重新运行 39 生成新的检验目录，再用新 verified 运行 40。

前序尝试必须具有连续编号、归档结果与有效判定，才将历史计数视为精确值；缺少尝试、缺少判定、旧历史只有保守下界时，三个历史指标均为 null，进入 `unknown` 桶。首次尝试有有效编号 1、无前序结果时，历史计数为 0。prepare 会核对快照指纹、编号和计数是否一致。

`unknown` 的保留行为由比例控制：显式配方中配置 `"unknown":0` 表示过滤，`"unknown":1` 表示保留；未配置也按 0。关闭抽样或不在 ERROR_SAMPLE_SPLITS 中时仍保留合格 unknown 样本，并在统计中单列。

### 2.2.1 89：将旧 unknown 历史计数显式按 0 兼容

如果已决定把旧轨迹缺失的历史计数统一视为 0，使用 `scripts/tools/sh/89_assume_legacy_error_zero.sh`。这是用户指定的兼容假设，不是恢复出了真实的 0 错误历史。普通 39/40/88 流程仍不自动把新 unknown 变为 0。

编辑 SH：

```bash
# 填刚才 88 统计的旧 prepared 目录，也可填写完整检验或采集目录。
export SA_DATASET_DIR=artifacts/datasets/browsecomp-plus-deepseek-trajectories/prepared/你的旧PROFILE
# 新输出为输入目录旁边的这个目录，已有目录拒绝覆盖。
export SA_PROFILE=legacy_assumed_zero_v1
export SA_REASON='旧轨迹缺少完整历史错误标注，按用户指定统一将未知历史计数视为 0。'
```

在仓库根目录运行：

```bash
bash scripts/tools/sh/89_assume_legacy_error_zero.sh
```

| 参数 | 默认 | 含义 |
|---|---|---|
| DATASET_DIR | 必改的 prepared 示例目录 | 支持本地采集来源的 prepared、完整 judgments/<run>、采集目录或其中的 JSONL；传单个 JSONL 时按它所在阶段处理同目录标准文件 |
| PROFILE | legacy_assumed_zero_v1 | 新输出目录名，与输入目录并列；不可覆盖原目录或已有输出 |
| REASON | 旧轨迹缺少标注，按用户指定视为 0 | 非空，保存到被处理行和迁移清单，明确假设来源 |

处理规则：

- 将三项历史计数均未知的记录标为 `incorrect_count=0`、`collection_fail_count=0`、`failure_count=0`。已有完整历史或已有明确缓存计数的记录保持原样；部分指标已有数字时也不强行覆盖。
- 工具恢复次数继续根据真实反馈验证，已有 tool_recovery=1 等不会被清零。非法反馈或损坏的已知历史不会通过本脚本绕过校验。
- 被处理行增加 `legacy_error_assumption`，包含版本 legacy-assumed-zero-v1、原因、原文件 SHA256、原行号和原历史指纹。原 error_history、collection_attempt、消息、工具参数顺序及答案判分保留，不伪造 complete=true 或“首次尝试”。
- 40 的 error_counts 会识别该标记并重新计算兼容值，因此不是只改 88 的显示。以后补入完整真实历史时优先使用真实计数；不完整历史若被更改，旧假设指纹失效，需重新明确处理。
- 只生成新副本，不改输入文件和 state.sqlite。旧训练实验继续引用自己的原数据指纹，不能通过替换原文件来修改历史实验。

不同输入阶段的后续步骤：

| 输入 | 新输出与下一步 |
|---|---|
| prepared | 复制 train/validation/test、normalized、measurements、rejected 中存在的文件；保留实际划分、选题顺序与已有抽样结果。把 88 的 DATASET_DIR 改为新目录即可统计；仅修正标注时不需要模型/tokenizer/API |
| 完整检验目录 | 复制并标注 verified/scored，校验原 SHA256 后更新新 manifest 的文件摘要，保留裁判判定和 complete；将 40 的 INPUTS 指向新 verified，另设新 PROFILE 后重新 prepare |
| 采集目录 | 导出新的 trajectories/failures 与 collection 身份快照，可在新目录运行 39 → 40；**不复制数据库，该副本用于判分，不用于续收**。继续采集仍使用原目录；未来新采集轨迹不会自动套用旧假设 |

prepared 的 measurements 可用时，重新统计 error_buckets.json；旧格式缺少 split 时从实际划分文件恢复保留题的归属。没有 measurements 时不保留过时的聚合摘要，88 仍可直接统计新的 split 文件。旧摘要另存 original_error_buckets.json。由于仅改标注而没有重做配额，摘要记 `selection_preserved=true`、`ratio=null`；若希望按改后的桶重新抽样，应从标注后的 verified 运行 40。

输出 `legacy_zero.json` 保存原 manifest/文件指纹、新文件指纹及每个文件的 rows、annotated、unchanged 数量。train/normalized 等可能包含同一条轨迹，按文件统计不能直接相加当作唯一题数。重复处理已标注副本不会重复添加假设。

88 在 JSON/CSV 和控制台中增加 `legacy_assumed_count`。例如旧 train 有 329 条且历史计数全部缺失，处理后使用 ERROR_METRIC=incorrect_count，会看到 train/0 的 count=329、legacy_assumed_count=329，train/unknown 的 count=0。准确率、EM/F1 仍来自原有判分，不会因改标注而提高。

### 2.3 桶与配额

桶名支持 `"0"`、`"1"` 等非负整数，最多一个 `"K+"` 尾桶，以及 `"unknown"`。例如 `"3+"` 表示 >=3；`"1"` 与 `"1+"` 不可同时出现，`"2+"` 与 `"3+"` 不可同时出现。不接受负数、前导零或其他拼写。

每个 split 分别对各桶的合格去重候选计算：

```text
保留数 = floor(本桶合格题数 × 本桶保留比例)
```

使用十进制配额运算，避免 100×0.29 因浮点误差变成 28。按 SHA256(SAMPLE_SEED:question_id) 排序后取配额；不会有放回重复采样。小桶比例大于 0 仍可能向下取整为 0。

该比例不是最终数据组成比例。例如 0 错误 1000 条、1 错误 200 条，分别保留 100% 与 50%，最终为 1000 条和 100 条。

顺序为：输入/协议/答案校验 → 计长与长度筛选 → 同题去重 → 按 SEED 确定 split → 每个 split 内按桶抽样。对同题多个合格候选，优先少恢复错误的轨迹，再按完整内容 SHA256 决定。轨迹正文存入临时 SQLite，完成或异常退出时关闭并删除临时文件，避免把全部正文放入内存。各 split 按稳定题目顺序写出；相同输入内容、参数、种子下，改变文件排列或 WORKERS 不改变最终 split 内容。

### 2.4 含恢复反馈轨迹的监督

`RECOVERY_POLICY=mask` 保留非法调用及真实反馈作为上下文，重验错误记录，只对非法 assistant 轮正文与结束标记设置 labels=-100，损失分段也标为 ignore；后续合法调用、推理与最终正确回答仍被监督。输入 token 不删除、不截断。

prepared manifest 的 error_sampling.supervision 和逐条 recovery_supervision 保存 mask-invalid-tool-calls-v1。训练数据加载器核对两者并重新验证反馈，Plain/Beacon 使用相同标签。默认 exclude 沿用旧拒绝理由 recovered_tool_errors_excluded_from_training。仅设置非零桶比例而不把 exclude 改为 mask，仍会排除带恢复反馈的轨迹。

## 3. 推荐配方

### 3.1 控制工具恢复错误

适用于确实包含 official text 恢复反馈的数据：

```bash
export SA_ERROR_METRIC=tool_recovery
export SA_ERROR_KEEP_RATIOS='{"0":1.0,"1":0.5,"2":0.2,"3+":0.0,"unknown":0.0}'
export SA_ERROR_SAMPLE_SPLITS='["train"]'
export SA_SAMPLE_SEED=42
export SA_RECOVERY_POLICY=mask
```

0 错误全部保留，1 次保留一半，2 次保留五分之一，>=3 过滤；validation/test 保留全部合格轨迹。若需要所有 split 使用同一规则，将 ERROR_SAMPLE_SPLITS 改为 `["train","validation","test"]`。

### 3.2 减少容易首次答对的题

```bash
export SA_ERROR_METRIC=incorrect_count
export SA_ERROR_KEEP_RATIOS='{"0":0.5,"1":1.0,"2":1.0,"3+":1.0,"unknown":0.0}'
export SA_ERROR_SAMPLE_SPLITS='["train"]'
export SA_SAMPLE_SEED=42
export SA_RECOVERY_POLICY=exclude
```

仅对具有完整历史快照的题做配比；当前保留轨迹仍须最终判对。先用 88 检查 unknown 占比，必要时重新运行 39。

## 4. 88 错误桶统计

编辑 `scripts/tools/sh/88_trajectory_bucket_report.sh` 后运行：

```bash
bash scripts/tools/sh/88_trajectory_bucket_report.sh
```

不加载 tokenizer/模型，不调用 API，不重新判分。报告归档到输入目录或单个文件父目录的 `reports/error_buckets_<run>/`，保存 JSON、UTF-8 BOM CSV、参数、脚本与日志。

| 参数 | 默认 | 含义 |
|---|---|---|
| `DATASET_DIR` | 必改的 prepared 示例目录 | prepared、采集、检验目录或单个 JSONL |
| `SPLIT` | `all` | prepared 合并 train/validation/test；采集合并 trajectories/failures；检验只读 scored，避免与 verified 双计数。也可选单个 train、validation、test、normalized、rejected、scored、verified 等 |
| `ERROR_METRIC` | `tool_recovery` | 与 40 相同四种计数口径；不会改变数据 |
| `BUCKETS` | `["0","1","2","3+","unknown"]` | 报告分桶，不是保留比例；不重叠，未被尾桶覆盖的数值以单独桶显示 |
| `SCORE_DIR` | 空 | 可选，指向 `scores/<run>`、其 results/ 或恢复评分目录；读取 per_question.json 或 judge.jsonl |

DATASET_DIR 中的逐条统计与现有 prepare/error_buckets.json 会同时归档。**准备阶段摘要保留它自己的 metric/配方**；若报告 ERROR_METRIC 不同，二者不是同一分桶，不应混加。

- 数据统计：按输入文件/split 与错误桶，展示数量、可用裁判结果、正确数、unknown、完整性及已有 EM/F1。
- 准备统计：每桶原始输入数、协议/答案无效数及理由、各 split 的长度拒绝/重复数、合格数、抽样过滤数和最终保留数。
- 模型结果：按 benchmark_question_id（缺少时用 id）连接已有评分，展示每桶题数、正确数、判定数、unknown 和准确率；已有检索指标也会汇总。
- 找不到对应轨迹的评分题继续计入 unknown 桶，并记录 unmatched_score_questions；不会静默减少分母。同题在所选数据中有冲突桶时拒绝统计，应先选择唯一轨迹。
- 失败或空生成按原评分为错误；裁判失败保留 unknown，仍在分母中，complete=false。空桶无准确率；retrieval-only 不输出答案准确率。

verified 中所有 teacher judge_score 本来就为 1，因此数据的正确率不能解释为训练后模型效果。需要查看模型表现时填写 SCORE_DIR。模型报告只统计提供的评分文件覆盖范围；恢复评分的覆盖率仍需结合 recovery.json 查看。

## 5. 评测 OVERLAP 与结果范围

| OVERLAP | 范围 | 约束 |
|---|---|---|
| `filter` | 排除与实际训练输入匹配的题 | 精确与已有模糊匹配规则均参与排除 |
| `off` | 保留完整题集或显式固定清单 | 指定训练实验时仍生成审计和训练/非训练分组 |
| `train` | 只保留实际训练原题 | 必须有 TRAINING_RUN；精确文本/原题哈希识别，不把仅模糊相似的题当作训练原题 |

`OVERLAP_THRESHOLD` 保持默认 0.30，范围 (0,1]，只影响已有四词片段改写匹配；不改变精确原题身份。实际选题先应用模式，再 LIMIT；固定 QUESTION_SELECTION 与所选模式不兼容时明确报错，不静默删题。baseline 无训练实验，不能用 train。

新评测对所有训练实验的 BrowseComp/BrowseComp-Plus 生成 overlap.json，核验实际 train.jsonl 的训练时 SHA256。报告包括 mode、train_ids、excluded_ids、匹配方式和训练/题集指纹。validation/test、原始 verified 中未进入实际 train 的题不计作训练题。

评分 summary.metrics.json 的 training_overlap.groups 包含 all、train、non_train，每组给出 count、correct、judged、unknown、accuracy、complete；按实际评分的题集计算，无样本的组 accuracy=null。检索诊断不生成答案准确率。off 的全量分数包含训练题，不能当作独立泛化成绩。

正式完整续测沿用同一模式、审计文件、阈值、训练文件指纹与固定题目清单；更换范围须创建新评测。旧 filter 审计没有 mode 时仍按 filter 读取；旧 off 评测没有审计时允许保留旧口径续测，不补算历史分组。中断恢复评分也读取归档审计，支持三种模式。

## 6. 产物与验证

| 文件 | 含义 |
|---|---|
| `prepared/<PROFILE>/error_buckets.json` | 40 配方和各阶段错误桶计数 |
| `prepared/<PROFILE>/manifest.json` | error_sampling 监督/抽样契约、error_buckets 摘要、检验来源与原有 tokenizer 指纹 |
| `measurements.jsonl` | 每条输入的错误计数与拒绝原因；合格计长行另含 split、bucket、长度与调用统计 |
| `rejected.jsonl` | 无效、长度不合格、同题重复和桶内未选中的原因；基础校验失败可能没有 split |
| `train/validation/test.jsonl` | 最终训练输入，附 error_counts 与 error_sampling；恢复行附监督版本 |
| `normalized.jsonl` | 基础校验成功、已计长的全量轨迹；仍可能包含最终过滤或去重的候选 |
| `reports/<run>/error_buckets.json/.csv` | 88 数据/准备/模型分组报告；JSON 是完整结构，CSV 用 stage 分类 |
| `evaluation/.../overlap.json` | 评测选题范围和实际训练重合审计 |

针对性验证：

```bash
python -m pytest -q tests/test_legacy_trajectory_zero.py tests/test_trajectory_quality.py tests/test_tool_call_recovery.py tests/test_trajectory_collection.py tests/test_browsecomp_sft.py tests/test_question_selection.py tests/test_browsecomp_plus_recovery.py tests/test_experiment_contracts.py tests/test_shell_config.py
```

测试覆盖配方校验、十进制配额、去重与顺序稳定性、原始 token 保留、非法轮损失/分段屏蔽、历史快照与 unknown、三种选题、错误桶模型分数及新入口参数。真实 API、模型权重、索引和 GPU 流程仍在 Linux 实验环境验证。
