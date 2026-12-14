# 40 测试配置

前置：[环境](10_environment.md)、[训练](30_training.md)和[数据集](datasets/README.md)。本页维护生成、评分、检查点、续测与对照；字段全集见[60 参数](60_parameters.md)。

## 1. 方法与入口

| 方法 | 模型配置 | 推理方式 |
|---|---|---|
| Baseline | 原始本地 Qwen3.5-4B MODEL_PATH，不接受 TRAINING_RUN/CHECKPOINT | 本机 vLLM |
| Plain | 同方法 TRAINING_RUN，可选 CHECKPOINT | 本机 vLLM |
| Beacon | 同方法 TRAINING_RUN，可选 CHECKPOINT；压缩配置来自权重 | cu126 本地模型，可多 GPU 副本 |

五个 QA 入口：`scripts/<method>/<dataset>/sh/01_evaluate.sh`。混合训练也填写 mixed 实验的 TRAINING_RUN，分别在各数据集测试。BrowseComp-Plus 的 46/48/49/50/51 及旧 HotpotQA 的 47 见数据集文档，不混用提示词或评分方式。

新 QA 默认 official-read，固定 top-5/512 和完整历史。采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](60_parameters.md#get-document)。检索默认 BM25，[NQ 可选 DPR](datasets/nq.md#dpr)。与采集使用相同提示词，PROMPT_DATA 留空。运行前确认 BENCHMARK_DIR、片段 tokenizer、模型与训练来源。采集和三方法测试使用同一官方资源版本/索引；DPR 使用独立的 Wiki-DPR 正文库和文档 ID。开启读取时 get_document 返回当前索引段的完整正文，官方长文默认已按 1024 词固定分段。语料来源/范围变化应分别报告。

## 2. 生成与评分

先编辑 SH，以 Plain NQ 为例，两个终端执行：

```bash
# cu126客户端环境，SA_VLLM_BIN指向独立服务环境wrapper
bash scripts/plain/nq/sh/01_evaluate.sh serve 8020
# 服务就绪后，在另一终端运行
bash scripts/plain/nq/sh/01_evaluate.sh
```

端口必须出现在该 SH 的 GENERATION__VLLM_URLS 中；客户端与服务的模型、名称、上下文配置一致。Baseline 以其脚本端口为准。Beacon 不运行 serve，直接执行 SH。服务环境和 wrapper 见[10](10_environment.md)。

| 模式 | 设置 | 输出 |
|---|---|---|
| 仅生成 | EVALUATION_DIR 空、SCORE_AFTER_GENERATION=false | predictions.jsonl |
| 生成并评分 | EVALUATION_DIR 空、SCORE_AFTER_GENERATION=true | 生成后建立 scores 子目录 |
| 单独评分 | EVALUATION_DIR 指向成功评测根目录 | 核验原预测/manifest，新建评分记录 |

新 QA 默认 greedy、32,768 上下文、每轮 8,192 新 tokens、200 轮/200 工具调用；旧入口以其 SH 为准。首次 LIMIT=1–5、VLLM_CONCURRENCY=1，确认后扩大。LIMIT=-1 为全量，0 不是全量。

## 3. 预算与公平对照

| GENERATION 字段 | 语义 |
|---|---|
| max_context | 每轮输入+输出预算，Beacon 按压缩前输入检查 |
| max_new_tokens / max_turns | 单轮输出 token / 单题 assistant completion 数 |
| tool_count | 累计工具调用对象数；同轮多个分别计数，超预算整批拒绝 |
| max_tool_tokens | 文本协议每条工具响应上限，超限结束；浏览器使用其字符策略 |
| topk / snippet_tokens / read_tokens | 返回数、片段/通用正文预算；official 固定 5/512，get_document 返回完整正文，不按 read_tokens 截断 |
| observation_window | 历史观测保留；新 QA/official 固定 0，与压缩时机分开 |
| decoding / temperature / top_p | greedy/sample 及相应采样设置 |
| repetition_penalty / presence_penalty | 重复/出现惩罚，后者[-2,2]、0 关闭；默认以 SH 为准 |
| generation_seed | 随机种子；仍须固定同题和预算 |
| num_workers | Beacon 本地副本数；vLLM 路径固定 1，由 VLLM_CONCURRENCY 控制并发 |

固定题目 ID/顺序、模型版本、提示词日期/协议、读取能力、语料/索引、预算与解码参数。相同 LIMIT 不保证各自筛选后同题。BrowseComp-Plus、NQ、TriviaQA、HotpotQA、2WikiMultiHopQA 和 MuSiQue 均可用`86_question_selection.sh`：ACTION=export，每次从一个成功的 Plain/Baseline 的 SOURCE_EVALUATION_DIR 导出 OUTPUT_FILE（按 evaluation.json 自动识别数据集，仅含有序 ID 和来源校验信息，不含题干或答案）。在同一题库的目标评测脚本中填写 SA_GENERATION__QUESTION_SELECTION，设置 SA_GENERATION__LIMIT 为正整数或 -1；完成后 ACTION=compare，以 Plain 为源，指定 SOURCE/TARGET_EVALUATION_DIR 核对同题同序。脚本完整路径为`scripts/tools/sh/86_question_selection.sh`。

### 固定问题清单分批续测

首次运行将 `SA_RESUME_FROM` 和 `SA_EVALUATION_DIR` 留空，`SA_GENERATION__QUESTION_SELECTION` 填 86 导出的同题库 JSON。假设文件有 1000 题，先设 `SA_GENERATION__LIMIT=100`。成功完成后，在同一个评测脚本中调整以下字段。

```bash
export SA_RESUME_FROM='上次成功评测的根目录'
export SA_EVALUATION_DIR=''
export SA_GENERATION__QUESTION_SELECTION='artifacts/selections/nq_1000.json'
export SA_GENERATION__LIMIT=500
```

程序复用前 100 份预测，只生成后 400 份。下次改用最新的 500 题评测目录，设 `LIMIT=-1` 即可完成余下题目。正数表示累计上限，超过清单长度时取全部。没有新增题目时拒绝续测。已完成的评测目录保持不变。

也可换成另一份同题库清单。程序保留旧评测实际完成的 ID 顺序，依次追加新文件中尚未测试的 ID，最后应用累计上限。例如已测 [A, B]，新清单 [B, D, A, C]，LIMIT=3 时只新增 D。旧文件未测的题目只有在新文件也列出时才会加入。单份文件内部不允许重复 ID。默认选题起跑的评测仍不能改用固定清单续测。模型、题库指纹、检索索引、生成参数和训练隔离规则仍须一致。

#### 没有新清单时自动补题

上一轮已成功完成固定清单中的 40 题时，可在同一评测脚本内这样设置，无需原始 JSON。

```bash
export SA_RESUME_FROM='上一轮40题的评测根目录'
export SA_EVALUATION_DIR=''
export SA_GENERATION__QUESTION_SELECTION=''
export SA_GENERATION__LIMIT=100
```

程序保留 40 题的原顺序和预测，沿用旧评测的重合筛选范围，按题库默认顺序跳过已测 ID，再取前 60 道未测题。若旧清单只测了一部分，留空不会优先补旧清单的剩余题目。要继续按旧清单顺序测试，请显式填写该清单路径。可用题目不足时取全部，有效题目已用完或目标数不大于已测数时拒绝续测。

自动补题的 `question_selection.json` 只保存本轮累计实际选中的 ID。下一轮将 `SA_RESUME_FROM` 改为新评测目录，继续留空清单并提高 LIMIT，或设为 -1 补完所有可用题目。其他模型可直接使用归档的清单复现相同顺序。

显式指定清单时，新评测的 `question_selection.json` 保存合并后、截取前的清单。需要合并时还会保存原始输入 `incoming_selection.json`。重新评分读取本次归档和原 LIMIT。跨模型对照请使用同一份合并清单和相同 LIMIT，或用 86 从已完成的 Plain/Baseline 评测导出实际选题。核对 `results/manifest.json` 中的 `selected_ids`、`resume.reused` 和 `resume.newly_generated`。

<a id="isolation"></a>

## 4. 隔离与指标

新 QA 按原发布的独立 test，或没有公开有答案 test 时的 dev 评测；只从原 train 采集。prepared 内轨迹 validation/test 是原 train 示范的拟合划分，不是独立 benchmark。

新 QA 强制核验训练时保存的 train SHA256，并检查实际训练题与完整目标 held-out 的同题重合。OVERLAP=off 或 LIMIT 较小也不能绕过；文件变化/同题重合直接报错。MuSiQue 评测还会合并训练 SFT 内嵌的关联规则与目标 benchmark 的官方种子清单，按文本和原始 NQ ID 检查实际 train；NQ 训练缺少内嵌规则时必须在目标 benchmark 补 download-associations。命中即拒绝。保护不保证语义改写全部去重。

BrowseComp/Plus 历史入口：OVERLAP=filter 排除训练重合，off 保留全部并分组，train 只检查训练原题拟合，后者需 TRAINING_RUN 且不是泛化成绩。OVERLAP_THRESHOLD 控制模糊阈值。新 QA 不支持 train 模式。

| 范围 | 指标 |
|---|---|
| 新 HotpotQA/NQ/TriviaQA/2Wiki/MuSiQue | answer-only EM/F1，别名取最佳；缺失、失败、空答案计零，所选题全部保留在分母 |
| 旧 HotpotQA abstracts | 官方答案/支持事实/joint 指标；不伪造支持事实预测 |
| BrowseComp-Plus | 检索指标及独立裁判答案正确率；裁判未知不等于错误，也不移除分母 |
| 在线 BrowseComp | 上游工具与 scorer，单独报告网络和摘要配置 |

新 QA 算 EM/F1 不需额外在线裁判。BrowseComp-Plus 的 local/openai 裁判见其文档；未知判分会令评分不完整，应修复后仅重新评分。SA_DEBUG_JUDGE=1 可保留诊断。

<a id="checkpoints"></a>

## 5. 检查点

CHECKPOINT 空时使用正式训练成功的最终权重；运行中/失败实验可以指定自身`models/model/checkpoint-<正整数>`，不接受其他实验路径或 plan。LoRA 需配置及 adapter 权重；Beacon 另需 beacon_state.pt。全量模型需配置和全部权重分片，Beacon 需相应架构。被引用的模型、prepared 和预测文件应保留。

Plain 周期 LoRA 供 vLLM 使用前需合并：

```bash
python -m search_comp.trainer.merge_lora \
  --base_model_path "$MODEL_PATH" \
  --adapter_path "$TRAINING_RUN/models/model/checkpoint-200"
```

使用工具输出目录；resolver 核验与原实验的关系。Beacon 由本地加载器处理 adapter/模型，不交给 Plain 服务。

<a id="beacon-inference"></a>

## 6. Beacon 缓存与 delay

同题内默认增量复用压缩记忆，新题清空。复用要求原始 token 前缀与压缩区间一致；历史改写、遮蔽或分词变化时退回匹配的完整压缩边界，否则重算。线性循环状态不能按任意 token 前缀裁短。CPU 完整渲染/分词仍执行，减少的是模型重复前向。

beacon_mode=immediate 在 assistant 生成前压缩；delay 让本批新增正文先供一次 completion 阅读，丢弃临时 KV/循环/卷积状态，从读取正文前做 strict 压缩提交，再在正式状态重放同一输出。重放不采样、不执行工具，最终答案轮也完成提交；旧正文不会重复获得原文阅读机会。

delay 固定延迟一次 completion，非每文档/每工具一次；要求题内缓存和 preserve_native_linear_state=false。原文信息仍可经 Beacon 与 assistant 文本进入正式状态。额外原文 KV、压缩前向和重放不保证更快/省显存。训练设置见[30](30_training.md#delay-training)。

记录 turn_stats 的 input_tokens、cached_input_tokens、latency_s 及整题 seconds、调用次数、输出长度。delay 下二者 token 差不代表全部前向量；不同推理后端的 wall time 不能直接归因于压缩算法。

<a id="resume"></a>

## 7. 续测与恢复

成功评测扩充题数：RESUME_FROM 填同方法/基准的成功评测根目录，LIMIT 改累计目标（如 40→60），EVALUATION_DIR 留空，使用新 RUN_NAME。程序核验并复用稳定前缀，在新目录补题。模型、checkpoint、协议、题集、语料、日期、读取能力、预算、采样及 Beacon 模式保持一致；仅允许实现列明的题数/并发等调整。

中断的 BrowseComp-Plus 部分评分：先停止全部 worker，再编辑`scripts/tools/sh/85_recover_browsecomp_plus.sh`的 EVALUATION_DIR。RETRIEVAL_ONLY=true 只算已恢复预测的检索指标；false 需本地 JUDGE__JUDGE_MODEL。恢复结果写 recovery/，不改原失败 job，不代替正常续测，不当作完整全量成绩。

<a id="diagnostics"></a>

## 8. 训练题拟合诊断

`scripts/tools/sh/84_test_training_data.sh`选择原题、丢弃存档回答，让当前模型重新调用工具。填写 METHOD、TRAINING_RUN、CHECKPOINT、SPLIT、INDEX_DIR。DATASET_DIR 空时定位训练数据并核验指纹；显式覆盖用于注明来源的外部诊断。预算和协议仍需匹配。

这不等于验证 loss，也不是独立 benchmark。结果单独命名；错误桶、HTML 及 Excel 见[70](70_artifacts.md)。
