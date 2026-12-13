# BrowseComp-Plus（browsecomp-plus）

采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](../60_parameters.md#get-document)。

本文件统一维护题目/检索资源、上游 SFT、本地教师和各协议测试。通用采集/质量见[20](../20_data.md)，训练见[30](../30_training.md)，测试/恢复见[40](../40_evaluation.md)，字段全集见[60](../60_parameters.md)。

## 1. 数据身份与隔离

| 内容 | 身份 / 用途 |
|---|---|
| benchmark | browsecomp-plus；官方题目、独立语料、BM25/向量及评分资产 |
| 上游 SFT | browsecomp-sft；AmanPriyanshu/tool-reasoning-sft-RESEARCH-grill-lab-browsecomp-plus-runs-data-cleaned-rectified |
| 本地教师 | browsecomp-plus-deepseek-trajectories；重跑题目后的原生 API 历史及学生轨迹 |

两种轨迹来源不能互换身份或写回对方目录。本地教师可能采自 benchmark 原题；其轨迹 validation/test 只是拟合划分，独立测试必须排除实际训练重合。数据哈希去重不能识别全部改写题，保留题目参考与 OVERLAP 报告。

<a id="retrieval"></a>

## 2. 题目、语料与检索

编辑`scripts/data/sh/31_prepare_browsecomp_plus.sh`，相同 VERSION=v2 依次设置 PHASE=download→prepare→index，每阶段执行同一文件：

```bash
bash scripts/data/sh/31_prepare_browsecomp_plus.sh
```

download 下载官方题目、独立语料、预建 Lucene BM25、高亮 JAR 与评测资产；prepare 生成规范化题目与语料；index 构建 SQLite 文档库，BM25 排名仍来自官方 Lucene。官方完整语料/ID/资产指纹须匹配，不能用每题候选段落代替。Java21 与检索依赖见[环境](../10_environment.md)。

向量检索另编辑`scripts/data/sh/33_prepare_browsecomp_plus_dense.sh`：

| 路径 | 准备与评测配置 |
|---|---|
| 官方向量直读 | SOURCE=official、PHASE=download；记录模型 commit 目录和 OFFICIAL_INDEX_DIR；保留 31 的 raw/corpus Parquet。评测 VECTOR_INDEX_DIR 填官方分片根目录，EMBEDDING_MODEL_PATH 填模型 commit 目录 |
| 转换官方向量 | 再执行 PHASE=prepare，填模型/官方索引目录，输出 vector_indexes/<INDEX_PROFILE> |
| 自行编码 | SOURCE=encode；download 只取模型，prepare 用本地 prepared 语料按 DOC_MAX_LENGTH 批量编码，需要 SQLite 文档访问；使用新 INDEX_PROFILE |

官方直读只需 31 的 download/prepare；BM25、转换/自定义向量需要 index。评测设 GENERATION__RETRIEVER=qwen3-embedding-8b，同时填 VECTOR_INDEX_DIR 和 EMBEDDING_MODEL_PATH；采集对应字段不带 GENERATION__前缀。查询编码在本地 GPU，FAISS 排序在 CPU；物理 GPU 通过 CUDA_VISIBLE_DEVICES 选择，进程内 EMBEDDING_DEVICE 通常仍是 cuda:0。切换检索器/索引来源要新采集 PROFILE 和评测记录。

<a id="sft"></a>

## 3. 上游 SFT 来源

上游 browsecomp-sft 的分片、下载、提示词适配、保护题和训练说明统一见 [browsecomp-sft.md](browsecomp-sft.md)。不要将它与本地教师来源混成一个身份。

## 4. 本地教师轨迹

| scripts/data/sh 入口 | 模式 / 学生协议 |
|---|---|
| 34_collect_browsecomp_plus_original.sh | original，仅搜索，原 system 文本 |
| 35_collect_browsecomp_plus_original_read.sh | original-read，原 system+读取 |
| 36_collect_browsecomp_plus_official.sh | official，默认 native 教师→official 文本学生 |
| 37_collect_browsecomp_plus_official_read.sh | official-read，默认 native 教师→official-read 文本学生 |
| 38_collect_browsecomp_plus_openseeker.sh | openseeker 统一文本协议 |
| 41_collect_browsecomp_plus_browser.sh | qwen-native 浏览器 search/open/find |

全部模式支持 BM25/指定向量检索。36/37 的 TEACHER_PROTOCOL=native 要求 MAX_RECOVERABLE_TOOL_ERRORS=0；旧 text 数据显式选 text 并保持原 PROFILE。native/文本转换与续收边界见 20，不因文件名相近混用协议。

采集后用`scripts/data/sh/39_judge_browsecomp_plus_trajectories.sh`独立本地判分，再将完整 verified 填入`40_prepare_browsecomp_plus_trajectories.sh`。MODELS 与训练一致，模式分别准备；训练 DATASET_NAME=browsecomp-plus-deepseek-trajectories。

41 默认目录为 collections/qwen-native/flash_browser_tools，prepared 使用 qwen-native-browser-v1 结构化协议。训练/46 评测共用 Qwen 模板，逐轮检查 token 前缀；旧文本 prepared 必须重建。测试 OBSERVATION_WINDOW=0、PROMPT_DATE 空时继承数据日期，题库、检索、TOPK、向量路径、工具/轮次预算等需匹配采集 revision。Baseline 对照手工采用相同设置。

<a id="evaluation"></a>

## 5. 三方法测试与协议匹配

| 协议 | Baseline 脚本（scripts/baseline/sh/） | Plain/Beacon 脚本（scripts/<method>/sh/） |
|---|---|---|
| qwen-native 浏览器 | 46_run_browsecomp_plus.sh | 46_run_browsecomp_plus.sh |
| official 仅搜索 | 48_run_browsecomp_plus_official.sh | 48_run_browsecomp_plus_official.sh，ALLOW_VISIT=false |
| official-read | 50_run_browsecomp_plus_official_read.sh | 48_run_browsecomp_plus_official.sh，ALLOW_VISIT=true |
| original 仅搜索 | 49_run_browsecomp_plus_original.sh | 49_run_browsecomp_plus_original.sh，ALLOW_VISIT=false |
| original-read | 51_run_browsecomp_plus_original_read.sh | 49_run_browsecomp_plus_original.sh，ALLOW_VISIT=true |

选择对应入口，不通过更换 RUN_NAME 或 PROMPT_PROFILE 把 46 冒充其他实验。Baseline 始终原始 Qwen3.5-4B；Plain/Beacon 引用正式训练实验及可选检查点。Plain/Baseline 先用同一 SH 的 serve PORT 启动本机 vLLM，Beacon 本地运行；端口以各 SH 的 VLLM_URLS 为准。

official 固定 top-5/512、OBSERVATION_WINDOW=0、Qwen3-0.6B 片段 tokenizer；get_document 返回完整正文但仍检查单条工具响应预算。official/浏览器 PROMPT_DATA 留空；original 按训练原 system 运行，Baseline 须提供单一原始 prepared 提示词，且读取能力匹配。所有工具只读固定本地语料。

独立对照使用 OVERLAP=filter 并核对实际题目清单；86 导出/比较同题、检查点、续测及部分恢复统一见[40](../40_evaluation.md)。使用训练原题的 OVERLAP=train 必须单独标作拟合诊断。

## 6. 裁判与结果

SCORE_AFTER_GENERATION=true 生成后评分；EVALUATION_DIR 指定成功测试根目录时仅评分。BrowseComp-Plus 支持 JUDGE__JUDGE_BACKEND=local（本地模型目录）或 openai（MODEL 为服务模型名、URL 为 HTTPS 基址、外部 OPENAI_API_KEY）。裁判先校准，未知结果不当作错误或从分母移除，修复后重新评分；SA_DEBUG_JUDGE=1 保留诊断。

指标同时保留答案正确率及检索证据/金文档召回，缺失预测仍在原评测分母。85 中断恢复仅统计已恢复子集，需单独标注。结果目录和 HTML/Excel 工具见[70](../70_artifacts.md)。
