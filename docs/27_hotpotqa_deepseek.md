# 27 HotpotQA DeepSeek：本地语料采集完整 official-read 训练轨迹

本页保留原 abstracts 语料及 42–45 流程。新增 `scripts/data/hotpotqa/` 使用固定 FlashRAG QA + Wikipedia passages，与 NQ、TriviaQA、2Wiki 同级；其独立 dev 评测使用 answer-only EM/F1，详见 [多数据集核心手册](datasets/README.md)。两种环境的 prepared/index 不可混用。

需要更深的训练问题时，使用同级的 [28 MuSiQue 流程](28_musique_deepseek.md)。MuSiQue 有独立 46–50 入口和候选段落语料，不复用本页 HotpotQA abstracts 或状态库；公共教师、判分及 SFT 实现共享。

本流程使用 **HotpotQA train + 现有 HotpotQA Wikipedia abstracts/SQLite BM25 + DeepSeek 原生工具调用 + BrowseComp-Plus official-read 任务协议**。训练后在独立的 BrowseComp-Plus 题目和官方语料上测试。无需 Search-R1，不下载其语料或索引，不使用其模型或 RL 流程。

本页集中维护 HotpotQA 教师数据的操作与参数；共享实现分别见 [23 原生教师](23_official_teacher.md)、[25 续采调度](25_collection_scheduling.md)、[26 质量筛选](26_trajectory_quality.md)。原有 [37 HotpotQA 测试](37_hotpotqa_vllm.md)仍使用 search/visit 和 answer/sp，不是本页的采集入口。

## 1. 数据、协议和证据边界

| 组成 | 本流程使用内容 |
|---|---|
| 训练题 | HF `hotpotqa/hotpot_qa` 的 distractor/train 分片；此分片用于取得问题、答案、上下文及支持事实，不把 distractor 上下文直接放进教师提示词 |
| 检索库 | 32 号脚本已准备的独立 Wikipedia abstracts；全库检索，不是每题自己的十段上下文 |
| 检索器 | 原有 SQLite FTS5 BM25；标题权重从已建索引读取，不新增向量后端 |
| 教师 | DeepSeek HTTPS API 的原生 tools/tool_calls；工具由本地执行 |
| 学生协议 | 现有 official-read 文本学生协议，由共享转换器从 API 历史无损转换 |
| 最终回答 | Explanation、Exact Answer、Confidence；Explanation 使用 [docid] 引用 |

`search(query: str)` 固定返回最多 5 个结果，每个包含 docid、snippet 和 score。snippet 按本地 Qwen3-0.6B tokenizer 取文档正文前 512 tokens；不添加 HotpotQA 句号编号。SQLite BM25 原始 rank 越小越好，工具 score 为其相反数，结果排序不变。

`get_document(docid: str)` 返回该本地文档的完整正文，不按 READ_TOKENS 截断，不调用摘要模型、不访问外网。abstracts 是原始处理后的摘要文档，不是 Wikipedia 网页全文；短于 512 tokens 的文档在 search 中可能已经完整显示。开放读取工具不等于强制每题读取，不人为增加无信息收益的读取轮次。

复用的是固定版本 BrowseComp-Plus 的任务模板、工具参数及搜索摘录规则，API 教师与文本学生通过本项目适配器运行；不声称原样运行全部上游框架。支持事实和标准答案仅存档及离线校验，绝不传给教师。

## 2. 操作顺序

正式运行环境为 Linux；Windows 可编辑及运行无需模型的单元检查。相对路径以项目根目录解析。依赖沿用现有数据/训练环境，HF Parquet 读取需要 pyarrow。

### 2.1 准备已有语料环境

若尚未准备，按 [20 数据准备](20_data.md#9-准备-hotpotqa)，编辑并分阶段运行：

```bash
bash scripts/data/sh/32_prepare_hotpotqa.sh
```

依次完成 download、prepare、index。后续 BENCHMARK_DIR 指向该版本目录，必须已有 prepared/manifest.json、prepared/questions.jsonl（dev）和 index.sqlite。42/43 不覆盖其题目或重建索引。

### 2.2 下载并筛选训练题：42

编辑 `scripts/data/sh/42_prepare_hotpotqa_deepseek.sh`，PHASE=download、HF_HUB_OFFLINE=0 后运行；首次将 HF revision 解析为 commit，续下载复用该 commit。

```bash
bash scripts/data/sh/42_prepare_hotpotqa_deepseek.sh
```

然后设 PHASE=prepare、HF_HUB_OFFLINE=1，填写 BENCHMARK_DIR，再运行同一脚本。它只准备训练问题并单次扫描只读文档库，按规范化标题和支持句文本核查证据覆盖。默认 complete 仅保留所有支持句均找到对应文档的题目；写入 coverage.jsonl 和计数。文本匹配失败表示“覆盖未确认”，并不证明语料绝对缺失证据。此筛选可能改变训练分布，报告必须保留筛选数量。

已有 HotpotQA dev 的题目 ID 和规范化问题自动排除；PROTECTED_QUESTIONS 可补充 BrowseComp-Plus 等评测题路径，按规范化问题完全匹配排除。该检查不保证识别语义改写；正式测试还应启用既有 OVERLAP=filter。准备成功打印 QUESTIONS_DIR。

### 2.3 DeepSeek 采集：43

编辑 `scripts/data/sh/43_collect_hotpotqa_deepseek.sh`，填写 BENCHMARK_DIR、QUESTIONS_DIR、SNIPPET_TOKENIZER_PATH 和可用的 TEACHER_MODEL。密钥只通过调用环境设置，不写入脚本：

```bash
export DEEPSEEK_API_KEY='填入自己的密钥'
bash scripts/data/sh/43_collect_hotpotqa_deepseek.sh
```

默认 TARGET_COUNT=5，先检查 API 历史、工具结果与用量后再增大。同一 PROFILE 可续收；TARGET_COUNT 是当前选题范围内累计“正确或尚未判分的完整轨迹”数量，不保证是最终正确训练样本数。完成 44 判分后，43 再次启动会同步判分并按 RETRY_FAILED 设置处理判错题。

### 2.4 独立本地判分：44

启动已有本地 OpenAI 兼容裁判服务，编辑 `scripts/data/sh/44_judge_hotpotqa_deepseek.sh` 的 COLLECTION_DIR、URLS、MODEL 后运行：

```bash
bash scripts/data/sh/44_judge_hotpotqa_deepseek.sh
```

裁判对最终答案做语义等价判定，另报现有答案 EM/F1。只有完整、有效、判对的轨迹进入 verified.jsonl；裁判异常记未知，整个判分任务 complete=false，不能准备训练数据。当前 EM/F1 为项目通用答案指标，不声称包含 HotpotQA 官方 sp/joint 指标。

HotpotQA 新轨迹还要求：至少一次有效搜索；get_document 只读取之前搜索返回的 ID；Explanation 至少引用一篇实际返回过非空文本的文档，且所有引用可追溯。引用存在检查不等于语义蕴含检查。gold_docids 与 evidence_diagnostics 提供支持句覆盖、检索和读取的诊断；本版本的本地裁判仅判断答案，不自动认证解释中的每个事实。重要实验应抽查证据链。

### 2.5 SFT 准备、训练与独立测试：45

编辑 `scripts/data/sh/45_prepare_hotpotqa_deepseek_sft.sh`，INPUTS 填 44 的完整 verified.jsonl 路径，MODELS 与后续训练 MODEL_PATH 字符串保持一致：

```bash
bash scripts/data/sh/45_prepare_hotpotqa_deepseek_sft.sh
```

使用现有 Plain 或 Beacon 的 `11_train_research.sh`，设置：

```bash
export SA_DATASET_NAME=hotpotqa-deepseek-trajectories
export SA_DATASET_DIR=artifacts/datasets/hotpotqa-deepseek-trajectories/prepared/hotpotqa_official_read_qwen35_L16384_s42
```

以上是需要填写到相应训练 SH 中的配置；该 SH 的显式 export 会覆盖终端同名变量。训练沿用现有完整轨迹计长、助手监督和工具观测 loss mask，超长轨迹过滤、不截断；新来源不可与 BCP 来源互相冒充。

训练后 Plain/Beacon 使用各自 `48_run_browsecomp_plus_official.sh`，设 GENERATION__ALLOW_VISIT=true（该兼容变量在此表示开放 get_document）、OVERLAP=filter，并填写独立 BrowseComp-Plus 官方环境。Baseline 可用 `50_run_browsecomp_plus_official_read.sh`。对照时统一检索器、top-5/512、轮数、调用预算和上下文预算。46 是 search/open/find 协议，不是本流程的协议对齐测试。

验证/测试轨迹划分只是 HotpotQA 教师演示的保留集，不能作为独立 BrowseComp-Plus 测试结果。

## 3. 42 题目准备参数

下表逻辑名在 SH 中加 SA_ 前缀；HF_HUB_OFFLINE 不加。

| 参数 | 默认 | 含义 |
|---|---|---|
| PHASE | download | download 下载 train；prepare 绑定本地语料并做覆盖报告 |
| PROFILE | hotpotqa_train_v1 | 下载/题目版本名；prepare 禁止覆盖，修改输入或覆盖策略应换名 |
| BENCHMARK_DIR | artifacts/benchmarks/hotpotqa/v1 | 32 已准备好的 abstracts 与 BM25 根目录 |
| DATA | 空 | prepare 使用的本地原始 train JSON/Parquet 文件或 Parquet 目录；空读取该 PROFILE 的 HF 下载。必须保留 context/supporting_facts；手工路径代表操作者确认它是 train，程序同时排除已知 dev |
| REVISION | 空 | download 的 HF commit/tag；首次空值解析 main，之后固定；prepare 不重新解析 |
| COVERAGE_POLICY | complete | complete 过滤覆盖未确认题；all 保留并标记，仍保存覆盖诊断 |
| PROTECTED_QUESTIONS | [] | 额外保护题目 JSONL 路径列表，行含 query 或 question；文件缺失报错 |
| HF_HUB_OFFLINE | 0 | download 设 0；prepare 推荐 1。无远端教师请求 |

## 4. 43 教师采集参数

固定 official-read、native API、BM25、top-5、512 tokens、完整 get_document；不提供可改变这些契约的开关。标题权重自动沿用题目准备时核对过的索引值。

| 参数 | 默认 | 含义 |
|---|---|---|
| PROFILE | hotpotqa_flash_v1 | 独立采集版本；同目录续收，题集/语料/协议改变须新版本 |
| BENCHMARK_DIR | artifacts/benchmarks/hotpotqa/v1 | 与 42 核查的语料指纹必须一致 |
| QUESTIONS_DIR | …/questions/hotpotqa_train_v1 | 42 的 train 题目目录，程序验证来源、split、数量和 SHA256 |
| SNIPPET_TOKENIZER_PATH | /models/Qwen3-0.6B | 搜索截断 tokenizer，不是教师或学生分词器 |
| TARGET_COUNT | 5 | 当前选题范围内累计可复用完整轨迹目标，必须为正整数 |
| MAX_QUESTIONS | 0 | 0 允许全部题；正整数按固定顺序取前 N 个不同问题，须不小于 TARGET_COUNT；支持终端覆盖 |
| WORKERS | 8 | 同时进行的独立问题数；本地 BM25 串行查询，远端请求可并行 |
| PROGRESS_INTERVAL | 10 | 进度刷新秒数 |
| RETRY_FAILED | true | 是否重新调度历史失败/判错题；正确和完整未判分题复用 |
| CANDIDATE_ORDER | failure-count | 累计采集失败+判错次数较少的题优先；original 为原题序 |
| QUESTION_RETRIES | 0 | 本次每题额外完整采集次数；不同于 HTTP 重试，会增加 API 消耗 |
| TEACHER_URL | https://api.deepseek.com | HTTPS API 基址，请求 /chat/completions |
| TEACHER_MODEL | deepseek-flash | 教师 API 模型名；运行前确认账户可用模型，实验固定该值 |
| THINKING | enabled | enabled/disabled；原样归档 reasoning_content |
| EFFORT | high | low/high/max，请求的思考强度；实际语义以所选模型 API 为准 |
| TEMPERATURE | 1.0 | 0–2，请求温度；是否生效取决于模型与思考模式 |
| TOP_P | 1.0 | (0,1]，请求采样参数；具体模型支持范围见 API 文档 |
| MAX_TOKENS | 8192 | 单轮输出上限，包含教师 reasoning；length 结束视为失败 |
| MAX_TOTAL_TOKENS | 65536 | 单题累计输出 token 上限，不是输入上下文窗口 |
| MAX_TURNS | 100 | 单题 assistant 生成轮数上限 |
| MAX_HISTORY_CHARS | 1000000 | 请求历史 JSON 字符上限；触限失败、不删历史；不是精确 token 上限 |
| TIMEOUT | 180 | 单次 HTTPS 请求超时秒数 |
| ATTEMPTS | 3 | 同一请求遇限流/网络/服务端异常的传输尝试上限；不重写请求历史 |
| VERIFY_INDEX | true | 启动时扫描索引 SHA256；false 仍验证必要元数据，但不做完整文件校验 |
| TOOL_COUNT | 200 | 每题累计工具调用对象数，同轮 N 个计 N 次 |
| HF_HUB_OFFLINE | 1 | 本地 Hub 资源离线读取；不禁止显式 DeepSeek HTTPS 请求 |
| DEEPSEEK_API_KEY | 外部环境 | API 密钥，不写脚本、配置或报告 |

## 5. 44/45 判分与训练准备参数

| 入口 | 参数及默认值 | 含义 |
|---|---|---|
| 44 | COLLECTION_DIR=…/collections/official-read/hotpotqa_flash_v1 | 完整采集目录 |
| 44 | RUN_NAME=local_judge | 判分标签，实际目录附时间戳 |
| 44 | URLS=http://127.0.0.1:8010/v1；MODEL=sa-trajectory-judge | 本地裁判服务地址及 served-model-name；多地址逗号分隔，须同一模型 |
| 44 | WORKERS=8；ATTEMPTS=3 | 并发请求数；无效格式/网络故障尝试次数，合法判错不重试 |
| 44 | MAX_TOKENS=2048；TIMEOUT=120；ENABLE_THINKING=false | 裁判输出上限、超时秒数、模板思考开关 |
| 45 | INPUTS=[…/judgments/REPLACE_WITH_RUN/verified.jsonl] | 必改；来源、complete 和 SHA256 必须匹配判分清单 |
| 45 | PROFILE=hotpotqa_official_read_qwen35_L16384_s42 | 新 prepared 名称，禁止覆盖 |
| 45 | MODELS=[/models/Qwen3.5-4B] | 与训练模型身份相同的 tokenizer 路径列表 |
| 45 | MIN_LENGTH=1；MAX_LENGTH=16384；WORKERS=4 | 完整序列长度范围、CPU 计长进程数；超长过滤 |
| 45 | SEED=42；VAL_FRACTION=0.02；TEST_FRACTION=0.02 | 按规范化原题哈希分组划分；比例和须小于 1 |
| 45 | ERROR_METRIC=tool_recovery；ERROR_KEEP_RATIOS={} | 错误桶指标与保留比例；{} 不抽样；其他指标见 26 |
| 45 | ERROR_SAMPLE_SPLITS=[train]；SAMPLE_SEED=42 | 抽样作用的划分、独立抽样种子 |
| 45 | RECOVERY_POLICY=exclude | 默认剔除带工具纠错监督的轨迹；native 教师遇非法调用直接失败 |
| 44/45 | HF_HUB_OFFLINE=1 | 本地资源离线读取，裁判仅连配置的本地服务 |

SH 的列表/字典必须写合法 JSON，例如 `["train"]`。布尔值使用 true/false。SA_ENTRY、SA_LAUNCHER 是入口身份及归档字段，无需修改；PYTHON_BIN 指定现有 Linux Python 环境，建议 3.10+。

## 6. 产物与恢复

```text
artifacts/datasets/hotpotqa-deepseek-trajectories/
├── raw/<question-profile>/download_manifest.json + distractor/train-*.parquet
├── questions/<question-profile>/questions.jsonl + coverage.jsonl + manifest.json
├── collections/official-read/<collection-profile>/
│   ├── state.sqlite + collection.json + identity_history.json
│   ├── trajectories.jsonl + failures.jsonl + summary.json + progress.json
│   ├── jobs/
│   └── judgments/<run>/scored.jsonl + verified.jsonl + manifest.json
├── prepared/<sft-profile>/train.jsonl + validation.jsonl + test.jsonl + manifest.json
└── jobs/
```

源语料和索引仍位于 BENCHMARK_DIR；新目录没有第二份文档库。SQLite 是采集状态真源，JSONL 可在恢复时重新导出。改模型/预算等设置会记入身份历史，改来源、题集、语料、协议或检索来源时拒绝混入旧 PROFILE。判分按实际轨迹指纹关联，不能把旧尝试的正确标签套到新尝试。

80 数据报告、87 队列预览和 88 错误桶报告可通过输入路径读取本来源。训练目录位于 `artifacts/experiments/<plain或beacon>/hotpotqa-deepseek-trajectories/<run>/`。本流程不自动调用远端教师、不自动启动训练；仅执行 43 时发生教师 API 消耗。

## 7. 验证与已知限制

```bash
python -m pytest -q tests/test_hotpotqa_deepseek.py tests/test_official_native_teacher.py tests/test_collection_retrieval.py tests/test_collection_scheduling.py
```

新测试使用真实 SQLite BM25 和小语料，模拟教师/裁判响应，覆盖题目准备、支持句覆盖、dev 排除、search/get_document、引用、判分、续收和来源隔离。无需密钥或下载模型。正式大语料吞吐、真实 DeepSeek 模型可用性、费用和训练收益仍需在 Linux 实验环境验证。
