# 28 MuSiQue DeepSeek：数据、语料、索引与训练轨迹

原 46–50 入口继续可用；新增同级目录 `scripts/data/musique/` 提供 00_assets–04_prepare_sft，逻辑及 HOPS/COVERAGE_POLICY 不变。Plain/Beacon 训练和三方法 dev 评测见 `scripts/<method>/musique/`；[多数据集手册](datasets/README.md) 说明与四套新 QA、零权重混合及独立 held-out 的关系。

MuSiQue 是与 [27 HotpotQA](27_hotpotqa_deepseek.md) 同级的独立训练来源。流程为 **46 资源准备 → 47 训练题选择与覆盖核查 → 48 DeepSeek 采集 → 49 本地判分 → 50 SFT 预处理/筛选**。收集器、原生教师转换、续收、质量筛选和训练器复用已有实现；题目、语料、状态库和训练来源独立保存。

本页是 MuSiQue 的核心操作手册与参数入口。公共协议见 [23 原生教师](23_official_teacher.md)，续收见 [25 调度](25_collection_scheduling.md)，错误桶及评测去重见 [26 质量筛选](26_trajectory_quality.md)。所有数字入口均指 `scripts/data/`，不要与 plain/beacon 下同号评测脚本混淆。

## 1. 数据与实验边界

| 组成 | 本流程使用内容 |
|---|---|
| 原始数据 | MuSiQue-Ans v1.0，HF 镜像 `qingfei1/R-Search_datasets` 的 `data/corpus/musique/musique_ans_v1.0_{train,dev,test}.jsonl` |
| 教师训练题 | 仅 answerable train，默认选 3-hop/4-hop；`HOPS=[2,3,4]` 可选全部跳数 |
| 检索语料 | 将 train/dev/test 的全部候选段落汇总成一个共享池，包含干扰段落；按规范化标题和正文去重 |
| 索引 | 本项目 SQLite FTS5 BM25，与 HotpotQA 同一后端；标题权重可设置，正文权重固定 1 |
| 教师与工具 | DeepSeek 原生 tools/tool_calls；本地执行 `search(query)`、`get_document(docid)` |
| 学生协议 | official-read 文本协议；原生历史经公共转换器生成学生 messages |
| 最终答案 | Explanation、Exact Answer、Confidence；Explanation 引用 `[docid]` |
| 判分 | 本地 OpenAI 兼容裁判服务判断最终答案，另报通用 EM/F1 |

上游资料：[MuSiQue 原始发布](https://github.com/StonyBrookNLP/musique)、[HF 镜像文件](https://huggingface.co/datasets/qingfei1/R-Search_datasets/tree/main/data/corpus/musique)、[R-Search 检索准备](https://github.com/QingFei1/R-Search#-retriever-setup)。本项目不运行 R-Search 的模型或 RL 流程。

**这是固定的候选段落语料池，不是完整 Wikipedia，也不是官方预建 MuSiQue 索引。** `canonical_corpus=false` 和 `corpus_scope` 明确记录这个设置。与其他论文比较时必须报告语料池和 SQLite BM25 设置，不能直接声称复现其 Elasticsearch/向量检索结果。

语料下载源本身包含问题与标注，46 的 prepare 只把 `title`、`paragraph_text` 转为可检索文档；不把问题、答案、分解、支持标签写入正文。包含 dev/test 的候选段落是共享检索资源，不意味着将 dev/test 问题用于教师训练。47 自动排除 dev/test 的 ID 和规范化问题，额外评测题通过 PROTECTED_QUESTIONS 保护。完全匹配不能识别所有语义改写，独立 BCP 测试仍应使用 `OVERLAP=filter`。

MuSiQue test 原文件只有问题及候选段落，没有答案、answerable、分解或支持标注。程序按无标签格式读取，仅保存其 ID、问题、跳数和 split 用于排除。**本次新增训练收集流程，不新增 MuSiQue 学生 benchmark 生成/官方评分入口。** 训练后继续使用现有独立 BrowseComp-Plus 测试。

3/4-hop 是问题标注的推理结构，不保证工具调用轮数。短段落在前 512 tokens 内可能已经完整显示，因此 get_document 不是强制步骤。

## 2. 运行顺序

正式脚本运行在 Linux，推荐 Python 3.10+；Windows 可编辑与运行无模型单元测试。项目相对路径均从项目根解析。参数只编辑同名 SH；入口不接受额外命令行参数。HF 下载需要已有环境中的 `huggingface_hub`，默认 JSONL 路径无需额外向量服务、Java 或 GPU。

### 2.1 46：下载题目与语料，预处理并建立索引

编辑并重复运行同一脚本，所有阶段保持相同 VERSION：

```bash
bash scripts/data/sh/46_prepare_musique.sh
```

依次设置：

| 顺序 | PHASE | HF_HUB_OFFLINE | 结果 |
|---|---|---|---|
| 1 | `download-data` | `0` | 下载原始 train 题与段落，写 data.manifest.json |
| 2 | `download-corpus` | `0` | 下载 train/dev/test 候选段落源，写 corpus.manifest.json；train 文件由同一快照缓存复用 |
| 3 | `prepare` | `1` | 校验下载哈希；生成共享 corpus.jsonl、dev/test 排除题目和 prepared manifest |
| 4 | `index` | `1` | 构建本地 index.sqlite 和 index.manifest.json；完整校验后可采集 |

首次下载解析 HF main 为 commit，写入 raw/source.json；后续下载在 REVISION 为空时复用该 commit。切换 commit 必须新 VERSION。下载阶段不调用教师，下载失败可重试同阶段。prepare 和 index 禁止覆盖；中断产生的 prepared 或 index.building.sqlite 应保留诊断并换新 VERSION 重做，或由操作者明确处理部分产物。

文档 ID 为 `musique-<sha256>`，摘要输入为规范化 `[title,text]` 的 JSON。标题或正文不同的段落不会因标题相同而被覆盖；空白及 Unicode NFC 规范化后相同的段落合并。段落中不添加每题局部 idx 或支持标记。

### 2.2 可选：下载已构建的兼容索引

当前没有本流程可直接使用的默认官方 SQLite 索引。**首次运行采用 PHASE=index。** 如果你或团队已经在同一固定语料上构建过索引，可将以下两个文件保存到一个 HF dataset 仓库根目录：

```text
index.sqlite
index.manifest.json
```

另一台机器完成 46 的下载及 prepare 后，设置 `PHASE=download-index`、`INDEX_REPO=组织或用户/索引仓库`，可选填写 INDEX_REVISION，保持 `HF_HUB_OFFLINE=0`，运行 46，代替本地 index 阶段。

程序先下载到临时目录，核对 SQLite 内嵌元数据、sidecar、索引 SHA256、benchmark、文档数和 corpus SHA256，全部匹配后发布。索引下载来源和实际 commit 记入 index.download.json；TITLE_WEIGHT 必须与下载索引一致。已有索引不覆盖。这个入口不自动上传文件，不能导入 Lucene、Elasticsearch 或 FAISS 格式。

### 2.3 47：预处理训练题与选择

```bash
bash scripts/data/sh/47_prepare_musique_deepseek.sh
```

设置 BENCHMARK_DIR 为 46 输出。默认 HOPS=`[3,4]`、SELECTION=`shuffle`、SEED=`42`、LIMIT=`0`。选择顺序为：检查 train 结构 → answerable/跳数 → 排除 dev/test 与保护题 → 问题去重 → 支持证据覆盖 → 按顺序或种子打乱 → LIMIT。

程序用支持段落的稳定 ID、标题和完整规范化正文核查只读索引，默认 complete 仅保留全部支持段落均匹配的题。coverage.jsonl 保存筛选前的覆盖结果，manifest 保存拒绝计数、可用数量及最终 hop_counts。all 保留覆盖未确认题并标记，不代表证据已验证。

47 是独立选题入口。改变跳数、顺序、种子、数量或保护题时换 PROFILE。重复使用相同条件和相同输入会得到一致的题目顺序。输出 QUESTIONS_DIR 填到 48。

### 2.4 48：DeepSeek 原生工具轨迹收集

```bash
export DEEPSEEK_API_KEY='在运行环境设置密钥'
bash scripts/data/sh/48_collect_musique_deepseek.sh
```

填写 BENCHMARK_DIR、QUESTIONS_DIR、本地 Qwen3-0.6B 的 SNIPPET_TOKENIZER_PATH 和账户可用的 TEACHER_MODEL。先以 TARGET_COUNT=5 检查用量和产物，再扩大。密钥不写入脚本；模型 ID 不由程序验证账户可用性。

固定 BM25、top-5、每结果正文前 512 tokenizer tokens。get_document 返回对应段落完整正文。只读取先前搜索返回的文档 ID；解释至少引用一篇已返回非空文本的文档，所有引用均须可追溯。不会把标准答案、别名、分解或支持文档列表放进教师请求。原始 api_messages/api_responses 和 tool_executions 全部归档，学生 messages 不回传教师。

同一 PROFILE 可续收并调整 TARGET_COUNT/MAX_QUESTIONS。目标是当前范围中“已判对或完整待判分”的累计轨迹数量，不保证最终正确数。49 判错后，再运行 48 可按 RETRY_FAILED 重试。更换题目版本、语料、协议、检索身份须换采集 PROFILE；不要手工混入 HotpotQA 或 BCP 数据。详细续收规则见 [25](25_collection_scheduling.md)。

### 2.5 49：本地判分

```bash
bash scripts/data/sh/49_judge_musique_deepseek.sh
```

启动已有本地裁判服务，设置 COLLECTION_DIR、URLS、MODEL。49 仅接受 MuSiQue 来源，不能用其判分 HotpotQA/BCP。完整有效且判对的轨迹写 verified.jsonl；裁判异常记未知，manifest.complete=false，后续 SFT 拒绝读取不完整任务。

裁判判断短答案与标准答案的语义等价，提示允许事实别名。answer_aliases 保留为离线元数据；当前通用 EM/F1 对主标准答案计算，不是 MuSiQue 官方别名最大值指标，也不报告官方支持段落/joint 指标。引用检查只证明可追溯，不认证解释的语义蕴含。

### 2.6 50：SFT 预处理、长度选择与质量筛选

```bash
bash scripts/data/sh/50_prepare_musique_deepseek_sft.sh
```

INPUTS 填 49 的完整 verified.jsonl 路径列表，MODELS 与训练 MODEL_PATH 的路径字符串一致。50 复用公共计长、题目哈希分组划分、错误桶选择和助手监督/工具观测 mask；完整轨迹超长则过滤，不截断。

需要二次选择长度或错误桶时，用原 verified.jsonl 作为 INPUTS，修改 MIN_LENGTH/MAX_LENGTH/ERROR_KEEP_RATIOS，并用新 PROFILE 重新运行 50，保留判分及监督契约。47 选择问题，48 的 MAX_QUESTIONS 控制本轮范围，50 选择最终训练轨迹；这三个数量口径不同。

训练继续编辑 Plain 或 Beacon 的 `11_train_research.sh`：

```bash
export SA_DATASET_NAME=musique-deepseek-trajectories
export SA_DATASET_DIR=artifacts/datasets/musique-deepseek-trajectories/prepared/musique_official_read_qwen35_L16384_s42
```

把这些值填入 SH 本身，其显式 export 会覆盖终端同名设置。50 的 validation/test 是教师演示保留集，不是独立 benchmark。独立 BCP 测试使用对应方法的 official-read 设置（Plain/Beacon 的 48 并开放 get_document，Baseline 的 50）；固定同一检索器和预算，启用 OVERLAP=filter。

## 3. 46 资源参数

逻辑名在 SH 中通常加 `SA_` 前缀；HF_HUB_OFFLINE、PYTHON_BIN 不加。下表默认值与脚本一致。

| 参数 | 默认 | 含义 |
|---|---|---|
| PHASE | download-data | download-data/download-corpus/prepare/index/download-index，见阶段表 |
| VERSION | v1 | 语料及索引环境目录版本，禁止覆盖已有准备/索引 |
| REVISION | 空 | 原始数据 HF commit/tag；首次空解析 main，续下载复用 pin |
| TITLE_WEIGHT | 1.0 | 有限正数；BM25 标题权重，正文固定 1；导入索引必须相同 |
| INDEX_REPO | 空 | download-index 必填，兼容 SQLite 索引所在 HF dataset repo |
| INDEX_REVISION | 空 | 索引 repo commit/tag；空解析 main，实际 commit 归档 |
| HF_HUB_OFFLINE | 0 | 下载设 0，本地 prepare/index 推荐 1；不控制显式 DeepSeek HTTPS |
| PYTHON_BIN | python | Linux 已安装项目依赖的 Python 解释器，可传绝对路径 |

数据源 repo/文件模式固定在 `search_comp/offline/musique.py`，不提供任意 repo 伪装 train 的选项。自定义源需要明确新增适配与来源契约。

## 4. 47 题目参数

| 参数 | 默认 | 含义 |
|---|---|---|
| PROFILE | musique_train_v1 | 不可覆盖的选题版本 |
| BENCHMARK_DIR | artifacts/benchmarks/musique/v1 | 46 完成准备及索引的环境目录 |
| HOPS | [3,4] | 非空、不重复的 2/3/4 整数列表 |
| COVERAGE_POLICY | complete | complete 过滤未确认支持段落的题；all 保留并标记 |
| PROTECTED_QUESTIONS | [] | 额外评测题 JSONL 路径数组，行需非空 query/question；缺文件报错 |
| SELECTION | shuffle | shuffle 按 seed 打乱；original 保留原题顺序 |
| SEED | 42 | 问题选择随机种子，与后续 SFT 划分种子独立 |
| LIMIT | 0 | 覆盖筛选后、打乱后取前 N 题；0 不限制 |
| HF_HUB_OFFLINE | 1 | 全程本地，无教师 API |

## 5. 48 采集参数

以下是 MuSiQue 默认值；协议固定参数不另开开关。原生 API 不允许非法调用恢复，遇非法调用该次轨迹失败。

| 参数 | 默认 | 含义 |
|---|---|---|
| PROFILE | musique_flash_v1 | 独立采集与续收目录版本 |
| BENCHMARK_DIR | artifacts/benchmarks/musique/v1 | 必须与 47 的语料 SHA256 相同 |
| QUESTIONS_DIR | artifacts/datasets/musique-deepseek-trajectories/questions/musique_train_v1 | 47 输出，启动核对 train 来源、数量、题目哈希及语料身份 |
| SNIPPET_TOKENIZER_PATH | /models/Qwen3-0.6B | 本地官方摘录 tokenizer，不是教师或学生 tokenizer |
| TARGET_COUNT | 5 | 当前范围累计可复用完整轨迹目标，正整数；不超过所选题数 |
| MAX_QUESTIONS | 0 | 按 47 输出顺序取前 N 个不同问题；0 全部；支持终端覆盖 |
| WORKERS | 8 | 并发问题数；本地检索加锁，远端请求可并发 |
| PROGRESS_INTERVAL | 10 | 心跳秒数，包括 API 等待期间 |
| RETRY_FAILED | true | 重试历史采集失败/判错题；false 同时禁用本轮整题重试 |
| CANDIDATE_ORDER | failure-count | 按累计失败+判错次数升序；original 沿用入队顺序 |
| QUESTION_RETRIES | 0 | 本次每题额外完整 rollout 次数，独立于 HTTP 重试 |
| TEACHER_URL | https://api.deepseek.com | HTTPS API 基址，实际调用 /chat/completions |
| TEACHER_MODEL | deepseek-flash | API 模型 ID，按账户可用值填写并固定实验版本 |
| THINKING | enabled | enabled/disabled，原样归档 reasoning_content |
| EFFORT | high | low/high/max，请求思考强度，具体支持以教师 API 为准 |
| TEMPERATURE | 1.0 | 0–2，请求温度；是否生效取决于模型及思考模式 |
| TOP_P | 1.0 | (0,1]，请求采样参数，实际支持取决于模型 |
| MAX_TOKENS | 8192 | 单次 API 输出上限，包括 reasoning；length 结束算失败 |
| MAX_TOTAL_TOKENS | 65536 | 单题累计生成 token 上限，不是输入上下文长度 |
| MAX_TURNS | 100 | assistant 生成轮数上限，同轮多调用只占一轮 |
| MAX_HISTORY_CHARS | 1000000 | 请求历史 JSON 字符上限，触限失败、不删历史；不是精确 token 数 |
| TIMEOUT | 180 | 单次 HTTP 请求超时秒数 |
| ATTEMPTS | 3 | 同一请求对限流/网络/服务端异常的最多传输尝试次数 |
| VERIFY_INDEX | true | 完整索引哈希校验；false 仍核对元数据和来源 |
| TOOL_COUNT | 200 | 单题工具调用对象数，同轮 N 个计 N 次 |
| HF_HUB_OFFLINE | 1 | 本地 Hub 资源离线使用，不禁止教师 HTTPS |
| DEEPSEEK_API_KEY | 外部环境 | 不写入配置与日志的 API 密钥 |

## 6. 49/50 判分与 SFT 参数

| 入口 | 参数 | 默认 | 含义 |
|---|---|---|---|
| 49 | COLLECTION_DIR | …/collections/official-read/musique_flash_v1 | 48 完整采集根目录 |
| 49 | RUN_NAME | local_judge | 新判分任务标签，自动加时间戳 |
| 49 | URLS | http://127.0.0.1:8010/v1 | 本地 OpenAI 兼容裁判，多端口逗号分隔，需同一模型 |
| 49 | MODEL | sa-trajectory-judge | 服务的 served-model-name |
| 49 | WORKERS / ATTEMPTS | 8 / 3 | 并发判分数；网络/无效格式重试次数，有效判错不重试 |
| 49 | MAX_TOKENS / TIMEOUT | 2048 / 120 | 单次判分输出 token 上限与请求超时秒数 |
| 49 | ENABLE_THINKING | false | 本地模板 enable_thinking 参数 |
| 50 | INPUTS | 含 REPLACE_WITH_RUN 的路径列表 | 必改为完整判分任务 verified.jsonl，核对清单与哈希；禁止混入其他来源 |
| 50 | PROFILE | musique_official_read_qwen35_L16384_s42 | 新 SFT 数据版本，禁止覆盖 |
| 50 | MODELS | ["/models/Qwen3.5-4B"] | 训练使用的本地 tokenizer 路径列表，字符串身份须一致 |
| 50 | MIN_LENGTH / MAX_LENGTH | 1 / 16384 | 完整训练序列 token 范围，不是单轮输出长度 |
| 50 | WORKERS | 4 | CPU tokenizer 计长进程数 |
| 50 | SEED | 42 | 原题哈希分组划分种子 |
| 50 | VAL_FRACTION / TEST_FRACTION | 0.02 / 0.02 | 演示保留集比例，均非负且总和小于 1 |
| 50 | ERROR_METRIC | tool_recovery | 错误桶指标，另支持 incorrect_count/collection_fail_count/failure_count |
| 50 | ERROR_KEEP_RATIOS | {} | 桶内保留比例，{} 关闭抽样；显式配置中未列出桶保留 0 |
| 50 | ERROR_SAMPLE_SPLITS | ["train"] | 仅对列出的 split 应用桶抽样 |
| 50 | SAMPLE_SEED | 42 | 桶内抽样种子，独立于划分种子 |
| 50 | RECOVERY_POLICY | exclude | exclude 排除带恢复反馈的轨迹；mask 仅用于符合公共恢复契约的数据 |
| 49/50 | HF_HUB_OFFLINE | 1 | 本地资源离线，49 显式连接本地裁判 |

列表、字典在 SH 中写合法 JSON，例如 `SA_HOPS='[3,4]'`。SA_ENTRY、SA_LAUNCHER 为内部入口身份，勿修改。完整质量规则与桶例子见 [26](26_trajectory_quality.md)。

## 7. 产物、恢复与验证

```text
artifacts/benchmarks/musique/<version>/
├── raw/source.json + data.manifest.json + corpus.manifest.json
├── raw/data/corpus/musique/musique_ans_v1.0_{train,dev,test}.jsonl
├── prepared/{corpus.jsonl,questions.jsonl,manifest.json}
├── index.sqlite + index.manifest.json
├── index.download.json                 # 仅兼容索引下载时
└── jobs/
artifacts/datasets/musique-deepseek-trajectories/
├── questions/<question-profile>/{questions.jsonl,coverage.jsonl,manifest.json}
├── collections/official-read/<collection-profile>/
│   ├── state.sqlite + collection.json + identity_history.json
│   ├── trajectories.jsonl + failures.jsonl + summary.json + progress.json
│   ├── judgments/<run>/{scored.jsonl,verified.jsonl,manifest.json}
│   └── jobs/
├── prepared/<sft-profile>/{train.jsonl,validation.jsonl,test.jsonl,manifest.json,…}
└── jobs/
```

语料环境的 prepared/questions 是 dev/test 排除列表；datasets 下 questions 是教师 train 题，两者用途不同。采集状态以 state.sqlite 为真源，JSONL 可续收重导出。不要把旧判分标签套在新尝试上，公共调度按轨迹指纹同步。

80 数据报告、87 队列预览、88 错误桶报告继续接受新来源路径。训练实验保存于 `artifacts/experiments/<plain或beacon>/musique-deepseek-trajectories/<run>/`。

```bash
python -m pytest -q tests/test_musique_deepseek.py tests/test_hotpotqa_deepseek.py \
  tests/test_official_native_teacher.py tests/test_collection_retrieval.py \
  tests/test_collection_scheduling.py tests/test_shell_config.py
```

测试使用真实 SQLite、原始字段样例和模拟教师/裁判，覆盖无标签 test、干扰段落去重、3/4-hop 选择、保护题排除、证据覆盖、原始文件/题目篡改、固定 commit 下载、兼容索引导入、采集续收、来源隔离、判分、SFT 和训练配置。测试不调用真实收费 API；全量语料吞吐、教师成功率、费用和轨迹长度需在正式 Linux 环境试采验证。
