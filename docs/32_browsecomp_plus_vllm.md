# 32 BrowseComp-Plus：Baseline、Plain 与 Beacon

使用 HotpotQA official-read 教师数据训练后的协议对齐测试：Plain/Beacon 用 48，GENERATION__ALLOW_VISIT=true，OVERLAP=filter；Baseline 可用 50 official-read。训练与采集见 [27](27_hotpotqa_deepseek.md)。HotpotQA 训练语料不能替代本页的 BCP 官方测试语料。

BrowseComp-Plus 同轮多调用的协议、计数、停止条件和兼容策略统一见 [24 工具调用](24_browsecomp_tool_calls.md)。所有方法默认支持，无需单独开关。

36/37 的 official/official-read 现默认使用原生教师采集，再转换为原有文本学生协议；训练编码和对应 official 评测入口保持一致，不改用 46 浏览器协议。配置与转换契约见 [23 official 教师](23_official_teacher.md)。

DeepSeek 浏览器轨迹使用 `scripts/data/sh/41_collect_browsecomp_plus_browser.sh` 采集，再经 39 检验和 40 准备 `qwen-native-browser-v1` 数据。41 的 API system 与 baseline 46 共用，使用原生 function calling 接入同一 NativeBrowser；训练与 46 共用 Qwen 模板和长观测策略，逐轮检查 token 前缀一致。新协议训练后的 Plain/Beacon 必须使用 46、OBSERVATION_WINDOW=0；空 PROMPT_DATE 继承训练数据日期，显式日期、题集路径、检索配置、轮次或工具预算不一致会报错，检查点 tokenizer 也需匹配。Baseline 手动填写相同配置。教师 API 与 Qwen 的传输差异、迁移和缓存规则见 [22 浏览器协议](22_trajectory_collection.md#11-浏览器采集与-46-的对应关系)。

若训练来源为 `browsecomp-plus-deepseek-trajectories`，可用 `OVERLAP=filter` 排除实际训练重合题，`train` 检查训练原题拟合，`off` 查看全部题及分组分数；official/original 的读取能力必须与训练模式匹配。测试题采集后的成绩口径及入口选择见 [22 轨迹采集与校验](22_trajectory_collection.md#6-训练与独立评测隔离)。

HotpotQA 的独立数据准备、生成和评分见 [37 HotpotQA vLLM](37_hotpotqa_vllm.md)。

默认 `qwen-native` 下，三种方法共享 Qwen3.5 的 chat template、search/open/find 工具协议、观测遮蔽和评测格式。Baseline/Plain 客户端在 cu126 环境中加载 tokenizer 并渲染 token ID，请求本机 vLLM 的 `/v1/completions`。Beacon 使用相同 token ID 与浏览器，本地执行 `beacon_generate` 压缩工具正文。每题的浏览器游标、工具计数和轨迹独立保存。检索复用项目的本地 Lucene 或 FAISS 和 SQLite，生成结束后使用 BrowseComp-Plus 官方判分模板分别计算答案和检索指标。[上游运行参数](https://github.com/i-DeepSearch/observation-masking/blob/main/run_agent.sh) · [上游模型客户端](https://github.com/i-DeepSearch/observation-masking/blob/main/utils/openai_generator.py) · [上游遮蔽算法](https://github.com/i-DeepSearch/observation-masking/blob/main/tools/context_management.py)

上游 README 将 Qwen3.5-4B + BM25 列为实验设置，部署示例使用 9B。本项目将其 Qwen3.5 部署和原生工具流程应用于 4B，复用本项目的数据版本、检索索引、答题清单和裁判配置。与论文成绩对齐时需另核对题序、提示词、模型/索引 revision、窗口及裁判。[上游实验说明](https://github.com/i-DeepSearch/observation-masking#analysis--findings) · [参考提交 681de57](https://github.com/i-DeepSearch/observation-masking/tree/681de57410072a33d1f62fc5f39b1c5208900675)

## 1. 准备权重和语料

- 按 [10 环境](10_environment.md) 准备 cu126 客户端和独立的 `.venv-vllm`。
- 按 [20 数据](20_data.md#8-准备-browsecomp-plus) 完成 31 的 `download → prepare → index`。三种方法使用同一个 `SA_BENCHMARK_DIR`。
- Baseline 在自己的 46 脚本填写 `SA_MODEL_PATH`，指向下载的原始 Qwen3.5-4B commit 目录。
- Plain 在自己的 46 脚本填写 `SA_TRAINING_RUN`，指向同方法的正式训练目录。默认从 `train_summary.json` 读取最终模型。周期检查点设置 `SA_CHECKPOINT`，参见 [33 检查点](33_checkpoint_evaluation.md)。

Beacon 在 `scripts/beacon/sh/46_run_browsecomp_plus.sh` 填写 `SA_TRAINING_RUN` 和可选 `SA_CHECKPOINT`，默认 `PROMPT_PROFILE=qwen-native`。直接执行该脚本，无需服务终端。`NUM_WORKERS=1` 表示一个本地模型副本；多副本需要足够的可见 GPU。fast tokenizer 的 offset mapping 用于定位工具正文，模板对工具正文做非原样转换时会报错，避免压缩错误区间。

Beacon 默认在题内增量复用全注意力 K/V 与线性压缩状态，只前向新增后缀；工具调用重渲染时优先回退至已压缩正文的检查点。token 前缀或压缩区间不匹配则自动重算。原生浏览器的 `turn_stats` 同时记录完整 `input_tokens` 和实际 `cached_input_tokens`；两者之差表示本轮未缓存的原始提示词长度；delay 另有提交和重放计算。缓存边界、方法语义和延迟对照见 [31 增量推理](31_beacon.md#51-增量推理与延迟检查)。

```bash
bash scripts/beacon/sh/46_run_browsecomp_plus.sh
```

Plain/Beacon 的 46 固定为 qwen-native 浏览器实验，`PROMPT_DATA` 留空；旧 Beacon 的 42 保留旧实验流程。表中的 vLLM 配置仅适用于 Baseline/Plain，其余浏览器检索与预算默认值适用于三个方法。

Plain/Beacon 的官方任务实验使用独立的 `48_run_browsecomp_plus_official.sh`；原始 SFT 协议使用 `49_run_browsecomp_plus_original.sh`。三个入口禁止切换提示词协议，已有实验须使用原入口评分。主/辅助分片处理、参数及复现边界见 [主分片官方任务对齐](21_browsecomp_sft.md#主分片的官方任务对齐)。Baseline 的 46 保持浏览器协议，48/49/50/51 独立对应 official/original/official-read/original-read，见第 6 节。

## 2. Baseline/Plain 启动服务并生成

在 cu126 环境中开启服务终端。第一次验证可将选定脚本顶部的 `SA_GENERATION__LIMIT` 改为 1、`SA_GENERATION__VLLM_CONCURRENCY` 改为 1。显存不足时先减小 `SA_GENERATION__MAX_CONTEXT`，服务和客户端共用此值。

```bash
# 按待测方法执行一条。服务前台运行，Ctrl+C 停止。
bash scripts/baseline/sh/46_run_browsecomp_plus.sh serve 8010
bash scripts/plain/sh/46_run_browsecomp_plus.sh serve 8020
```

等待服务就绪，在另一个已激活 cu126 的终端执行同一个方法的入口。

```bash
bash scripts/baseline/sh/46_run_browsecomp_plus.sh
bash scripts/plain/sh/46_run_browsecomp_plus.sh
```

多副本时，在脚本的 `SA_GENERATION__VLLM_URLS` 中列出本机端口，例如 `http://127.0.0.1:8010/v1,http://127.0.0.1:8011/v1`，为每个端口分别运行 `serve PORT`，通过命令前的 `CUDA_VISIBLE_DEVICES=...` 指定各自 GPU。服务模型名和权重路径会在生成前核验。一个副本使用多张卡时传入 `SA_VLLM_TP` 及足够的可见卡。服务和 dense 查询编码可放在不同 GPU。

Beacon 推理子模式在 46/48/49 的同一入口中通过 `SA_GENERATION__BEACON_MODE=immediate|delay` 选择，默认 immediate。delay 让本轮新增正文参与一次完整生成后再压缩，使用现有权重，要求 strict 线性状态，并包含提交及重放成本；机制与限制集中见 [31 §5.2](31_beacon.md#52-beacon-子模式立即压缩与延迟一轮)。两种子模式使用独立 RUN_NAME，续测不能切换模式。delay 下输入长度减缓存长度不能代表全部前向计算量。

## 3. 参数

以下生成参数在脚本中加 `SA_GENERATION__` 前缀。

| 参数 | 默认 | 作用 |
|---|---|---|
| `VLLM_URLS` | Baseline 8010，Plain 8020 | 逗号分隔的本机 `http://127.0.0.1:PORT/v1` 地址。题目按顺序轮转分配 |
| `VLLM_CONCURRENCY`、`VLLM_TIMEOUT` | 32、300 | 每副本并发题数，以及单次 HTTP 请求超时秒数 |
| `RETRIEVER` | `bm25` | 官方 Lucene BM25。向量检索改 `qwen3-embedding-8b` |
| `VECTOR_INDEX_DIR`、`EMBEDDING_MODEL_PATH`、`EMBEDDING_DEVICE` | 空、空、`cuda:0` | 向量索引目录、与清单匹配的 embedding 模型 commit、查询编码设备。前两项取自 33 输出。[向量准备](35_browsecomp_plus_dense.md) |
| `TOPK`、`TITLE_WEIGHT`、`VERIFY_INDEX` | 15、1.0、true | 单次查询默认返回数、旧版 SQLite BM25 的标题权重、索引 SHA256 核验 |
| `QUESTION_SELECTION` | 空 | 固定同题清单 JSON；非空须 LIMIT=-1，按清单顺序取题，见第 7 节 |
| `LIMIT`、`PROMPT_DATE` | -1、空 | -1 取全部题，正数取筛选后的前 N 题。日期可填 `YYYY-MM-DD`，留空用运行日期，续测沿用原日期 |
| `OBSERVATION_WINDOW` | 0 | 0 保留全部轮次。正整数保留最近 N 个含成功工具结果的轮次，较旧观测替换成占位文本，原始轨迹保留 |
| `MAX_TURNS`、`TOOL_COUNT` | 200、4096 | 单题 assistant 生成轮数、累计工具调用对象数上限；一轮可有多个调用，分别计数 |
| `MAX_CONTEXT`、`MAX_NEW_TOKENS` | 131072、8192 | 单题每轮输入加输出总预算、单轮输出上限，输出也受剩余上下文限制 |
| `DECODING`、`TEMPERATURE`、`TOP_P` | sample、1.0、1.0 | 采样策略、采样温度和累积概率阈值。greedy 使用温度 0 |
| `REPETITION_PENALTY`、`GENERATION_SEED` | 1.0、42 | 重复惩罚和采样随机种子 |

`SA_VLLM_BIN` 默认 `.venv-vllm/bin/vllm`，`VLLM_GPU_MEMORY_UTILIZATION` 默认 0.90，`SA_VLLM_TP` 默认 1。以上从服务终端传入。可在两个终端通过环境变量 `SA_VLLM_API_KEY` 设置相同密钥。比较 BM25 和向量检索时保持模型、题集、预算和遮蔽设置一致，分别设置 `SA_RUN_NAME`。Plain 的 `SA_OVERLAP=filter` 根据训练数据移除重合题，`SA_OVERLAP_THRESHOLD` 是匹配阈值，默认 0.30。所有训练来源均可用 `off` 保留全题集，或用 `train` 只评测训练原题；三种模式都审计实际训练输入。比较时须核对实际题目 ID，详细口径见 [26](26_trajectory_quality.md#5-评测-overlap-与结果范围)。

测试脚本通过 `VLLM_GPU_MEMORY_UTILIZATION` 设置服务显存使用比例，默认 `0.90`，可直接编辑脚本或在启动服务时传入，例如 `VLLM_GPU_MEMORY_UTILIZATION=0.70 bash scripts/baseline/sh/47_run_hotpotqa.sh serve 8030`。修改后须重启对应服务。兼容旧变量 `SA_VLLM_GPU_MEMORY`；同时设置时以新变量为准。

## 4. 评分与结果

默认 `SA_SCORE_AFTER_GENERATION=false`，仅生成。将其改为 true 可连续生成与评分。对已有结果评分时将完整评测根目录填入同方法脚本的 `SA_EVALUATION_DIR`，直接运行与原结果协议、读取能力匹配的入口。远程裁判设置 `SA_JUDGE__JUDGE_BACKEND=openai`、`SA_JUDGE__JUDGE_MODEL` 与 `SA_JUDGE__JUDGE_URL`，并从终端传入 `OPENAI_API_KEY`。本地裁判设置 `local` 并将 `SA_JUDGE__JUDGE_MODEL` 改为本地权重路径，可先停止 vLLM 以释放显存。`JUDGE_MAX_TOKENS`、`JUDGE_ATTEMPTS`、`JUDGE_TIMEOUT` 分别限制裁判输出长度、尝试次数和单次请求时间。

Baseline 的结果位于 `artifacts/experiments/baseline/untrained/evaluation/browsecomp-plus/`。Plain/Beacon 的结果位于所属训练目录下的 `evaluation/browsecomp-plus/`。每个任务都有独立目录，`results/predictions.jsonl` 存逐题结果和完整轨迹，`results/manifest.json` 记录实际模型、题目和索引，`scores/*/results/summary.metrics.json` 存评分。扩充题目数和中断恢复见 [36 续测](36_browsecomp_plus_resume.md)。

## 5. BM25 与向量对照

在三个方法各自的 46 脚本中采用同一组设置，分别创建新运行：

```bash
# BM25：先完成 31 的 download → prepare → index。
export SA_GENERATION__RETRIEVER=bm25
export SA_GENERATION__VECTOR_INDEX_DIR=''
export SA_GENERATION__EMBEDDING_MODEL_PATH=''

# Qwen embedding：先完成 33 的模型与向量准备。
export SA_GENERATION__RETRIEVER=qwen3-embedding-8b
export SA_GENERATION__VECTOR_INDEX_DIR='/path/to/matching/vector/snapshot'
export SA_GENERATION__EMBEDDING_MODEL_PATH='/path/to/Qwen3-Embedding-8B/commit'
export SA_GENERATION__EMBEDDING_DEVICE=cuda:0
```

实际应将所选配置写入 SH 后执行入口。向量路径与模型必须来自同一索引清单，具体准备方式见 [35 检索索引](35_browsecomp_plus_dense.md)。官方分片直读可省略 SQLite index 阶段，所需 parquet 必须保留。BM25 与转换/自编码向量需要 SQLite 文档库。

对照时固定 `BENCHMARK_DIR`、`LIMIT`、`PROMPT_DATE`、`TOPK`、全部生成预算、解码参数、`OBSERVATION_WINDOW` 与裁判。`RUN_NAME` 分别标记方法和检索器，如 `beacon_bm25`、`beacon_dense`。`OVERLAP=off` 保留完整题集；若筛选训练重合，必须核对各方法实际 selected IDs，题集不同的结果不能直接比较。相同 seed 在不同推理后端不保证逐 token 相同。

Beacon 的原生浏览器与 Baseline/Plain 一样，每条工具结果最多保留 12000 字符的推理可见文本，完整结果保存在轨迹。`MAX_TOOL_TOKENS`、`TOOL_CALL_RETRIES`、`SNIPPET_TOKENS`、`READ_TOKENS`、`ALLOW_VISIT` 在三方法的 official/original 和 Beacon 旧 benchmark/training 协议生效；原生协议按 browser 的 search/open/find 参数控制读取。`MAX_CONTEXT` 按压缩前的输入 token 数和输出预算检查，三种方法口径相同。


## 6. Baseline 独立协议测试

Baseline 始终加载未训练的本地 Qwen3.5-4B；不接受 `TRAINING_RUN` 或 `CHECKPOINT`。每个模式有一个 SH 和同名 PY，修改 SH 中的参数即可。不要通过更改 `RUN_NAME` 或 `PROMPT_PROFILE` 将 46 当成其他模式。

| 模式 | `scripts/baseline/sh/` 下的脚本 | 固定 profile | 固定 ALLOW_VISIT | 工具 |
|---|---|---|---|---|
| 浏览器 | `46_run_browsecomp_plus.sh` | qwen-native | 浏览器自行控制 | search/open/find |
| 官方仅搜索 | `48_run_browsecomp_plus_official.sh` | official | false | search |
| 原始仅搜索 | `49_run_browsecomp_plus_original.sh` | original | false | 由原始 system 定义 |
| 官方搜索与阅读 | `50_run_browsecomp_plus_official_read.sh` | official | true | search/get_document |
| 原始搜索与阅读 | `51_run_browsecomp_plus_original_read.sh` | original | true | 由原始 system 定义 |

Plain/Beacon 继续使用原有 48/49，通过 `ALLOW_VISIT` 区分是否开放读取，并与训练 manifest 中的模式匹配。Baseline 将四种模式拆为四个入口，不改变训练方法的身份或目录。

### 6.1 先修改参数

| 参数（脚本中的完整名称） | 意义与约束 |
|---|---|
| `PYTHON_BIN` | cu126 客户端解释器，建议 Python 3.11；不使用 Windows 默认 Python 3.8 |
| `SA_MODEL_PATH` | 未训练 Qwen3.5-4B 本地权重目录；服务与评测必须一致 |
| `SA_BENCHMARK_DIR` | 31 准备的共享题集和官方完整语料目录；不要为 baseline 修改共享题集内容 |
| `SA_RUN_NAME` | 运行名称；包含方法、模式、检索器与预算，生成时自动创建独立时间戳目录 |
| `SA_GENERATION__PROMPT_PROFILE` | 入口固定协议，不允许在脚本之间切换 |
| `SA_GENERATION__ALLOW_VISIT` | 是否开放读取；baseline 48/49=false，50/51=true |
| `SA_GENERATION__NUM_WORKERS` | vLLM 客户端流程要求 1；并发由 VLLM_CONCURRENCY 控制，不等于 GPU 数或服务数 |
| `SA_GENERATION__SNIPPET_TOKENIZER_PATH` | official 两模式必填，本地 Qwen3-0.6B tokenizer；不是推理模型 |
| `SA_PROMPT_DATA` | official 和浏览器必须留空；original 必填单一 system 的 prepared JSONL，模式须为 original 或 original-read，协议须为 research-original；仅读取提示词，不加载该数据对应的模型 |
| `SA_GENERATION__TOPK` | 每次搜索返回数；official 固定 5 |
| `SA_GENERATION__SNIPPET_TOKENS` | 搜索片段预算；official 固定 512，以官方片段 tokenizer 计长 |
| `SA_GENERATION__READ_TOKENS` | 通用读取工具预算。official get_document 返回保留原始头部的完整文档，不按此值截断；不要把 4096 当作官方全文上限 |
| `SA_GENERATION__MAX_TOOL_TOKENS` | 单条工具响应的 token 上限，含序列化包装；official 全文也受此检查，超限以 tool_budget 结束，不静默截断 |
| `SA_GENERATION__TOOL_CALL_RETRIES` | 工具调用失败的重试预算 |
| `SA_GENERATION__OBSERVATION_WINDOW` | official 固定 0，保留历史观测；与浏览器遮蔽实验分开 |
| `SA_GENERATION__LIMIT` | 筛选后的前 N 题；-1 全量。相同 LIMIT 不保证跨方法 ID 相同 |
| `SA_GENERATION__MAX_CONTEXT` | 每轮输入与输出总预算，服务 max_model_len 必须覆盖；不是整个实验累计 token 数 |
| `SA_GENERATION__MAX_NEW_TOKENS` | 单轮输出预算；不是整题所有轮次生成 token 之和 |
| `SA_GENERATION__MAX_TURNS`、`SA_GENERATION__TOOL_COUNT` | 单题轮次与工具调用上限 |
| `SA_GENERATION__VLLM_URLS` | 本机副本列表；serve PORT 的端口必须包含在列表中，每个副本加载相同权重 |
| `SA_GENERATION__VLLM_CONCURRENCY` | 每个副本的并发题数；首次检查建议 1 |
| `SA_GENERATION__VLLM_TIMEOUT` | 单次 HTTP 请求超时秒数 |
| `SA_GENERATION__PROMPT_DATE` | official/original 不追加日期，留空 |
| `SA_EVALUATION_DIR` | 已有评测根目录，非空只评分；必须匹配方法、协议与读取能力 |
| `SA_RESUME_FROM` | 续测来源评测根目录；模型、协议、读取能力、题集与预算等继续接受原有一致性检查 |
| `SA_SCORE_AFTER_GENERATION` | true 生成后评分；false 仅生成。裁判参数及本地裁判显存安排见第 4 节 |

解码、检索器、向量路径、设备、索引验证参数见第 3 节，不重复维护另一套定义。原始 system 必须与读取能力一致；不要用 official 教师轨迹冒充 original 提示词。

### 6.2 official-read 启动示例

编辑 `50_run_browsecomp_plus_official_read.sh`：设置基础模型、Qwen3-0.6B tokenizer 的本地路径，初次设置 LIMIT=1、VLLM_CONCURRENCY=1。服务终端与评测终端均使用同一份配置。

```bash
# 服务终端；前台运行，等待启动完成。
CUDA_VISIBLE_DEVICES=0 bash scripts/baseline/sh/50_run_browsecomp_plus_official_read.sh serve 8010

# 另一终端；生成结果。
bash scripts/baseline/sh/50_run_browsecomp_plus_official_read.sh
```

增加副本时先在脚本填写 8010、8011 两个 URL，再分别指定 GPU 启动两个服务。客户端核验模型名 `sa-baseline-qwen35-4b`、模型路径及上下文长度。不要连接加载 Plain checkpoint 的 8020 服务。其他模式使用表中对应 SH，同样支持 `serve PORT` 和无参数评测。

### 6.3 正确性检查与运行边界

```bash
bash scripts/baseline/sh/90_validate_browsecomp_plus.sh
```

该脚本可编辑 `PYTHON_BIN` 和 `SA_TEST_PATTERNS`。需 pytest、json5、httpx、transformers；检查入口路由、读取能力隔离、模型身份、官方工具、答案提取与续测，不加载 GPU 模型、Java 或正式语料。它不替代 Linux 上 LIMIT=1 的真实端到端验证。

常见错误：NUM_WORKERS=2 会被 vLLM 校验拒绝；服务端口不在 URL 列表会被拒绝；模型名称或路径不同会被拒绝；缺少 pyarrow 时无法读 Parquet。46 的 Lucene highlighter 类缺失是浏览器依赖问题，应修复对应 Java classpath；不要因此混用协议报告成绩。

如果 48/50 报 `official task profile is limited to trained Plain/Beacon and does not accept PROMPT_DATA`，运行中的后端仍含旧版校验。提交 `c4b8964` 已在 `search_comp/experiments/benchmarks.py` 中允许 baseline official，并在 `search_comp/workflows/offline_benchmark.py` 中移除对 `base-qwen35` 的禁止；非空 `PROMPT_DATA` 仍被拒绝。部署时同步完整代码版本，保留服务器本地模型路径和实验参数，不要仅复制 SH 入口。可在服务器项目根目录用以下命令确认实际导入位置和是否仍含旧校验：

```bash
python -c 'import inspect; from search_comp.workflows import offline_benchmark as m; print(m.__file__); print("stale_official_guard:", "official task profile is limited to trained Plain/Beacon" in inspect.getsource(m.run))'
```

应输出当前项目下的模块路径及 `stale_official_guard: False`，然后运行 `python -m pytest tests/test_baseline_protocols.py -q`。无需为 baseline 添加训练目录或 checkpoint；`SA_PROMPT_DATA=''` 可保留。该检查只确认此处旧校验是否存在，实际生成仍需通过模型、tokenizer、索引和服务校验。

评分报 `judge_preflight_failed` 且 `judge_preflight.json` 只显示 `ValueError` 时，将脚本内 `SA_EVALUATION_DIR` 指向包含 `evaluation.json` 的已有评测根目录，仅重新评分，再开启诊断：

```bash
SA_DEBUG_JUDGE=1 bash scripts/baseline/sh/50_run_browsecomp_plus_official_read.sh \
  2>&1 | tee judge-debug.log
```

诊断日志依次显示 tokenizer 加载、模型加载、chat template、输入 token 与预算、生成开始和返回阶段；没有 `model loaded` 表示加载尚未成功完成。捕获的原始异常会打印完整 traceback，并在预检 JSON 的 attempts 中增加 `debug_message`，默认不开启。阶段日志不输出提示词或答案，但开启诊断后的异常消息和 traceback 可能包含路径或底层库输出，分享前检查内容。该开关不改变重试次数、生成参数和评分判定；排查后取消 `SA_DEBUG_JUDGE` 即可。

### 6.4 实验隔离和公平比较

- Baseline 仍归档到 `artifacts/experiments/baseline/untrained/evaluation/browsecomp-plus/`；Plain/Beacon 仍归档到各自训练目录。共享的只有只读题集和检索索引。
- 新轨迹来源 `browsecomp-plus-deepseek-trajectories` 的训练后评测支持 filter/off/train；train 用于拟合，off 包含训练题，filter 排除训练重合；official/original 的读取能力仍与训练 manifest 对齐。
- baseline 没有训练集，因此不会自动继承某个 Plain/Beacon 的重合过滤。同为 LIMIT=10 仍可能选出不同题；比较前核对 selected IDs。需要固定共同题集时，使用第 7 节的 QUESTION_SELECTION；无需复制或覆盖共享 benchmark。
- 同题对比须统一 profile、读取能力、检索器、TOPK、片段 tokenizer、上下文、输出和轮次预算、采样参数与裁判。official-read 与 qwen-native 属于不同协议实验。
- 评分入口检查 profile 与 ALLOW_VISIT；跨方法评分继续由原有 method 检查拒绝。续测继续检查原始生成配置与模型身份。每次生成保留独立 evaluation.json、manifest 与预测轨迹，不复制其他方法的实验记录来绕过校验。


## 7. 从 Plain 或 baseline 导出固定题目清单

同一个 `LIMIT=10` 不保证同题：Plain 的训练重合过滤在 LIMIT 截取之前执行。使用固定清单可复现已完成 Plain 或 baseline 的实际选题，并保留 baseline 的基础模型身份和独立归档。此功能适用于三方法的 BrowseComp-Plus 46/48/49 及 baseline 50/51；不改变 HotpotQA 或在线 BrowseComp。

### 7.1 第一步：导出原 Plain 或 baseline 的实际选题

编辑 `scripts/tools/sh/86_question_selection.sh`：

```bash
export SA_ACTION=export
export SA_SOURCE_EVALUATION_DIR='/原Plain评测根目录'
export SA_OUTPUT_FILE=artifacts/evaluation_sets/browsecomp-plus/plain-official-read-10/selection.json
export SA_TARGET_EVALUATION_DIR=''
```

```bash
bash scripts/tools/sh/86_question_selection.sh
```

| 参数 | 意义 |
|---|---|
| `PYTHON_BIN` | 执行配置检查和 JSON 处理的解释器，不需要 GPU、模型或 Java |
| `SA_ACTION` | `export` 导出；`compare` 检查两个已完成评测是否同题同序 |
| `SA_SOURCE_EVALUATION_DIR` | export 支持已完成 Plain 或 baseline 的评测根目录；compare 源仍须为 Plain。包含 job.json、evaluation.json、results/manifest.json 和 predictions.jsonl。不是训练根目录、HTML 或 scores 目录 |
| `SA_OUTPUT_FILE` | export 输出文件；已存在时拒绝覆盖，改变题集须使用新的路径。compare 忽略此参数 |
| `SA_TARGET_EVALUATION_DIR` | compare 时必填，指向 baseline 或其他方法已完成的评测根目录；export 忽略此参数 |

导出时校验原方法为 Plain 或 baseline（不支持 Beacon）、运行完成、预测及 manifest 指纹、预测 ID 与 selected_ids 的数量和顺序。空回答或生成失败记录仍是有效的选题成员，不依据正确率筛题。若原测试没有完整结束，先完成正式测试；恢复评分中的部分题集不作为完整对照清单。

从 baseline 导出时，将 `SA_SOURCE_EVALUATION_DIR` 改为对应 baseline 的评测根目录，并使用独立的 `SA_OUTPUT_FILE` 路径，例如 `artifacts/evaluation_sets/browsecomp-plus/baseline-official-read-10/selection.json`。

输出只有版本、benchmark、来源评测路径、来源 manifest 的 SHA256、原始题集 SHA256 和有序 selected_ids；不复制模型、问题答案或预测轨迹。来源路径用于追溯，运行 baseline 时不要求它仍挂载，清单可随实验迁移。

### 7.2 第二步：baseline 按清单运行

编辑 `scripts/baseline/sh/50_run_browsecomp_plus_official_read.sh` 中新增的字段：

```bash
export SA_GENERATION__QUESTION_SELECTION=artifacts/evaluation_sets/browsecomp-plus/plain-official-read-10/selection.json
export SA_GENERATION__LIMIT=-1
export SA_RUN_NAME=baseline-bcp4b-official-read-plain10-aligned
```

`QUESTION_SELECTION` 留空沿用旧规则：训练重合过滤后取前 LIMIT 题。非空时 LIMIT 必须为 -1，表示运行清单里的全部题，而非整个 benchmark；例如清单 10 个 ID 就运行 10 题。程序按 ID 清单顺序取题，不按 benchmark 原始顺序，也不按数值排序。并发执行时完成顺序可以不同，最终预测仍按选题顺序归档。

模型路径、官方片段 tokenizer、服务地址按第 6 节配置，服务就绪后执行同一 50 入口。其他模式使用各自脚本设置同一清单。固定清单只对齐题目，不自动改写协议或生成参数；与 Plain 对照仍需统一 official-read、检索器及索引、TOPK、工具预算、上下文、轮次、解码参数和裁判。

运行前检查 benchmark 和题集 SHA256、清单版本、ID 唯一性与存在性。Plain/Beacon 继续进行自己的训练重合检查；清单与当前 OVERLAP 范围发生冲突时直接报错并列出 ID，不静默删题；off 允许清单含训练题，train 要求清单全部为训练原题。若比较多个训练方法，先确定共同不重合的题集，再建立新的 Plain 源评测和清单，不按某个方法的成绩挑题。

### 7.3 第三步：检查完成的两次评测

仍编辑同一个 86 工具：

```bash
export SA_ACTION=compare
export SA_SOURCE_EVALUATION_DIR='/原Plain评测根目录'
export SA_TARGET_EVALUATION_DIR='/新baseline评测根目录'
```

重新执行 86。成功时输出 `aligned: true`、题数及有序 selected_ids。检查双方已完成状态、预测和 manifest 指纹、所有题都有且只有一条记录、题目顺序及完整题集 SHA256；任一不一致则非零退出。该检查不表示答案正确，也不保证生成预算相同，不能替代配置核对。

### 7.4 归档、评分和续测

每次使用清单的实验在评测根目录保存 `question_selection.json` 快照；`evaluation.json` 和 `results/manifest.json` 记录 `question_selection_sha256`。外部清单在生成前复制并校验，实际引擎读取归档快照。baseline 继续写入 baseline/untrained，Plain/Beacon 写入各自训练根目录，互不复用模型或结果。

只评分时无需重新填写原清单，程序读取已归档快照；快照被修改会拒绝评分。失败恢复 85 同样使用归档清单重新确定计划题集，不改变原来的部分恢复计分口径。续测同时检查清单配置、SHA256 和原有模型/提示词/题集约束。固定清单配 LIMIT=-1 已包含全部计划题，完成后没有新增题可续；增加 ID、换题或改顺序均须新建清单和独立实验，不借 RESUME_FROM 扩展旧固定清单。

配置与回归验证已纳入 `scripts/baseline/sh/90_validate_browsecomp_plus.sh`，核心用例在 `tests/test_question_selection.py`，不需要真实模型。

## 8. Judge 失败后的 HTML 报告

逐题评分重试后仍有 Judge 错误时，评分器会先保存 `judge.jsonl`、`per_question.json` 和 `summary.metrics.json`，再以非零状态退出；汇总中的 `complete=false`，失败题仍保留在主准确率分母中。预检失败或进程中断可能没有完整汇总。

使用 `scripts/tools/sh/81_prediction_report.sh` 查看已有结果：设置 `SA_METHOD=baseline`、`SA_BENCHMARK=browsecomp-plus`，将 `SA_EVALUATION_DIR` 指向原评测根目录。`SA_SCORE_DIR` 留空时，报告自动选择最新匹配评分，也接受已经写完全部逐题结果和 Judge 错误汇总的 failed 任务；未写完的任务不会自动选入。也可显式指定某个评分根目录检查错误。原有预测指纹、评测路径、方法和基准校验继续生效。

报告顶部显示保存的全题准确率、有效 Judge 准确率、EM、F1、召回率和完成生成题数，并在 `complete=false` 时提示评分不完整和 Judge 错误数。逐题 Judge 失败仍显示为“判定失败”，可以筛选查看原始输出和重试记录。顶部汇总对应整次评分，不随筛选变化；下方统计卡片对应当前筛选。生成报告不需要重新答题或重新调用 Judge。
