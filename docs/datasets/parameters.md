# 多数据集参数表

默认值以对应 SH 为准；本表解释语义和限制。正式运行顺序及划分见 [核心手册](README.md)，抽样算法见 [混合训练](mixing.md)。`SA_` 为环境变量前缀，`__` 表示嵌套配置。

## 资源与选题

| 参数 | 作用 / 取值 |
|---|---|
| `PYTHON_BIN` | 执行入口的 Python；默认 python，需使用已配置环境 |
| `HF_HUB_OFFLINE` | 0 允许下载；1 强制 Hub 本地缓存。DeepSeek API 不受其影响 |
| `VERSION` | benchmark 资源目录版本；来源/语料/索引设置变化时换新名称 |
| `PHASE` | `download-data` 全部 QA splits；`download-corpus` 共享语料；`prepare`；`index`；`download-index` |
| `REVISION` | HF 数据快照 commit/tag；空时首次采用代码固定 commit，后续复用已有 pin；不是自动追踪 main |
| `TITLE_WEIGHT` | SQLite BM25 标题相对正文权重；正文为 1，必须有限且 >0；下载/使用索引时必须一致 |
| `INDEX_REPO` / `INDEX_REVISION` | 显式兼容项目索引的 HF dataset 仓库与 revision；只有 download-index 使用，空仓库会报错 |
| `CORPUS_LIMIT` | 0 为完整语料，正整数只取前 N 段用于 smoke；写入 manifest，不能把子集报告为完整语料实验 |
| `BENCHMARK_DIR` | 已准备的资源目录；选择、采集、评测必须绑定到匹配的语料与索引 |
| `PROFILE` | 选题、采集、SFT、混合各自阶段的版本名；选题/SFT/混合不可覆盖，采集同名可续收 |
| `PROTECTED_QUESTIONS` | 附加保护题 JSONL 路径数组，行需含 query 或 question；自身全部 dev/test 始终自动保护 |
| `SELECTION` | original 原顺序；shuffle 使用 SEED 确定性打乱，再取 LIMIT |
| `SEED` | 选题 shuffle 或轨迹划分种子，取决于所在阶段；混合中的 SEED 控制无放回抽样及最终顺序 |
| `LIMIT`（选题） | 0 全部合格 train；正整数限制准备数量；不能选择 dev/test |

MuSiQue 的资源和选题参数独立：REVISION 空时按原逻辑固定首次 main；`HOPS` 是 [2,3,4] 的非空无重复子集，默认 [3,4]；`COVERAGE_POLICY=complete/all` 控制支持段落的文本覆盖要求。新 FlashRAG QA 只含问答与共享知识库，不能提供同样的逐题 gold-doc 覆盖证明，因此没有 HOPS/COVERAGE_POLICY 伪开关。

## 采集与本地校验

| 参数 | 作用 / 取值 |
|---|---|
| `QUESTIONS_DIR` | 01_questions 输出目录，必须绑定原 train 与当前语料快照 |
| `SNIPPET_TOKENIZER_PATH` | 本地 Qwen3-0.6B tokenizer，用于与 MuSiQue 一致的 top-5/512-token 工具片段 |
| `TARGET_COUNT` | 本 PROFILE 当前范围内的累计完整可复用轨迹目标；包含尚未独立判分的完整轨迹，不等于最终正确样本数 |
| `MAX_QUESTIONS` | 0 全部选题；正整数限制进入调度的不同题数；TARGET_COUNT 不能超过当前范围 |
| `WORKERS` | 并发题数，正整数；各题工具状态独立，共享 BM25 检索串行化 |
| `PROGRESS_INTERVAL` | 心跳间隔秒数，有限正数 |
| `RETRY_FAILED` | 是否再次调度失败/判错题；正确及完整待判分题复用 |
| `CANDIDATE_ORDER` | failure-count 按累计失败数优先，再按入队顺序；其他支持项沿用 [调度手册](../25_collection_scheduling.md) |
| `QUESTION_RETRIES` | 单次运行每题在首次尝试之外的重试次数，非负整数；RETRY_FAILED=false 时不整题重试 |
| `TEACHER_URL` / `TEACHER_MODEL` | HTTPS API 基址与教师模型名；凭据从外部 DEEPSEEK_API_KEY 读取 |
| `THINKING` / `EFFORT` | enabled/disabled 与 low/high/max；以教师实际支持为准 |
| `TEMPERATURE` / `TOP_P` | 教师采样温度 [0,2] 与 top-p (0,1] |
| `MAX_TOKENS` | 一次教师响应 token 上限；`MAX_TOTAL_TOKENS` 为单题累计生成 token 上限 |
| `MAX_TURNS` | 单题 assistant 轮数上限 |
| `MAX_HISTORY_CHARS` | 原始请求历史字符数上限；超限失败，不静默截断历史 |
| `TIMEOUT` / `ATTEMPTS` | HTTP 请求超时秒数与传输尝试次数；不等同于整题重试 |
| `VERIFY_INDEX` | true 扫描索引 SHA256；false 仍检查来源及必要元数据 |
| `TOOL_COUNT` | 每题累计工具调用对象数；同轮多个调用分别计数 |
| `COLLECTION_DIR` | 03_judge 的采集目录，不是单个 JSONL 文件 |
| `URLS` / `MODEL` | 本地裁判的逗号分隔 API 地址和模型标识；与教师地址独立 |
| `RUN_NAME` | 裁判/训练/评测任务标签；实际产物增加时间和唯一后缀 |
| `ENABLE_THINKING` | 本地裁判是否允许思考输出；判分协议仍需正确解析 |

新数据集与 MuSiQue 固定 `official-read + native teacher + BM25`、topk=5、snippet_tokens=512、read_tokens=4096，不接受替换系统提示词。完整原生教师与学生转换契约见 [23](../23_official_teacher.md)。

## SFT 与混合

| 参数 | 作用 / 取值 |
|---|---|
| `INPUTS` | 完整、无未知判分结果且 SHA256 匹配的 verified.jsonl 路径列表；同一来源、同一模式 |
| `MODELS` | 用于计长的本地 tokenizer 路径数组；后续 MODEL_PATH 必须命中同一身份 |
| `MIN_LENGTH` / `MAX_LENGTH` | 完整轨迹 token 范围；超限过滤，不截断 |
| `VAL_FRACTION` / `TEST_FRACTION` | 原 train 示范按 question_key 哈希分组后的 validation/test 比例，均可为0，和须<1；不会改变独立 QA benchmark 的划分 |
| `ERROR_METRIC` | tool_recovery、incorrect_count、collection_fail_count 或 failure_count；见 [质量手册](../26_trajectory_quality.md) |
| `ERROR_KEEP_RATIOS` | 错误桶到保留比例的 JSON 字典；{} 关闭抽样，非空时未列出的桶保留0 |
| `ERROR_SAMPLE_SPLITS` | 错误桶抽样作用的划分数组，默认 [train] |
| `SAMPLE_SEED` | 桶内抽样种子，独立于题目划分 SEED |
| `RECOVERY_POLICY` | exclude 排除恢复过工具错误的轨迹；mask 保留并屏蔽非法调用监督；新原生教师默认无恢复 |
| `DATASETS` | 混合的来源名到 prepared 目录的 JSON 字典，键为注册的数据身份；字段顺序决定 RATIO 顺序 |
| `RATIO` | 与 DATASETS 等长的冒号分隔非负整数，至少一项>0，允许0；按样本数而非 token 数配比，无放回 |
| `TOKENIZER` | 混合时使用的长度键，必须存在于每个父版本且 tokenizer 指纹完全一致 |

## 训练与评测

训练复用 [参数总表](../60_parameters.md)、[Plain](../30_plain.md)、[Beacon](../31_beacon.md) 的完整 TRAINING/BEACON/DISTRIBUTED 参数。数据集入口只改变默认 DATASET_NAME、DATASET_DIR 和 RUN_NAME；MODEL_PATH 需与 prepared tokenizer 一致。`PLAN_ONLY=true` 仅校验配置与生成训练计划，false 正式训练。

| 参数 | 作用 / 取值 |
|---|---|
| `MODEL_PATH` | Baseline 原始权重路径，或训练使用的本地基座；Plain/Beacon 评测不手工覆盖模型 |
| `TRAINING_RUN` / `CHECKPOINT` | 同方法训练实验及可选 checkpoint-N；空检查点要求最终训练完成 |
| `GENERATION__VLLM_URLS` | Baseline/Plain 本机 vLLM API 地址，逗号分隔多副本；Beacon 本地生成 |
| `GENERATION__VLLM_CONCURRENCY` / `VLLM_TIMEOUT` | 每副本并发题数和每次请求超时秒数 |
| `GENERATION__LIMIT` | -1 全部评测题，正整数前 N 题；与选题 LIMIT 的 0 语义不同 |
| `GENERATION__NUM_WORKERS` | Beacon 本地模型 worker 数；需匹配可见 GPU；vLLM 路径固定1 |
| `GENERATION__PROMPT_PROFILE` / `ALLOW_VISIT` | 新 QA 入口固定 official / true，对齐采集的 official-read |
| `GENERATION__SNIPPET_TOKENIZER_PATH` | 与采集相同的本地片段 tokenizer |
| `GENERATION__RETRIEVER` | 新 QA 固定 bm25（SQLite FTS5）；VECTOR_INDEX_DIR/EMBEDDING_MODEL_PATH 留空，EMBEDDING_DEVICE 在此路径不生效 |
| `GENERATION__TITLE_WEIGHT` / `VERIFY_INDEX` | 与建索引一致的标题权重和完整索引扫描开关 |
| `GENERATION__TOPK` / `SNIPPET_TOKENS` / `READ_TOKENS` | 默认5/512/4096，前两项固定；official-read 的 get_document 正文处理沿用原协议 |
| `GENERATION__OBSERVATION_WINDOW` | 新 QA 固定0，保留完整工具观测历史 |
| `GENERATION__MAX_CONTEXT` | 模型完整上下文 token 上限 |
| `GENERATION__MAX_NEW_TOKENS` / `MAX_TOOL_TOKENS` | 单次生成和工具观测 token 预算；沿用公共 agent 执行规则 |
| `GENERATION__MAX_TURNS` / `TOOL_COUNT` | 单题 assistant 轮数和累计工具调用数上限 |
| `GENERATION__TOOL_CALL_RETRIES` | agent 遇到格式问题时的重试预算 |
| `GENERATION__DECODING` | greedy/sample；默认三方法均 greedy |
| `GENERATION__TEMPERATURE` / `TOP_P` | sample 时的采样控制，默认1/1 |
| `GENERATION__REPETITION_PENALTY` / `PRESENCE_PENALTY` | 重复与出现惩罚；默认1/0，出现惩罚范围[-2,2] |
| `GENERATION__GENERATION_SEED` | 生成随机种子 |
| `GENERATION__BEACON_MODE` | Beacon immediate/delay；压缩训练参数自动从检查点读取 |
| `RESUME_FROM` | 已完成同配置评测目录，复用稳定前缀后扩展题数 |
| `EVALUATION_DIR` | 已完成评测目录；非空只评分 |
| `SCORE_AFTER_GENERATION` | true 生成后评分；false 仅生成；评分为 answer-only alias-max EM/F1 |
| `PROMPT_DATA` | 新 QA 留空，禁止覆盖固定提示词 |
| `OVERLAP` / `OVERLAP_THRESHOLD` | 共享评测接口的历史参数；新 QA 推荐 off，仍强制检查规范化原题重合；不支持 train 拟合模式 |
| `CUDA_VISIBLE_DEVICES` | 可见 GPU；进程内 CUDA 编号从0重新开始 |
| `VLLM_GPU_MEMORY_UTILIZATION` | serve 模式的 vLLM 显存比例；改动后需重启服务 |

细化压缩、优化器、loss 权重和分布式设置仍以对应方法 SH 中已注释的全部参数为准；共享字段不在每个数据集文档重复维护。
