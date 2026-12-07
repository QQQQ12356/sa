# 25 轨迹续收、失败优先级与旧库迁移

本页的状态、失败计数、判分同步与续采机制也适用于 `hotpotqa-deepseek-trajectories`；87 按 COLLECTION_DIR 识别来源。HotpotQA 独立入口见 [27](27_hotpotqa_deepseek.md)。

用于 prepare 难度筛选的计数是当前成功尝试之前的冻结 error_history，不是本节持续变化的队列累计数。新采集保存快照，39 可从旧库内存副本补充，证据不足进入 unknown；40 配方与 88 统计见 [26](26_trajectory_quality.md)。

本文集中维护 34–38、41 六种教师采集模式的候选排序、失败记账、历史恢复与 87 预览工具。首次采集、教师参数、39 答案校验和 40 训练准备仍见 [22 采集主手册](22_trajectory_collection.md)；official 教师协议见 [23](23_official_teacher.md)，工具协议见 [24](24_browsecomp_tool_calls.md)。调度策略变化可以沿用同一 PROFILE，不需要重新收集已有正确轨迹。

## 1. 候选资格、题目范围和完成目标

先按题集顺序对原题规范化去重，再用 MAX_QUESTIONS 限定本次可参与的题目范围，最后在该范围内选择候选：

| 当前状态 | RETRY_FAILED=true | RETRY_FAILED=false |
|---|---|---|
| 已校验正确 | 复用，不调度 | 复用，不调度 |
| 完整但未校验，含裁判判定未知 | 复用，不调度 | 复用，不调度 |
| 完整但明确判错 | 进入候选队列 | 不调度 |
| 采集失败 | 进入候选队列 | 不调度 |
| 未开始或上次中断 | 进入候选队列 | 进入候选队列 |
| 当前题目范围外的历史题目 | 保留，不调度，不计入当前目标 | 同左 |

TARGET_COUNT 是当前范围内累计“已正确 + 完整未校验”数量，排除已判错题，不是本次新增数量，也不是最终正确数量。达到目标就停止提交，即使还有候选或重试额度。旧浏览器记录仍须通过已有的结构与证据检查，不合格记录会失效并等待重采。

## 2. 失败次数与排序规则

每题分别保存：

```text
incorrect_count       = 不同整题尝试中，有效判定为 Incorrect 的次数
collection_fail_count = 已归档的整题采集失败次数
failure_count         = incorrect_count + collection_fail_count
```

默认 CANDIDATE_ORDER=failure-count。启动时按 `(failure_count, 原入库顺序)` 升序构建优先队列；运行中失败后，以更新后的 failure_count 重新入队，同次数按入队先后调度。次数跨启动累计，不会因为重启脚本或调整重试额度清零。首次尝试的题为 0 次，排在已有失败记录的题之前。

例如 A 尚未尝试，B 答错一次，C 采集失败一次，D 答错两次且采集失败一次：

```text
A(0) → B/C(1，按原入库顺序) → D(3)
```

若 A 在本轮采集失败，且有额外整题重试额度，则其计数变为 1，进入已有 1 次失败候选之后、3 次失败候选之前。单 worker 下，所有题起始次数相同时，仍表现为 A→B→C→A→B→C 的轮转。并发时按提交顺序保证优先级；已提交或正在执行的任务不会被抢占，完成顺序不保证与优先级一致。

CANDIDATE_ORDER=original 恢复原策略：每次启动按首次入库顺序选择候选，本轮失败后的额外重试排队尾。历史计数仍正常记账，便于之后切回 failure-count。

| 事件 | 如何计数 |
|---|---|
| 一次整题采集以 failed 结束 | collection_fail_count +1 |
| 新完整轨迹被裁判明确判错 | incorrect_count +1 |
| 同一次尝试在多个校验任务中重复判错 | 不重复增加 |
| 同题再次采集，即使轨迹文本完全相同，随后再次判错 | 新版本按尝试编号再记 1 次 |
| 裁判请求失败、无法解析或返回未知 | 不增加 |
| HTTP 内部重试、可恢复工具错误，整题最终完成 | 不增加采集失败次数 |
| 进程中断，任务恢复为 interrupted | 不增加；该次 claim 没有可确认的终态 |
| 旧浏览器归档因协议/证据校验而失效 | 不增加；失效不是新执行的一次 rollout |
| 同一次尝试同时存在正确和错误的有效判分 | 正确优先，该尝试不计判错；已正确当前轨迹继续复用 |

failure_count 是失败尝试的统计，不代表真实题目难度。网络和执行错误也会降低候选优先级，因此报告同时保留两类次数。

## 3. 参数职责

在各模式原采集 SH 中修改参数；Python 适配器只负责类型解析和调用。以下六个参数相互独立：

| SH 参数 | 类型 / 默认值 | 意义 |
|---|---|---|
| SA_CANDIDATE_ORDER | str；failure-count | failure-count 按累计失败数升序；original 按原入库顺序。本轮重试也使用所选策略；写入 collection.json、配置历史、job 设置与 summary |
| SA_RETRY_FAILED | bool；true | 是否将历史采集失败、明确判错题作为候选；false 同时禁用本轮额外整题重试，不影响未开始和中断题 |
| SA_QUESTION_RETRIES | int；0，非负 | 本次启动中，每题首次采集失败后额外完整 rollout 的上限；2 表示本次最多 3 次。仅 RETRY_FAILED=true 生效，每次从初始提示词重新执行 |
| SA_ATTEMPTS | 正整数；3 | 单个 HTTP 请求的最多传输尝试次数，包含首次请求；不代表整题执行次数，不直接累加失败优先级 |
| SA_MAX_QUESTIONS | int；0，非负 | 可参与的不同题范围；0=全部，正数=题集顺序去重后的前 N 题。失败重试不扩展范围 |
| SA_TARGET_COUNT | 正整数；100 | 当前范围内累计可复用完整轨迹目标；不能超过所选题数，达到后不再提交候选 |

QUESTION_RETRIES 的额度在每次启动重新计算；数据库 attempts 和失败统计跨启动累计。完整但未校验的轨迹不会因为增加 QUESTION_RETRIES 而重采。答案判错由独立的 39 号入口生成，下一次采集启动同步后才进入候选，采集中不在线判分。

模式、system、题集/语料、检索来源仍须与原采集身份兼容。仅改变候选排序、重试额度或目标数量可以原 PROFILE 续收；不要删除状态库绕过身份检查。

## 4. 持久化与旧库迁移

state.sqlite 是状态来源。原 questions、question_attempts、identity_history 保留；新增 collection_outcomes 表和 collection_failure_counts 汇总视图。每条结果独立记账，计数由结果汇总得到，重复启动和重复同步不会反复执行加一。

新采集结果增加 collection_attempt 字段，值为该题的累计尝试编号。39 的 scored.jsonl/verified.jsonl 保留此字段。判分必须同时匹配题目、尝试编号和轨迹指纹；同题新轨迹不会继承旧尝试的判定。旧版没有此字段的记录继续按历史轨迹指纹匹配。

### 4.1 自动迁移与备份

正常续收或 87 的 APPLY_MIGRATION=true 在持有原采集排他锁时迁移旧库。发现旧库尚无 collection_outcomes 表时，使用 SQLite backup API 写出一致性快照，再原子保存为：

```text
state.sqlite.before-failure-history-v1.bak
```

同名备份已存在时保留原备份，不覆盖。迁移保留题目 key、入库顺序、原轨迹和历史尝试，不修改训练协议、提示词或采样内容。迁移前应停止旧版采集进程，并自行备份整个 PROFILE，尤其保留 judgments/。

迁移依次读取历史尝试、当前状态及有效判分清单，恢复能确认的采集失败和答案判错。判分文件继续核对 source、mode、已有 SHA256 和标签格式。仅保留 verified.jsonl 的旧校验目录没有错误题记录，不能从中推断判错次数。已被新轨迹替代的历史判错也可进入历史账本，但不会覆盖当前新轨迹的状态。

### 4.2 历史统计的边界

旧校验文件没有尝试编号。若多次历史尝试生成了完全相同的轨迹，无法区分“重复校验一次尝试”与“不同尝试内容相同”，因此按一个轨迹指纹只记一次，采用保守下界。旧判分已丢失时也不推测次数；attempts=3 不能直接解释成判错三次。

queue_summary.json.history 中：

| 字段 | 含义 |
|---|---|
| schema_version | 失败记账版本，目前为 1 |
| recorded_outcomes | 已记账的尝试/旧轨迹结果数 |
| legacy_outcomes | 无新尝试标识的历史结果数 |
| legacy_counts_are_lower_bounds | 存在旧记录时为 true；旧历史按可确认的证据统计，可能低于实际失败数 |
| claims_without_archived_result | 累计 claim 数减去可见历史尝试数的非负差；可能来自中断或旧记录不完整，不当作失败补记 |
| incorrect_count / collection_fail_count / failure_count | 全库累计判错、采集失败及合计，不限于当前 MAX_QUESTIONS 范围 |

若新旧尝试轨迹文本相同，无编号的旧判分不会应用到新编号尝试。新尝试需使用 39 重新生成带编号的判分。

## 5. 87 离线预览与迁移工具

入口是 scripts/tools/sh/87_collection_queue.sh。只需要 Python 标准库和已有采集目录，不加载题集、tokenizer、模型、Java 或检索索引，不调用教师或裁判。可在 Linux/Bash 或 Windows Git Bash 使用；Windows 可指定 PYTHON_BIN 为支持项目语法的 Python 3.12 路径。

| 参数 | 类型 / 默认值 | 意义 |
|---|---|---|
| SA_COLLECTION_DIR | str；默认 41 的 flash_browser_tools 目录 | 要检查的原采集目录，须包含 state.sqlite；请改为实际模式和 PROFILE |
| SA_CANDIDATE_ORDER | str；failure-count | 本次预览的排序策略，不替代后续采集 SH 的实际配置 |
| SA_RETRY_FAILED | bool；true | 本次预览是否包括历史失败与明确判错题 |
| SA_APPLY_MIGRATION | bool；false | false：只在内存副本迁移、同步和检查；true：在原库备份后落库迁移、同步和检查。两者都不提交采集任务 |
| SA_TARGET_COUNT | int；0，非负 | 0：读取最近 summary.json 的 target；没有历史目标时显示未指定。正数：仅评估该累计目标是否已满足，不修改采集 SH |

预览沿用数据库中最后归档的题目范围，只处理已经入库的题目，不读取完整题集补充新题。后续调大 MAX_QUESTIONS 时，正常采集入口会加载完整题集、加入新题，并重新生成实际启动队列报告。

默认内存预览不改写原 state.sqlite、JSONL 或判分，只创建独立 reports 目录和使用现有排他锁机制。另一进程持有采集锁时明确失败，不能在采集正运行时查看并据此修改状态。

```bash
# 先编辑 87 SH 中的目录、参数，再运行
bash scripts/tools/sh/87_collection_queue.sh
```

每次操作输出一个新的 reports/queue_<时间与后缀>/，其中：

| 文件 | 内容 |
|---|---|
| queue_summary.json | 迁移/同步前后状态、当前范围与全库可复用数、候选数、失败次数分布、目标是否满足、备份位置、迁移模式 |
| candidates.jsonl | 全部候选的实际 rank、原入库位置、题号、题目、状态、累计 attempts 和两类失败次数 |
| questions.jsonl | 全库题目，包括范围外历史；selected、rank 和 reason 解释参与或跳过原因 |
| job.json / console.log / source_*.{py,sh} | 操作配置、状态、日志和脚本快照 |

rank 是候选顺序，不表示该题一定执行。目标可能已满足，或在处理部分候选后满足。remaining_to_target 是还需补齐的可复用数，不是保证调用次数。

APPLY_MIGRATION=true 更新数据库，不重建 trajectories.jsonl/failures.jsonl。随后使用正常采集入口续收时，程序会按数据库重新导出快照；39/40 继续使用各自阶段的标准产物。

## 6. 已收集 496 题时的操作

1. 结束旧采集进程，备份整个原 PROFILE，保留 state.sqlite、judgments/ 和 JSONL。
2. 在 87 SH 填写原采集目录，先保持 APPLY_MIGRATION=false、CANDIDATE_ORDER=failure-count、RETRY_FAILED=true，运行一次。
3. 核对 queue_summary.json 的 before/after 和 history，查看 candidates.jsonl 的失败次数及顺序。496 若是已正确题，应全部继续复用；若是完整未校验轨迹，先执行原流程 39，获得真实判分后再预览；部分已判错时，可复用数量会相应减少。
4. 将 APPLY_MIGRATION=true 后运行 87 落库迁移，或直接运行新版采集入口，由其自动备份并迁移。无需换 PROFILE。
5. 在原采集 SH 设置 CANDIDATE_ORDER=failure-count、RETRY_FAILED=true。初次切换建议 QUESTION_RETRIES=0，每题本次失败后留待后续启动；需要本次追加重试时再增大。
6. 设置累计 TARGET_COUNT，例如题目范围足够时从 496 扩到 600；如果仍为 496 且已有可复用数满足 496，就不会新增。不要误把 TARGET_COUNT=104 当作“新增 104 题”。
7. 正常采集启动后查看 jobs/<collect_run>/queue_summary.json、candidates.jsonl、questions.jsonl，确认实际选题范围和排序。继续执行 39 校验、40 准备训练数据。

正常采集的启动报告是本次开始执行前的快照；运行结束后的累计计数查看根目录 summary.json.failure_history。配置归档记录 candidate_order，轨迹导出仍按题目原顺序，不随候选排序改变。

## 7. 代码与回归检查

| 文件 | 职责 |
|---|---|
| search_comp/experiments/collection_history.py | 结果记账、旧历史回填、判分去重与失败汇总 |
| search_comp/experiments/collection_store.py | 状态持久化、备份迁移、候选过滤、当前判分同步 |
| search_comp/experiments/collection_queue.py | 优先队列、内存预览、迁移操作和队列报告 |
| search_comp/experiments/trajectory_collection.py | 模型/工具执行、并发提交及按新优先级重试 |

```bash
python -m pytest -q tests/test_collection_scheduling.py tests/test_collection_question_limit.py \
  tests/test_trajectory_collection.py tests/test_collection_retrieval.py tests/test_browser_collection.py \
  tests/test_official_native_teacher.py tests/test_tool_call_recovery.py tests/test_shell_config.py
```

测试模拟教师和判分，不调用真实 API。包含 496 条正确轨迹的旧库迁移、内存预览原库字节不变、SQLite 备份内容、重复判分去重、相同文本不同新尝试分别计数、旧判分不覆盖新尝试、优先级重试、题目范围及原顺序兼容模式。
