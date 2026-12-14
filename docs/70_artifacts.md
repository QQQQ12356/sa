# 70 产物与报告

产物均在项目根 `artifacts/`，输入可用 Linux 绝对路径。VERSION/PROFILE 由操作者命名；操作 RUN_NAME 追加 UTC 时间和唯一后缀。不要覆盖已有 prepared、索引或实验，也不要手改清单绕过指纹。

## 1. 目录与身份

```text
artifacts/
  environments/                         安装日志与实际依赖记录
  cache/                                Hub/Torch/XDG缓存
  models/<name>/<commit>/                模型、tokenizer与下载manifest
  benchmarks/<dataset>/<VERSION>/
    raw/                                下载身份与原件
    prepared/                           题目/语料及其manifest
    index.sqlite + index.manifest.json   SQLite索引；BCP另有官方检索资产
    vector_indexes/dpr-nq/              NQ 可选，含 index/、model/、data/、passages.sqlite 和 manifest.json
    jobs/                               各准备阶段的日志与脚本
  datasets/<source>/
    questions/<PROFILE>/                 选定train题与来源（QA）
    collections/<mode>/<PROFILE>/        原生API轨迹、状态库、判分
    prepared/<PROFILE>/                  train/validation/test及计长/隔离manifest
      trajectory_quality.json            NQ 开启质量审计或过滤时的配置、命中与排除数量
      measurements.jsonl                 逐条计量，开启时附 trajectory_quality 指标与规则
      rejected.jsonl                     实际拒绝记录及原因
  experiments/<method>/<source>/<RUN>/
    models/model/                        最终模型、checkpoint、train_summary
    evaluation/<benchmark>/<EVAL>/       生成与scores/recovery
  experiments/baseline/untrained/        Baseline评测，无训练权重
  reports/benchmarks/<RUN>/              Excel与导出清单
```

QA prepared 包含 train.jsonl、protected.jsonl、questions.jsonl（独立评测）、corpus.jsonl；MuSiQue 和旧 HotpotQA 保留各自布局。datasets/prepared 的 test.jsonl 是轨迹测试划分，两者不可互换。语料缓存路径可能是绝对路径，迁移机器后按资源准备流程建立新版本，不改写旧清单。

官方 QA 资源的 `raw/corpus.manifest.json` 记录 corpus_source、资源 URL/Hub commit、本地路径和 SHA256；`prepared/manifest.json` 另记录 corpus_scope、corpus_chunk_words、corpus_limit、duplicate_documents、excluded_related 与实际输出数。官方证据池不自动标为完整维基，本地导入不自动声明完整。NQ/MuSiQue 的 `raw/musique_associations.manifest.json` 固定单跳种子来源；新 NQ prepared 还保存 `associations.json` 及 association_guard_sha256。SFT/mixed 的 `isolation.association_guard` 冻结合并规则与来源证明，mixed 的 `excluded.musique_singlehop_association` 记录排除条数；原始 NQ ID 只留在本地记录中。

| 文件 | 检查内容 |
|---|---|
| job.json | operation、status、配置、代码摘要；失败状态不改成 complete |
| source_launcher.sh / source_script.py / source_download.sh | 当次真实参数和执行器快照，不以当前编辑文件代替历史配置 |
| train.yaml / experiment.json | 训练最终设置、数据来源/指纹及方法；plan 不能当 train |
| manifest.json | 文件哈希、协议、tokenizer、计数；QA 含 isolation，mixed 含父版本指纹 |
| console.log | 标准输出/错误及心跳；有心跳不保证底层计算未阻塞 |
| evaluation.json / results/manifest.json | 实际模型、所选题 ID/顺序、语料与生成设置、预测 SHA256 |
| predictions.jsonl | 逐题 status、实际工具轨迹、final_response、耗时和预算统计 |
| scores/<RUN>/results/summary.metrics.json | 完成状态、指标与分母；逐题在 per_question.json/judge.jsonl |

下载入口的 job.json 另有 download 配置，保存实际模式、endpoint、文件/连接并发和持久缓存位置。外部 Hub 的部分文件与 receipt 位于 artifacts/cache/downloads，不混入 raw/model 输入；共享 wiki 复用原专用目录。源 .part/.aria2/.download.json 需一同保留。

教师目录中的 collection.json/identity_history.json 保存当前身份及 revision；state.sqlite 保存题目、尝试、失败计数和判分去重。api_messages/api_responses/tool_executions 保存原始教师历史，messages 是学生轨迹。judgments/<RUN>的 scored/verified 和 manifest 共同构成 SFT 输入证据。

progress.json、summary.json 和 jobs/*的 queue_summary/candidates/questions 解释当前范围、目标和跳过原因。completed 是当前范围可复用数，completed_total 是全库数；导出可能保留范围外记录，不直接用 JSONL 行数解释本次目标。首次旧库迁移保留一致性备份。error_history 缺失与已知 0 要区分；89 兼容副本附 legacy_zero.json 和行级假设。

## 2. HTML 与数据统计

编辑对应 SH，再运行：

| 工具 | 主要参数 | 用途 |
|---|---|---|
| `scripts/tools/sh/80_dataset_report.sh` | DATASET_DIR、SPLIT、LIMIT、OFFSET、TITLE | 浏览 prepared、采集/判分目录或单个 JSONL，报告在输入旁 reports/ |
| `scripts/tools/sh/81_prediction_report.sh` | METHOD、BENCHMARK、EVALUATION_DIR、SCORE_DIR | 导出 NQ、HotpotQA、TriviaQA、MuSiQue、2WikiMultihopQA、BrowseComp/Plus 的预测轨迹及判分；SCORE_DIR 空时匹配可用评分，含 judge 失败诊断 |
| `scripts/tools/sh/83_research_statistics.sh` | 以 SH 为准 | Research 分布统计 |
| `scripts/tools/sh/88_trajectory_bucket_report.sh` | DATASET_DIR、SPLIT、ERROR_METRIC、BUCKETS、SCORE_DIR | 数据/准备/评分错误桶 JSON 和 CSV，SCORE_DIR 可空 |
| `scripts/tools/sh/87_collection_queue.sh` | COLLECTION_DIR、CANDIDATE_ORDER、RETRY_FAILED、APPLY_MIGRATION | 预览旧库迁移和候选队列，默认内存副本 |
| `scripts/tools/sh/89_assume_legacy_error_zero.sh` | DATASET_DIR、PROFILE、REASON | 显式生成 unknown 按 0 的新副本，不改原库 |

80 的 SPLIT=auto 自动选输入类型；all 避免同时重复计算 scored 与 verified。80 的 LIMIT=-1/0 均全量，这是报告语义，与 QA 选题 0 全量、生成 LIMIT=-1 全量不同。HTML 不重新计长或判分，分布/筛选计数以 manifest 为准。

81 每次导出一个已完成测试任务的全部预测，保留原始 `messages`、工具调用、检索记录、参考答案（含已保存的别名）及已有 EM/F1。编辑 SH 的 `SA_METHOD`、`SA_BENCHMARK` 和 `SA_EVALUATION_DIR`，例如 NQ 使用 `SA_BENCHMARK=nq`，并将目录指向对应的 `evaluation/nq/<测试标签>`；HotpotQA、TriviaQA 分别使用 `hotpotqa`、`triviaqa`。默认示例路径中的测试集名称随 `SA_BENCHMARK` 切换，仍需填写实际训练/测试标签及方法路径。运行 `bash scripts/tools/sh/81_prediction_report.sh` 后，离线报告写入 `<EVALUATION_DIR>/reports/html_<时间戳>_<唯一后缀>/predictions.html`。QA 的逐题 EM/F1 从匹配评分目录中的 `per_question.json` 读取，存在 `judge.jsonl` 时同时展示 Judge；两者取自同一次评分。没有评分结果也可导出轨迹，页面显示未评分。不同数据集分别设置并运行即可。报告只展示预测文件中已保存的轨迹。

88 可将已有逐题分数按错误历史关联；历史假设数单独报告，不因假设变更答案正确率。拟合和独立测试的报告不混成同一成绩，见[40](40_evaluation.md#diagnostics)。

<a id="excel"></a>

## 3. Excel 汇总

```bash
python -m pip install -r requirements/tools-export.txt
bash scripts/tools/sh/82_benchmark_excel.sh
```

| 参数 | 含义 |
|---|---|
| INPUTS | 目录或 summary.metrics.json 路径的非空 JSON 数组；目录递归扫描，每项需存在且找到摘要，不支持通配符 |
| OUTPUT_DIR | 项目 artifacts 内的输出父目录，默认 artifacts/reports/benchmarks，不是 xlsx 路径 |
| RUN_NAME | 导出标签，生成新目录，不覆盖 |
| INCLUDE_DETAILS | 默认 true，导出逐题/裁判；false 只保留 summary 和 metrics |
| INCLUDE_INCOMPLETE | 默认 false，仅完整摘要且标准 job 完成才纳入；true 用于诊断，保留原状态 |

工具只读取已有结果，无需模型/GPU/API。只扫描精确文件名 summary.metrics.json，输入路径去重，各次评分重试分别保留，不自动选择最高分、最新分或跨实验平均。复制的独立摘要缺少身份时留空，不从目录名猜测；源模型/语料不需要仍可访问，但导出不替代原测试的来源核验。

输出 benchmark_scores.xlsx、export_manifest.json、操作脚本与日志。summary 一行一份评分，metrics 逐字段展开，details 一行一条逐题记录；不同表用本次 score_id 关联。比例沿用源文件，不自动乘 100，显示四位小数仍保留原精度，空值不变成 0。模型文本按字符串写入，不作为公式。详情太长时按 Excel 限制截断并记录在清单，JSON 源文件仍应保留。

## 4. 性能与结果解读

完整 QA/基准分母、缺失预测数、评分 complete 必须同时查看；恢复子集与全量、训练题与独立题、不同语料/提示词不直接合成总分。Beacon 同时报告训练/生成模式、压缩比例、输出长度和工具次数；delay 逐轮耗时包含提交与重放，缓存 token 差不是全部计算量。

CPU 机制微基准可用 `python tests/benchmark_beacon_generation.py`，输出 artifacts/beacon_incremental_benchmark.json；小模型收益不代表 4B GPU 实测收益。更多错误定位先看原 job、console、rejected/measurements 和裁判诊断，再建立新实验修复。
