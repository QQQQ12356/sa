# MuSiQue（musique）

采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](../60_parameters.md#get-document)。

公共配置：[环境](../10_environment.md) · [数据处理](../20_data.md) · [训练](../30_training.md) · [测试](../40_evaluation.md) · [参数](../60_parameters.md)。

## 1. 数据与评测范围

| 项目 | 设置 |
|---|---|
| 原始数据 | MuSiQue-Ans v1.0；镜像 qingfei1/R-Search_datasets 的 data/corpus/musique/musique_ans_v1.0_{train,dev,test}.jsonl |
| 采集 | 仅 answerable train，默认 3/4-hop；HOPS=[2,3,4]可选择全部跳数 |
| 独立评测 | 有答案的 answerable dev；原 test 无答案，仅作排除保护 |
| 语料 | 全部 train/dev/test 候选段落与干扰项组成的共享池，按规范化标题+正文去重 |
| 索引 | SQLite FTS5 BM25，非完整 Wikipedia、非官方预建索引 |
| 轨迹身份 | musique-deepseek-trajectories |
| 指标 | answer-only、别名最大 EM/F1，不输出支持事实/joint 指标 |

来源参考：[原始发布](https://github.com/StonyBrookNLP/musique)、[镜像目录](https://huggingface.co/datasets/qingfei1/R-Search_datasets/tree/main/data/corpus/musique)。实际下载 commit 固定在 raw/source.json；REVISION 空时首次解析 main，之后复用 pin，改变 commit 要换 VERSION。

语料仅写标题和段落正文，不写答案、分解或支持标签。dev/test 候选可检索不代表其问题可用于训练；选题自动排除其 ID 与规范化问题。段落 ID 为 musique-<sha256>，不能用每题局部 idx 代替。3/4-hop 是问题结构，不保证工具调用轮数。

## 2. 数据处理入口

```bash
# 同一 VERSION=official_v2，逐次设置 PHASE=download-data→download-corpus→prepare→index
bash scripts/data/musique/sh/00_assets.sh
bash scripts/data/musique/sh/01_questions.sh
bash scripts/data/musique/sh/02_collect.sh
bash scripts/data/musique/sh/03_judge.sh
bash scripts/data/musique/sh/04_prepare_sft.sh
```

| 阶段 | 关键设置 |
|---|---|
| 资源 | BENCHMARK_DIR 后续填写 artifacts/benchmarks/musique/official_v2；download-data 取 train，download-corpus 取 train/dev/test；没有 CORPUS_LIMIT 参数 |
| 索引导入 | PHASE=download-index 可替代 index，显式填 INDEX_REPO，来源/语料/哈希/标题权重必须匹配；无默认官方 SQLite 下载地址 |
| 已有环境 | PHASE=verify、HF_HUB_OFFLINE=1 校验已有 prepared/语料/索引和关联清单，不下载或重建；已有选题/采集/verified 可分别从 02/03/04 继续 |
| 选题 | PROFILE=musique_train_v2；HOPS 默认[3,4]，SELECTION=shuffle、SEED=42、LIMIT=0 |
| 覆盖 | COVERAGE_POLICY=complete 逐一核验支持段落 ID、标题和完整正文；all 保留并标记未确认覆盖；coverage.jsonl 保存核查结果 |
| 额外保护 | PROTECTED_QUESTIONS 提供其他 benchmark 题集，记录 SHA256 |
| 采集 | PROFILE=musique_official_v2，QUESTIONS_DIR 填 01 输出，片段 tokenizer 用本地 Qwen3-0.6B，TARGET_COUNT 先用 5 |
| 裁判/SFT | 03 只接受本来源；04 用完整 verified.jsonl，PROFILE=musique_association_read_qwen35_L16384_s42，MODELS 与训练路径一致 |

00_assets 的 download-data/download-corpus 同时下载官方 dev/test 单跳种子排除文件；PHASE=download-associations 可为已有 benchmark 独立补齐。该文件通过固定镜像 commit+SHA256 校验，与候选池资源的 REVISION 独立。SFT 从 benchmark/raw 读取并冻结规则；NQ+MuSiQue 混合会合并它，零权重 MuSiQue 仍保护全部种子。具体来源与升级步骤见 [NQ 关联保护](nq.md#association) 和[混合](mixed.md#association)。MuSiQue 仍优先使用自己的官方候选资源，不把 wiki18 作为本入口的替换语料。

教师/学生协议与其他 QA 相同：native teacher、BM25、top-5/512，默认允许 get_document 读取全文。支持事实、分解、答案别名保留本地，不进入教师请求。解释引用需可追溯，但引用校验不替代语义蕴含判断。SFT 超长整条过滤，错误桶/长度变化从 verified 另建 PROFILE 重新处理。

## 3. 训练与测试入口

```bash
bash scripts/plain/musique/sh/00_train.sh
bash scripts/beacon/musique/sh/00_train.sh
bash scripts/baseline/musique/sh/01_evaluate.sh
bash scripts/plain/musique/sh/01_evaluate.sh
bash scripts/beacon/musique/sh/01_evaluate.sh
```

训练 DATASET_NAME=musique-deepseek-trajectories，DATASET_DIR 填 04 输出；默认 PLAN_ONLY=true。测试使用原 dev 中的有答案/answerable 题，语料仍是候选池。Plain/Baseline 先用同一测试 SH 的 serve PORT 启动服务；Beacon 本地运行。混合实验可填写 mixed 训练目录，仍保留本数据集划分保护。

## 4. 旧编号对应

`scripts/data/sh/46_prepare_musique.sh`、47_prepare_musique_deepseek、48_collect_musique_deepseek、49_judge_musique_deepseek、50_prepare_musique_deepseek_sft 分别对应 00–04，SH/PY 后缀保持原样，逻辑相同。旧编号默认目录与 PROFILE 保留，嵌套入口默认使用 official_v2 和带 association 的新 SFT PROFILE。旧训练也可用 11_train_research，设置本来源。跨数据集测 BrowseComp-Plus 时按训练模式选择 official 或 official-read 入口并按其要求排除训练重合，不能将不同语料成绩等同。
