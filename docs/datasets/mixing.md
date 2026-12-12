# 混合轨迹训练

入口是 `scripts/data/mixed/sh/00_mix.sh`；单数据集操作见 [核心手册](README.md)。旧 `scripts/data/sh/24_mix_datasets.sh` 继续支持原 OpenSeeker、Research、BrowseComp-SFT 配方。新入口使用命名来源映射，无需为每增加一个数据集改 Python 函数签名。

先对每个来源执行本地裁判及 `04_prepare_sft`，使用相同 MODELS/tokenizer 路径及计长指纹。INPUTS 是该来源的 verified 数据，不在混合步骤读取原始 QA 问答或绕过轨迹质量校验。当前混合器支持 `openseeker-chatml-v3-original-answer` 统一文本轨迹，包括本次的全部 `official-read`；结构化 `qwen-native-browser` 需保持原独立流程，不能直接作为本混合器父版本。

例如在 `00_mix.sh` 中填写：

```bash
export SA_DATASETS='{"hotpotqa-deepseek-trajectories":"artifacts/datasets/hotpotqa-deepseek-trajectories/prepared/hotpotqa_flashrag_official_read_qwen35_L16384_s42","nq-deepseek-trajectories":"artifacts/datasets/nq-deepseek-trajectories/prepared/nq_flashrag_official_read_qwen35_L16384_s42","triviaqa-deepseek-trajectories":"artifacts/datasets/triviaqa-deepseek-trajectories/prepared/triviaqa_flashrag_official_read_qwen35_L16384_s42","musique-deepseek-trajectories":"artifacts/datasets/musique-deepseek-trajectories/prepared/musique_official_read_qwen35_L16384_s42"}'
export SA_RATIO=2:1:0:1
export SA_PROFILE=qa_mix_2101_s42
export SA_TOKENIZER=/models/Qwen3.5-4B
export SA_MAX_LENGTH=16384
export SA_SEED=42
```

RATIO 按 DATASETS 的 JSON 字段顺序解释；上例为 HotpotQA:NQ:TriviaQA:MuSiQue。只接纳非负整数，至少一项大于 0，至少配置两个不同来源；`2:0` 允许只从一个来源取训练样本。零权重来源仍需有完整父版本 manifest 和三个划分文件，其保护集合及 validation/test 仍参与混合。

采样流程：

1. 校验每个父版本的来源、统一文本协议和 tokenizer 身份，记录 manifest 及 split SHA256。
2. 合并所有父版本冻结的独立 benchmark 保护题哈希。保护范围包括未收集到轨迹的 dev/test 原题，以及零权重来源的原题。
3. 依次处理 `test → validation → train`，高优先级的同题不能流入低优先级，即使 held-out 轨迹超长被过滤，它仍占有该划分。来源为 0 的 train 不参与候选；相同划分跨来源同题保留先出现的一份。
4. 根据 tokenizer 长度过滤，不截断。比例先约去公因数，再按最紧缺的正权重池决定批次数，无放回抽样并用 SEED 打乱 train。不会上采样复制稀缺来源。
5. 导出三个 split、来源计数、剔除原因、实际比例、父指纹和冻结 isolation。比例只控制 train，validation/test 保留合格样本。

例如约分后比例为 2:1，可用样本为 100:30，则最终取 60:30。某个正权重来源不足以取一个批次时直接报错；应降低比例的最小配额或收集更多合格轨迹。为 0 的来源不会限制批次数。跨来源 train 重复题由靠前的有效来源优先保留，字段顺序因此同时影响确定性的去重归属。

运行：

```bash
bash scripts/data/mixed/sh/00_mix.sh
# 再编辑下列之一的 DATASET_DIR 为刚输出的目录
bash scripts/plain/mixed/sh/00_train.sh
bash scripts/beacon/mixed/sh/00_train.sh
```

训练 DATASET_NAME 固定为 `mixed`，MODEL_PATH 应与混合时 TOKENIZER 一致。默认 PLAN_ONLY=true，检查通过后按需改为 false。所有 `scripts/<method>/<dataset>/sh/01_evaluate.sh` 均可把 TRAINING_RUN 指向 mixed 训练实验，再分别在对应 held-out 集评分；无需把评测数据集混成一个总分。

旧 prepared 数据如果没有 isolation，可重新从现有 verified.jsonl 预处理，补入完整 benchmark 保护范围。混合器仍保护旧父版本现有的 trajectory validation/test，但不能凭空恢复未记录的独立 benchmark 原题。新 QA 评测入口会检查实际训练题与目标 held-out 的重合并拒绝冲突。推荐先重新准备全部 QA/MuSiQue 父版本，再混合。
