# 混合训练（mixed）

公共流程见[20 数据](../20_data.md)、[30 训练](../30_training.md)、[40 测试](../40_evaluation.md)，字段见[60](../60_parameters.md)。混合的是合格 prepared 轨迹，不是原始 QA 问答或未经判分的采集结果。

## 1. 父数据与配比

入口为`scripts/data/mixed/sh/00_mix.sh`。DATASETS 是注册来源名到 prepared 目录的 JSON 字典，字段顺序决定 RATIO 顺序；每个父版本需 manifest、train/validation/test 和相同 tokenizer 指纹。

```bash
export SA_DATASETS='{"nq-deepseek-trajectories":"artifacts/datasets/nq-deepseek-trajectories/prepared/nq_flashrag_official_read_qwen35_L16384_s42","triviaqa-deepseek-trajectories":"artifacts/datasets/triviaqa-deepseek-trajectories/prepared/triviaqa_flashrag_official_read_qwen35_L16384_s42"}'
export SA_RATIO=1:0
export SA_TOKENIZER=/models/Qwen3.5-4B
export SA_MAX_LENGTH=16384
export SA_PROFILE=qa_mix_v1
export SA_SEED=42
```

至少两个不同注册来源，比例为等长的非负整数，至少一项>0。1:0 允许只取 NQ 训练样本，但 TriviaQA 父版本和保护题仍保留。完全不需要某来源时从 DATASETS 删除，同时删除其比例项。

当前支持 openseeker-chatml-v3-original-answer 文本轨迹，包括本次全部 official-read；qwen-native-browser-v1 结构化数据不直接进入此混合器。父数据应先完成各自质量筛选，MODELS/训练 MODEL_PATH 与 TOKENIZER 身份一致。

## 2. 采样和隔离

先合并所有父版本独立 benchmark 保护题哈希，包括零权重来源；再按 test→validation→train 处理同题，held-out 超长被过滤也仍占有划分。跨来源同 split 重复题保留靠前一份；零权重 train 不占有效来源候选。

按 MAX_LENGTH 过滤但不截断；比例约分后以最稀缺正权重池决定最大整数批次，无放回采样，用 SEED 打乱 train，不复制稀缺样本。例如 2:1、可用 100:30，最终 60:30。正权重池不能组成一批时报错；0 权重不限制批次数。比例约束轨迹数，不保证 token 占比。

validation/test 保留合格轨迹，比例只控制 train。输出`artifacts/datasets/mixed/prepared/<PROFILE>`，记录父 manifest/split 指纹、实际比例、数量/token 数、剔除原因和合并 isolation。旧父版本无 isolation 时只能保护现有轨迹 held-out，建议从 verified 重建 QA 父版本以补齐独立题库保护。

## 3. 训练与分别测试

```bash
bash scripts/data/mixed/sh/00_mix.sh
bash scripts/plain/mixed/sh/00_train.sh
bash scripts/beacon/mixed/sh/00_train.sh
```

训练 DATASET_NAME=mixed、DATASET_DIR 填混合输出，MODEL_PATH 匹配 TOKENIZER，训练 max_length 不小于混合上限；默认先 PLAN_ONLY 检查。按每个目标数据集的 01_evaluate 填写此 mixed 训练的 TRAINING_RUN，分别报告成绩，不合成无明确权重的总分。

新 QA 固定 official-read 无需覆盖 PROMPT_DATA；使用原始训练提示词的旧评测，需单一且与工具能力匹配的 system/tools。混合不会自动把不同 system 改成同一协议。

## 4. 旧入口

`scripts/data/sh/24_mix_datasets.sh`保留 OpenSeeker/Research/BrowseComp-SFT 的三个显式父目录；空目录跳过，对应比例项也省略，顺序为 OpenSeeker:Research:BrowseComp-SFT。零权重和 test 优先原则相同。旧 11_train_research 也可设 DATASET_NAME=mixed、DATASET_DIR 指向混合输出。
