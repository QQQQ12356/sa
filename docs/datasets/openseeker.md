# OpenSeeker（openseeker）

公共设置见[20 数据](../20_data.md)、[30 训练](../30_training.md)、[40 测试](../40_evaluation.md)、[60 参数](../60_parameters.md)。本数据是已有搜索轨迹，不需要重新生成教师回答。

## 1. 来源与身份

polar 来源为 PolarSeeker/OpenSeeker-v1-Data，zephyr 来源为 Zephyr271828/openseeker_v1_sft；本地联合输入可用 combined。训练 DATASET_NAME 统一为 openseeker，SOURCE 保留 polar/zephyr/combined，不与 Research 互换。下载解析实际 commit、保留原始分片及 JSONL 导出清单。

## 2. 数据处理

```bash
bash scripts/data/sh/10_download_openseeker.sh
bash scripts/data/sh/20_prepare_openseeker.sh
# 可选二次筛选
bash scripts/data/sh/22_select_openseeker.sh
```

10 选择 SOURCE/REVISION/HF_ENDPOINT；20 填写下载输出的 SNAPSHOT_DIR，或清空它并用 INPUTS 列出本地文件。MODELS 为训练使用的本地 tokenizer 路径；默认 PROFILE=qwen35_L16384_s42、最大 16,384 tokens、CORRECTNESS=Correct、OBSERVATIONS=any，超长整条过滤。

正确性读取原始 trajectory correctness 标签，不重新判分；Correct/Incorrect 精确匹配，any 包含缺失/未知。默认轨迹划分约 96/2/2，按题目哈希分组，公开 held-out 优先保持。22 复用父计长，指定 PREPARED、新 PROFILE、TOKENIZER 和筛选条件；新 tokenizer 需重新预处理。父 normalized 和原始引用应保留。

## 3. 训练与独立测试

```bash
bash scripts/plain/sh/10_train_openseeker.sh
bash scripts/beacon/sh/10_train_openseeker.sh
```

MODEL_PATH 须与计长一致，DATASET_DIR 填 prepared；先设 PLAN_ONLY=true。OpenSeeker 没有本目录中的新 QA 00–04 入口；训练后选择目标 benchmark 的测试脚本，固定协议、语料和同题范围，不把其轨迹 test 当成独立标准答案。与其他来源混合见[mixed](mixed.md)。
