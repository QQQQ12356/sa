# Research（research）

公共设置见[20 数据](../20_data.md)、[30 训练](../30_training.md)、[40 测试](../40_evaluation.md)、[60 参数](../60_parameters.md)。Research 与 BrowseComp-Plus 上游 SFT 是不同来源。

## 1. 来源与身份

来源为 AmanPriyanshu/tool-reasoning-sft-RESEARCH-OpenSeeker-v1-Data，SOURCE/DATASET_NAME 均为 research。它是已有工具推理示范，held-out 示范不等于独立 benchmark 金标准。

## 2. 数据处理

```bash
bash scripts/data/sh/11_download_research.sh
bash scripts/data/sh/21_prepare_research.sh
# 可选二次筛选/统计
bash scripts/data/sh/23_select_research.sh
bash scripts/tools/sh/83_research_statistics.sh
```

下载固定实际 commit 和全部分片；21 选择 SNAPSHOT_DIR 或 INPUTS、MODELS、新 PROFILE 和长度。默认 PROFILE=qwen35_L16384_s42，最大 16,384 tokens、正确性 any，并要求工具观测。

正确性优先读取 trajectory_correctness，缺失才兼容 trajectory correctness；统一保存 correctness。不根据 demonstration_final_response 或 answer_source 猜对错。CORRECTNESS=Correct/Incorrect 精确匹配原标签，any 不筛标签；原始缺少标签时 Correct 可能得到空集。旧版未读取新字段的 prepared 应从相同原始数据另建 PROFILE 重做。

23 使用已有计长与标签，不重新判分/分词；想扩大范围仍从拥有 normalized 文件的父版本筛选。默认哈希分组划分约 96/2/2，超长不截断；检查 manifest.correctness、rejected 和实际 split 数量。

## 3. 训练与独立测试

```bash
bash scripts/plain/sh/11_train_research.sh
bash scripts/beacon/sh/11_train_research.sh
```

设 DATASET_NAME=research、DATASET_DIR 为 21/23 输出，MODEL_PATH 与 tokenizer 一致，先 PLAN_ONLY 检查。训练后按目标数据集文档进行独立生成测试；训练题重生成只用于拟合。混合配比见[mixed](mixed.md)，不同标签筛选先各自处理再混合。
