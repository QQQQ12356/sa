# BrowseComp-Plus SFT（browsecomp-sft）

这是上游工具轨迹来源，与 Research、本地 DeepSeek 采集来源分开。公共设置见[数据处理](../20_data.md)、[训练](../30_training.md)、[测试](../40_evaluation.md)、[参数](../60_parameters.md)。benchmark 语料和测试协议见 [BrowseComp-Plus](browsecomp-plus.md)。

## 1. 来源与身份

SOURCE/DATASET_NAME 固定为 browsecomp-sft，产物在 artifacts/datasets/browsecomp-sft/。它与 browsecomp-plus-deepseek-trajectories 不互换；文件名和训练注册身份保持一致。

## 2. 下载与预处理

固定发布见[上游快照](https://huggingface.co/datasets/AmanPriyanshu/tool-reasoning-sft-RESEARCH-grill-lab-browsecomp-plus-runs-data-cleaned-rectified/tree/1a67da5e15590e15fc962035a75cd427a47070b2)。

| 分片 | 处理约束 |
|---|---|
| syn_planner.parquet | 默认辅助分片，19,505 条网页搜索/抓取轨迹，含 HotpotQA 等来源；保留计划评测题文件作保护 |
| data.parquet | 主分片 30,355 条，已确认与 BrowseComp/Plus 同题或含长改写；显式选择、提供原题归并参考，并隔离目标评测题 |

```bash
bash scripts/data/sh/12_download_browsecomp_sft.sh
bash scripts/data/sh/25_prepare_browsecomp_sft.sh
# 可选：复用计长重新筛选
bash scripts/data/sh/26_select_browsecomp_sft.sh
```

25 填写 SNAPSHOT_DIR 或 INPUTS（二者互斥）、SHARDS、MODELS、新 PROFILE，以及 CANONICAL_QUESTIONS/PROTECTED_QUESTIONS。参考题只需 JSONL，无需先建索引；保护路径示例若仍为 v1，应改成实际准备的版本（如 v2）的 questions.jsonl，不能因旧路径不存在而清空保护。主分片单个 row group 较大，WORKERS 应与主机内存匹配。

SYSTEM_PROMPT_MODE 默认 by-shard：MAIN_PROMPT_MODE=official，PLANNER_PROMPT_MODE=normalized。主分片可 official-read，辅助分片只 normalized/original；也可显式选择统一模式。切换模式须新 PROFILE 并重新计长。原始 system 模式保留原始调用协议，不能当作 46 的浏览器数据。多个 system 混合时，original 测试需明确选择单一 system/tools 的 PROMPT_DATA。

## 3. 训练与测试

训练复用`scripts/<method>/sh/11_train_research.sh`，设 DATASET_NAME=browsecomp-sft，目录指向 25/26 输出。预处理检查 manifest 和 rejected 中的 protected_question/unresolved_benchmark_question，不以示范最终回答补成 benchmark 金标准。
