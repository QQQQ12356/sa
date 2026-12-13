# 数据集索引

采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](../60_parameters.md#get-document)。

文件名使用脚本目录/注册标识，小写并保留原连字符。每个数据集只保留一份说明，含来源与划分、数据处理、训练、测试和特例。

公共设置见[环境](../10_environment.md)、[数据](../20_data.md)、[训练](../30_training.md)、[测试](../40_evaluation.md)、[参数](../60_parameters.md)、[报告](../70_artifacts.md)。

| 标识 | 文档 | 训练身份 / 评测范围 |
|---|---|---|
| hotpotqa | [HotpotQA](hotpotqa.md) | hotpotqa-deepseek-trajectories / 公开 dev，另含旧 abstracts |
| nq | [NQ](nq.md) | nq-deepseek-trajectories / test，BM25 或 [DPR](nq.md#dpr)，[采集与续收](nq.md#teacher-prompt)，[SFT 轨迹质量过滤](nq.md#trajectory-quality) |
| triviaqa | [TriviaQA](triviaqa.md) | triviaqa-deepseek-trajectories / test |
| 2wikimultihopqa | [2WikiMultiHopQA](2wikimultihopqa.md) | 2wikimultihopqa-deepseek-trajectories / 公开 dev |
| musique | [MuSiQue](musique.md) | musique-deepseek-trajectories / answerable dev |
| browsecomp-plus | [BrowseComp-Plus](browsecomp-plus.md) | 本地 deepseek 轨迹与离线 benchmark |
| browsecomp-sft | [BrowseComp-Plus SFT](browsecomp-sft.md) | 独立上游轨迹来源与分片处理 |
| browsecomp | [BrowseComp](browsecomp.md) | 在线 benchmark，使用独立搜索/抓取/摘要/裁判服务 |
| openseeker | [OpenSeeker](openseeker.md) | polar/zephyr/combined 轨迹，DATASET_NAME=openseeker |
| research | [Research](research.md) | research 轨迹，示范 held-out 不是 benchmark 金标准 |
| mixed | [混合训练](mixed.md) | mixed，允许零权重，合并所有来源保护题 |

前四套 QA 共享固定 FlashRAG 问答快照。NQ 默认复用已有 wiki18_100w prepared/索引，其他三套默认使用各自官方语料/证据，并保留共享 wiki 选项。MuSiQue 使用自己的候选段落池；NQ+MuSiQue 按官方单跳种子清单补充关联题排除。五套 QA 的统一资源入口支持 PHASE=verify 复用已有环境，后续采集/Judge/SFT 沿用旧 HotpotQA 的核心流程；已跑通的旧 HotpotQA 继续使用原入口和产物。新 QA/本地轨迹的 prepared validation/test 来自原 train；独立 benchmark 划分及计分口径以每份文件为准。
