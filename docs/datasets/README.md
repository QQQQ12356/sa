# 数据集索引

文件名使用脚本目录/注册标识，小写并保留原连字符。每个数据集只保留一份说明，含来源与划分、数据处理、训练、测试和特例。

公共设置见[环境](../10_environment.md)、[数据](../20_data.md)、[训练](../30_training.md)、[测试](../40_evaluation.md)、[参数](../60_parameters.md)、[报告](../70_artifacts.md)。

| 标识 | 文档 | 训练身份 / 评测范围 |
|---|---|---|
| hotpotqa | [HotpotQA](hotpotqa.md) | hotpotqa-deepseek-trajectories / 公开 dev，另含旧 abstracts |
| nq | [NQ](nq.md) | nq-deepseek-trajectories / test |
| triviaqa | [TriviaQA](triviaqa.md) | triviaqa-deepseek-trajectories / test |
| 2wikimultihopqa | [2WikiMultiHopQA](2wikimultihopqa.md) | 2wikimultihopqa-deepseek-trajectories / 公开 dev |
| musique | [MuSiQue](musique.md) | musique-deepseek-trajectories / answerable dev |
| browsecomp-plus | [BrowseComp-Plus](browsecomp-plus.md) | 本地 deepseek 轨迹与离线 benchmark |
| browsecomp-sft | [BrowseComp-Plus SFT](browsecomp-sft.md) | 独立上游轨迹来源与分片处理 |
| browsecomp | [BrowseComp](browsecomp.md) | 在线 benchmark，使用独立搜索/抓取/摘要/裁判服务 |
| openseeker | [OpenSeeker](openseeker.md) | polar/zephyr/combined 轨迹，DATASET_NAME=openseeker |
| research | [Research](research.md) | research 轨迹，示范 held-out 不是 benchmark 金标准 |
| mixed | [混合训练](mixed.md) | mixed，允许零权重，合并所有来源保护题 |

前四套 QA 共享固定 FlashRAG 问答快照，默认使用各自官方语料/证据；共享 wiki18_100w 保留为显式可选项。MuSiQue 使用自己的候选段落池；NQ+MuSiQue 按官方单跳种子清单补充关联题排除。新 QA/本地轨迹的 prepared validation/test 来自原 train；独立 benchmark 划分及计分口径以每份文件为准。
