# SearchAgent 实验手册

项目支持 Plain、Beacon 训练和 Baseline 对照，覆盖五个 QA 数据集、OpenSeeker、Research、BrowseComp-Plus SFT 与本地教师轨迹。正式实验在 Linux 运行，Windows 用于编辑与 CPU 检查。

按 **环境 → 数据 → 训练 → 测试 → 结果** 阅读。通用设置集中维护；数据集文件只写来源、划分、入口和差异，默认值以对应 SH 为准。

| 核心文档 | 内容 |
|---|---|
| [10 环境设置](docs/10_environment.md) | cu126 训练、独立 vLLM 服务、CUDA 扩展与验证 |
| [20 数据处理](docs/20_data.md) | 下载、轨迹采集/校验、计长、质量筛选与划分保护 |
| [30 训练配置](docs/30_training.md) | Plain/Beacon、LoRA、多卡、压缩、蒸馏与 delay |
| [40 测试配置](docs/40_evaluation.md) | 生成/评分、检查点、续测、同题对照与拟合诊断 |
| [60 参数参考](docs/60_parameters.md) | 数据、采集、TRAINING、BEACON、GENERATION、JUDGE 字段 |
| [70 产物与报告](docs/70_artifacts.md) | 目录、指纹、状态、HTML、统计与 Excel |

每个数据集一份说明，名称与脚本/注册标识对齐：

| 数据集 | 文档 | 训练 / 独立评测 |
|---|---|---|
| HotpotQA | [hotpotqa.md](docs/datasets/hotpotqa.md) | train / 公开 dev，含旧 abstracts 流程 |
| NQ | [nq.md](docs/datasets/nq.md) | train / test |
| TriviaQA | [triviaqa.md](docs/datasets/triviaqa.md) | train / test |
| 2WikiMultiHopQA | [2wikimultihopqa.md](docs/datasets/2wikimultihopqa.md) | 发布的 train 子集 / 公开 dev |
| MuSiQue | [musique.md](docs/datasets/musique.md) | answerable train / answerable dev |
| BrowseComp-Plus | [browsecomp-plus.md](docs/datasets/browsecomp-plus.md) | 本地采集、BM25/向量与各协议测试 |
| BrowseComp-Plus SFT | [browsecomp-sft.md](docs/datasets/browsecomp-sft.md) | 独立上游轨迹来源、分片适配与保护题 |
| BrowseComp | [browsecomp.md](docs/datasets/browsecomp.md) | 在线基准及搜索/摘要/裁判服务 |
| OpenSeeker | [openseeker.md](docs/datasets/openseeker.md) | 上游轨迹下载、处理、训练 |
| Research | [research.md](docs/datasets/research.md) | 上游轨迹与正确性筛选 |
| 混合训练 | [mixed.md](docs/datasets/mixed.md) | 命名来源、零权重和跨数据集隔离 |

新 QA 的统一入口：

```text
scripts/data/<dataset>/sh/
  00_assets.sh → 01_questions.sh → 02_collect.sh → 03_judge.sh → 04_prepare_sft.sh
scripts/{plain,beacon}/<dataset>/sh/00_train.sh
scripts/{plain,beacon,baseline}/<dataset>/sh/01_evaluate.sh
```

下载入口统一支持[镜像、加速与断点续传](docs/20_data.md#download-transport)。编辑 SH 后执行同名脚本；00_assets 按数据集文档逐次修改 PHASE。NQ 默认以 verify 复用已有 flashrag_v1/wiki18_100w prepared 和索引；其他三套 QA 默认 official_v1 官方语料/证据，共享 wiki18_100w 可选。MuSiQue 默认 official_v2。五套 QA 的统一资源入口均可 verify 已有环境，后续按选题→采集→Judge→SFT 继续；已完成阶段直接跳过，旧 HotpotQA 已 Judge 轨迹可直接运行旧 45。NQ+MuSiQue 的单跳关联保护随 SFT 冻结；续收使用原 PROFILE，新增产物使用新 PROFILE。旧编号脚本保留，对照关系写在所属数据集文件。

预处理 tokenizer 与训练模型身份必须一致；独立 dev/test 不进入教师训练；三方法对照固定题集、提示词、检索与预算。新 QA 报告 answer-only EM/F1，旧 HotpotQA 官方支持事实分数和 BrowseComp-Plus 裁判分数分别报告。

代码位于 `search_comp/{data,offline,experiments,trainer,evaluation,workflows}`，产物位于 `artifacts/`。检查命令和文档维护规则见 [docs/README.md](docs/README.md)。
