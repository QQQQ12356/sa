# 文档导航与维护

采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](60_parameters.md#get-document)。

通用手册采用 `NN_topic.md` 命名，按实验顺序排列；数据集采用 `datasets/<dataset>.md`，标识与脚本目录、benchmark 或数据来源保持一致。入口是 [项目首页](../README.md)，数据集索引是 [datasets/README.md](datasets/README.md)。

| 文件 | 唯一维护的内容 |
|---|---|
| [10_environment.md](10_environment.md) | 安装、驱动/运行库边界、服务环境、健康检查 |
| [20_data.md](20_data.md) | 下载、选题、教师协议、质量、划分及隔离 |
| [30_training.md](30_training.md) | 训练配置及 Plain/Beacon 方法差异 |
| [40_evaluation.md](40_evaluation.md) | 测试配置、检查点、评分、续测及对照规则 |
| [60_parameters.md](60_parameters.md) | 字段含义、类型、限制及参数联动 |
| [70_artifacts.md](70_artifacts.md) | 来源记录、日志、目录、报告与导出 |
| [datasets/](datasets/README.md) | 每个数据集的来源、划分、脚本、特殊参数及指标 |

原 Plain/Beacon 两份手册合并为 30；原检查点、训练集评测、续测合并为 40；原教师、多调用、调度、质量合并为 20；原检索、SFT 和基准说明归入相应数据集；原报告说明归入 70。旧文档可从 Git 历史查阅，当前目录不保留重复正文。

逻辑参数 `MODEL_PATH` 对应 `SA_MODEL_PATH`，`TRAINING.max_length` 对应 `SA_TRAINING__MAX_LENGTH`；环境变量不加 SA_。默认值以当前 SH 为准；复现实验以归档的 source_launcher.sh 和 train.yaml 为准。

新增数据集沿用统一文件名和章节顺序，不再分设下载、采集、判分、vLLM 手册。维护时同步首页、索引及脚本中的文档路径。机制在所属核心手册维护，数据集文档只写特例。

文档调整检查链接、章节锚点、脚本路径和参数名称。代码变更按范围选择：

```bash
python -m pytest -q tests/test_qa_datasets.py tests/test_qa_official_evidence.py tests/test_mixed_data.py tests/test_shell_config.py tests/test_experiment_contracts.py
# 已安装训练依赖时，额外检查 Beacon 机制
python -m pytest -q tests/test_beacon_delay_training.py tests/test_beacon_output_distillation.py tests/test_beacon_generation.py
```

这些检查不替代完整 Linux/GPU 实验；真实运行先用少量题核验模型、工具与评分，再扩大范围。
