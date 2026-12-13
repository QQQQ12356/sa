# SearchAgent

在五套 QA 和 BrowseComp-Plus 的官方协议中，采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](docs/60_parameters.md#get-document)。

面向检索增强智能体的训练与评测框架，用于研究多轮搜索任务中的上下文压缩。项目基于 Qwen3 / Qwen3.5，实现 Plain 监督微调、Beacon 压缩训练及原始模型 Baseline 对照，提供数据准备、教师轨迹采集、训练、评测和结果分析流程。

## 主要功能

- **方法对照**：统一管理 Baseline、Plain 和 Beacon 的数据、提示词、检索配置与生成预算。
- **压缩训练**：支持 Beacon 记忆压缩、LoRA、蒸馏，以及单卡、DDP 和 DeepSpeed 训练。
- **数据与评测**：覆盖 HotpotQA、[NQ（BM25 / DPR）](docs/datasets/nq.md#dpr)、TriviaQA、2WikiMultiHopQA、MuSiQue、BrowseComp 和 BrowseComp-Plus；支持 OpenSeeker、Research 及混合轨迹训练。
- **实验复现**：保存运行配置、数据指纹、检查点和评测记录，支持断点续测及 HTML / Excel 报告。

## 安装

正式实验使用 Linux x86_64 和 NVIDIA GPU。训练环境采用 Python 3.11、PyTorch 2.7.0+cu126；vLLM 服务使用独立的 Python 3.12 环境。Lucene 检索与浏览器摘要高亮需要 Java 21。

在项目根目录执行：

```bash
conda env create -f environments/train-cu126.yml
conda activate search-comp-qwen35-cu126
python -m pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.0+cu126'
python -m pip install -r requirements.txt -r requirements/browsecomp-plus.txt
python -m pip check
```

按需安装 Java 21 并配置 `JAVA_HOME`。DeepSpeed、CUDA 扩展及独立 vLLM 服务的安装见[环境配置](docs/10_environment.md)。Windows 可用于代码编辑与 CPU 检查。

| 配置文件 | 用途 |
|---|---|
| [requirements.txt](requirements.txt) | 训练、在线评测、报告导出与测试的统一依赖入口 |
| [requirements/train-cu126.txt](requirements/train-cu126.txt) | 训练依赖，自动加载 CUDA 版本约束 |
| [requirements/browsecomp-plus.txt](requirements/browsecomp-plus.txt) | Pyserini / FAISS 检索及评测客户端 |
| [requirements/eval-openseeker.txt](requirements/eval-openseeker.txt) | 在线搜索、网页读取与评测工具 |
| [requirements/vllm.txt](requirements/vllm.txt) | 独立 vLLM 服务依赖 |
| [requirements/vllm-cu130.txt](requirements/vllm-cu130.txt) | A800 / R570 服务环境，配合专用安装脚本 |
| [requirements/tools-export.txt](requirements/tools-export.txt) | 可独立安装的 Excel 导出依赖 |

## 使用

运行前编辑相应 Bash 脚本中的模型路径、数据目录、GPU 和服务地址；参数说明见[参数参考](docs/60_parameters.md)。密钥通过终端环境变量提供。

以 HotpotQA 为例，按[数据集说明](docs/datasets/hotpotqa.md)依次准备语料与索引、选题、采集轨迹、判分和构建 SFT 数据：

```text
scripts/data/hotpotqa/sh/
  00_assets.sh → 01_questions.sh → 02_collect.sh → 03_judge.sh → 04_prepare_sft.sh
```

`00_assets.sh` 需要按文档逐次设置 `SA_PHASE` 并运行。数据准备完成后，将训练脚本的 `SA_DATASET_DIR` 指向 SFT 输出，设置 `SA_MODEL_PATH`：

```bash
# 默认 SA_PLAN_ONLY=true，先校验配置；正式训练时改为 false 后重新执行。
bash scripts/plain/hotpotqa/sh/00_train.sh
bash scripts/beacon/hotpotqa/sh/00_train.sh

# 配置模型或训练目录后分别评测；Baseline / Plain 需先启动 vLLM 服务。
bash scripts/baseline/hotpotqa/sh/01_evaluate.sh
bash scripts/plain/hotpotqa/sh/01_evaluate.sh
bash scripts/beacon/hotpotqa/sh/01_evaluate.sh
```

预处理 tokenizer 与训练模型须保持一致；独立 dev/test 题集用于评测。完整操作及不同数据集的入口见[数据集索引](docs/datasets/README.md)。

## 项目结构

```text
search_comp/    模型、数据处理、训练、评测与实验管理
scripts/        按数据集和方法组织的 Bash 入口及 Python 适配器
requirements/   按用途拆分的 Python 依赖与 CUDA 约束
environments/   Conda 环境定义
docs/           实验手册与数据集说明
tests/          单元测试及实验配置检查
artifacts/     本地模型、数据、日志、检查点与报告
```

## 文档

[环境配置](docs/10_environment.md) · [数据处理](docs/20_data.md) · [训练配置](docs/30_training.md) · [评测配置](docs/40_evaluation.md) · [参数参考](docs/60_parameters.md) · [产物与报告](docs/70_artifacts.md)

文档导航与检查命令见 [docs/README.md](docs/README.md)。
