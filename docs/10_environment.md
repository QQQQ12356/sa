# 10 环境设置

使用 Linux x86_64、NVIDIA GPU、Git 和 Java 21。项目沿用 Python 3.11、PyTorch 2.7.0+cu126 的训练与检索环境。Baseline 和 Plain 的模型服务使用独立的 Python 3.12 环境；A800/R570 使用下文 Conda 方案，其他主机保留兼容 uv 方案。两个环境可在同一 Linux 主机上使用各自的 PyTorch 和 CUDA wheel，GPU 驱动需要覆盖两套运行时。

核心顺序：[数据处理](20_data.md) → [训练配置](30_training.md) → [测试配置](40_evaluation.md)。本文集中保留安装、CUDA 修复与服务环境，凭据从外部运行环境提供。

## 配置文件布局

以下命令均在项目根目录执行。根目录保留 `requirements.txt` 作为统一安装入口；Python 依赖按用途放在 `requirements/`，Conda 环境定义放在 `environments/`。现有版本约束及训练、服务环境的隔离方式保持一致。

| 文件 | 用途 |
|---|---|
| [requirements.txt](../requirements.txt) | 汇总训练、在线评测、导出工具与 pytest；不含检索扩展和 vLLM 服务 |
| [train-cu126.txt](../requirements/train-cu126.txt) | 训练依赖，自动包含同目录的 CUDA 约束 |
| [constraints-train-cu126.txt](../requirements/constraints-train-cu126.txt) | 限制可选 CUDA 组件版本，不主动安装这些组件 |
| [browsecomp-plus.txt](../requirements/browsecomp-plus.txt) | cu126 环境的 Pyserini、FAISS（含 [NQ DPR](datasets/nq.md#dpr)）与 HTTP 客户端，沿用训练版本约束 |
| [eval-openseeker.txt](../requirements/eval-openseeker.txt) | 在线评测工具依赖，包含导出工具，可单独安装 |
| [tools-export.txt](../requirements/tools-export.txt) | 仅 Excel 导出，可在 CPU 环境独立安装 |
| [vllm.txt](../requirements/vllm.txt) / [vllm-cu130.txt](../requirements/vllm-cu130.txt) | 独立模型服务；cu130 文件为自包含依赖清单 |
| [train-cu126.yml](../environments/train-cu126.yml) | Python 3.11、CUDA 12.6 编译工具链及系统构建工具；Java 21 另行安装 |

## 1. 使用已安装的 cu126 环境

```bash
conda activate search-comp-qwen35-cu126
python -m pip install -r requirements/browsecomp-plus.txt
python -m pip check
java -version
python -c 'import torch, httpx, json5; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

`requirements/browsecomp-plus.txt` 增加了 vLLM 客户端的 HTTP 和工具参数解析依赖，继续约束原 PyTorch 版本。Java 21 用于 Lucene 读索引以及原生浏览器摘要高亮，`JAVA_HOME` 应指向同一 Java 安装。训练和 Beacon 评测继续使用 cu126 环境。在线 BrowseComp 的网页读取和评分环境见 [在线摘要](datasets/browsecomp.md#summary)。

从零安装时可用已有 Conda 描述文件准备 Python 和系统工具，也可直接用 uv 建立 Python 环境：

```bash
# Conda 方案
conda env create -f environments/train-cu126.yml
conda activate search-comp-qwen35-cu126
python -m pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.0+cu126'
python -m pip install -r requirements.txt -r requirements/browsecomp-plus.txt
```

```bash
# uv 方案。系统另行安装 Git 和 Java 21。
uv venv .venv-cu126 --python 3.11
uv pip install --python .venv-cu126/bin/python --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.0+cu126'
uv pip install --python .venv-cu126/bin/python -r requirements.txt -r requirements/browsecomp-plus.txt
source .venv-cu126/bin/activate
```

还可用 `bash scripts/tools/sh/00_setup_environment.sh` 安装项目原有训练依赖。训练使用 ZeRO 时，按该脚本配置 DeepSpeed，并在当前 cu126 环境编译 CUDA 扩展。单卡或 DDP 可直接使用上述环境。若出现 `causal_conv1d_cuda.so: undefined symbol`，核对当前解释器、PyTorch 和构建扩展时的 CUDA 工具链，再在同环境重建该扩展。

### 修复 cu126 环境中混入的 pip CUDA 13 包

`nvidia-smi` 的 CUDA Version 表示驱动支持的 CUDA 版本，并不代表已安装的 Toolkit；`nvcc --version` 查看编译器，`torch.version.cuda` 查看 PyTorch 的构建版本。驱动支持 CUDA 12.8 时可以继续使用 `torch==2.7.0+cu126`，无需将训练环境整体迁移到 cu128。

如果 `pip list` 同时出现 `cuda-toolkit 13.x`、`cuda-bindings 13.x` 和 `nvidia-cuda-runtime-cu12 12.6.x`，先记录环境及反向依赖，再清理混入的 CUDA 13 包。在服务器项目根目录执行：

```bash
conda activate search-comp-qwen35-cu126
python -m pip freeze > cu126-before-repair.txt
python -m pip show cuda-toolkit cuda-python cuda-bindings nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cuda-cupti nvidia-cuda-cccl
# 检查上方 Required-by；若有必须使用 CUDA 13 的服务依赖，将其移入独立服务环境。
python -m pip uninstall -y cuda-toolkit cuda-python cuda-bindings \
  nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cuda-cupti nvidia-cuda-cccl
python -m pip install -c requirements/train-cu126.txt \
  cuda-toolkit==12.6.3 cuda-python==12.8.0 cuda-bindings==12.8.0
python -m pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.7.0+cu126'
python -m pip check
```

这里的 `cuda-toolkit` 只是 pip 元包；不要添加 `[all]`，其全部组件约束与 PyTorch 固定的个别运行库补丁版本不同。CUDA Python 的拆分 bindings 从 12.8 开始，`12.8.0` 不表示将 PyTorch 运行库升级为 12.8。`cuda-pathfinder` 有独立版本号，不能按 CUDA Toolkit 的版本号降级。保留 PyTorch 依赖的 `*-cu12` 包，也不要把 cuDNN、cuBLAS 等库的独立版本号统一改成 12.6。

可选 CUDA 组件的约束已集中维护在 `requirements/constraints-train-cu126.txt`，并由 `requirements/train-cu126.txt` 自动加载。其主要约束为：

```text
cuda-toolkit==12.6.3
cuda-python==12.8.0
cuda-bindings==12.8.0
nvidia-cuda-runtime<13
nvidia-cuda-nvrtc<13
nvidia-cuda-cupti<13
nvidia-cuda-cccl<13
```

后续安装扩展时传入 `-c requirements/train-cu126.txt` 即可同时应用训练依赖与 CUDA 约束；只需限制可选 CUDA 组件时，可单独传入 `-c requirements/constraints-train-cu126.txt`。约束不主动安装 Toolkit，也不会移除已安装的 CUDA 13 包，因此已有环境仍需先按上方步骤清理。

编译 DeepSpeed / causal-conv1d 时，使用环境内的 CUDA 12.6 Toolkit：

```bash
conda install -c nvidia/label/cuda-12.6.3 -c conda-forge 'cuda-toolkit=12.6'
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
python - <<'PY'
import torch
print('torch:', torch.__version__, 'CUDA build:', torch.version.cuda)
assert torch.__version__ == '2.7.0+cu126'
assert torch.version.cuda == '12.6'
assert torch.cuda.is_available(), 'GPU 初始化失败，请检查驱动及动态库搜索路径'
x = torch.ones((128, 128), device='cuda')
torch.testing.assert_close(x @ x, torch.full_like(x, 128))
torch.cuda.synchronize()
print('GPU:', torch.cuda.get_device_name(0), '矩阵运算通过')
PY
```

上面的操作针对训练环境；服务环境使用第 2 节的独立配置。官方参考：[PyTorch 历史 wheel](https://pytorch.org/get-started/previous-versions/)、[NVIDIA CUDA 兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)、[CUDA Python bindings 安装说明](https://nvidia.github.io/cuda-python/cuda-bindings/12.9.4/install.html)。

## 2. 安装 vLLM 服务

### A800、570.86.10 驱动：使用独立 Conda 环境

针对 `NVIDIA A800-SXM4-80GB`、驱动 `570.86.10`、`nvidia-smi` 显示 CUDA 12.8 的 Linux x86_64 服务器，新增完整入口：

```bash
# 在项目根目录执行。若 conda 尚未初始化，先加载自己的 conda.sh。
source /你的Miniconda路径/etc/profile.d/conda.sh
bash scripts/tools/sh/01_setup_vllm_conda.sh

# 安装脚本是子进程，结束后需在当前终端激活环境。
conda activate sa-vllm
sa-vllm --version
```

此方案使用 Python 3.12、vLLM 0.31.0、PyTorch 2.13.0+cu130，以及 NVIDIA 官方 `cuda-compat-13-0`。A800 是数据中心 GPU；官方兼容矩阵明确支持 R570 搭配该兼容包。环境内使用 CUDA 13.0 运行库，宿主机继续使用现有 R570 内核驱动和 CUDA 12.8 Toolkit。此方案不是 CUDA 12.8 wheel 方案，也不要求环境运行库与系统 Toolkit 相同。参考 [NVIDIA 前向兼容与支持矩阵](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)、[vLLM 0.31.0 官方发行说明](https://github.com/vllm-project/vllm/releases/tag/v0.31.0)。

脚本要求已安装 Conda、`nvidia-smi`、`dpkg-deb` 和 glibc >= 2.28；适合 Ubuntu 22.04/24.04。无需 sudo。它校验 NVIDIA 官方 deb 的 SHA256，只将驱动用户态兼容库解包到 Conda 环境，不执行 deb 的系统安装脚本。原训练环境保持 cu126。依赖在 [requirements/vllm-cu130.txt](../requirements/vllm-cu130.txt) 中声明，限制 CUDA 编译工具链为 13.0，并通过 PyTorch cu130 源解析。

默认使用可见 GPU 0，下载 `Qwen/Qwen3.5-4B` 并完成一条生成验证。可以改为服务器已有的原始模型或 Plain 检查点：

```bash
CUDA_VISIBLE_DEVICES=0 \
SA_VLLM_SMOKE_MODEL=/绝对路径/Qwen3.5-4B \
bash scripts/tools/sh/01_setup_vllm_conda.sh
```

`SA_VLLM_SMOKE_MODEL=''` 可跳过模型下载和生成，但这时只表示环境检查通过。GPU 检查包括兼容驱动初始化、BF16 矩阵运算、Triton JIT 内核和两种 Qwen3.5 架构注册。默认模型验证会运行正常的编译/图捕获路径，不默认使用 `--enforce-eager`。它只验证所选检查点；如需确认原始和 Plain 检查点，分别用两者执行模型验证。单卡验证的 `SA_VLLM_SMOKE_MAX_LEN` 默认 4096，`SA_VLLM_SMOKE_GPU_UTIL` 默认 0.80；验证前应确保所选卡有足够空闲显存。

安装生成 `sa-vllm`、`sa-vllm-python` 两个 wrapper，确保从训练环境启动服务时也加载正确兼容库。激活 `sa-vllm` Conda 环境时会设置 `LD_LIBRARY_PATH`、固定的 `TRITON_PTXAS_PATH` 和 `SA_VLLM_BIN`，退出环境时恢复原值。不要在训练环境手动全局加入这些兼容库。宿主驱动升级后应重新配置；wrapper 检测到非 R570 会停止，避免继续注入旧兼容库。

```bash
# 环境激活后，直接启动原始模型或纯文本 Plain 检查点。
conda activate sa-vllm
CUDA_VISIBLE_DEVICES=0 sa-vllm serve /绝对路径/模型目录 \
  --host 127.0.0.1 --port 8010 --served-model-name sa-qwen35 \
  --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.80
```

对项目既有 Baseline/Plain 入口，激活环境后已有 `SA_VLLM_BIN`。如果从训练环境启动，先在服务环境记录 wrapper 的绝对路径，然后设置：

```bash
# 将路径替换为自己的 Conda 安装位置。
conda activate search-comp-qwen35-cu126
export SA_VLLM_BIN=/你的Miniconda路径/envs/sa-vllm/bin/sa-vllm
bash scripts/baseline/sh/50_run_browsecomp_plus_official_read.sh serve 8010
```

安装日志位于 `artifacts/environments/sa-vllm-install-*.log`；环境中的 `sa-vllm-installed.txt` 保存实际安装版本，`sa-vllm-install.json` 记录兼容包来源和模型验证状态。CUDA 初始化错误 803/804 会立即停止；分别表示驱动库不匹配或设备不支持当前前向兼容配置。以上是按官方兼容矩阵设计的安装方案，目标服务器上的完整验证以脚本输出为准。

### 其他主机：独立 uv 环境

按上游的独立 uv 环境方式安装。固定版本支持原始多模态 Qwen3.5 和 Plain 训练产出的纯文本 Qwen3.5。[上游部署方式](https://github.com/i-DeepSearch/observation-masking/blob/main/assets/docs/deployment.md) · [vLLM 安装说明](https://docs.vllm.ai/en/v0.31.0/getting_started/installation/gpu/) · [vLLM 模型注册表](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/model_executor/models/registry.py)

```bash
uv venv .venv-vllm --python 3.12
uv pip install --python .venv-vllm/bin/python --torch-backend=auto -r requirements/vllm.txt
.venv-vllm/bin/vllm --version
.venv-vllm/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

`--torch-backend=auto` 根据 NVIDIA 驱动选择 PyTorch 源，还需确认所装 vLLM wheel 的 CUDA 版本满足驱动与 GPU 要求。若当前 Linux 主机只能支撑 cu126，先为服务准备兼容的驱动和 wheel。也可用 `SA_VLLM_BIN=/path/to/venv/bin/vllm` 指定已有兼容服务环境。训练和检索仍使用 cu126 环境。 [BrowseComp-Plus 测试](datasets/browsecomp-plus.md#evaluation) · [HotpotQA 原有测试](datasets/hotpotqa.md#legacy)

## 3. 运行时环境变量

| 变量 | 用途 |
|---|---|
| `PYTHON_BIN` | Bash 入口用的 cu126 Python，默认当前环境的 `python` |
| `HF_ENDPOINT` | Hugging Face 下载地址，可在下载脚本中改为可访问的镜像 |
| `HF_HUB_OFFLINE` | 下载设 0，使用本地模型和数据时设 1 |
| `CUDA_VISIBLE_DEVICES` | 物理 GPU 编号。使用多卡训练时与 `NPROC_PER_NODE` 配套 |
| `HF_HOME`、`TORCH_HOME`、`XDG_CACHE_HOME` | 已有缓存路径可复用。默认位于 `artifacts/cache/` |

下载需要身份验证时，通过 `hf auth login` 或终端环境变量 `HF_TOKEN` 配置。裁判与 vLLM 密钥也从环境传入，脚本会作为实验产物归档。

## 4. QA 官方资源处理依赖

四套 QA 的下载和本地预处理使用训练环境中的 huggingface-hub；NQ 官方 Parquet 读取还需要 pyarrow，均已在训练 requirements 中声明。可先执行 `python -c 'import huggingface_hub, pyarrow, sqlite3; print(pyarrow.__version__); print(sqlite3.sqlite_version)'` 检查当前解释器。SQLite 需要 FTS5，项目建索引时会实际验证。官方 tar/zip 解析使用标准库，不执行远程数据集脚本。

HF_ENDPOINT 只影响 Hub 请求，不会改写 Stanford/UW/Dropbox 的官方 URL；URL 不可达时可在联网机器取得同格式资源，再用 CORPUS_PATH 导入。默认下载完整资源，CORPUS_LIMIT 仅限制本地预处理输出，使用小样本测试请显式提供本地小文件。下载源、固定版本、格式和空间说明见各[数据集文件](datasets/README.md)。


共享 wiki 的独立续传入口可选使用 `aria2c`（多连接）或 `curl`（单连接），无需变更 PyTorch/Hugging Face 依赖；若缺 aria2，可在当前 Conda 环境执行 `conda install -c conda-forge aria2`。配置与锁/续传文件说明见[共享 wiki 下载](20_data.md#download-resume)。


所有项目资源下载入口可统一选择镜像、aria2/curl、原生 Hub/Xet 或旧 hf_transfer 下载环境，配置见[20 统一下载](20_data.md#download-transport)。默认外部 auto 不要求变更训练依赖；原生 xet 要求当前解释器已安装 hf-xet。下载器模式/环境只控制文件传输，训练与模型服务继续使用各自原有环境。
