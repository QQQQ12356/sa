#!/usr/bin/env bash
# A800 + NVIDIA 570.86.10: independent Conda environment and CUDA compatibility libraries.
set -euo pipefail

# ===== 可编辑参数 =====
export SA_VLLM_CONDA_ENV="${SA_VLLM_CONDA_ENV:-sa-vllm}"
# 可替换为服务器上原始 Qwen3.5 或 Plain 检查点的绝对路径。
# 留空仅检查 GPU / Triton / 架构注册，不做模型下载和生成验证。
export SA_VLLM_SMOKE_MODEL="${SA_VLLM_SMOKE_MODEL-Qwen/Qwen3.5-4B}"
export SA_VLLM_SMOKE_MAX_LEN="${SA_VLLM_SMOKE_MAX_LEN:-4096}"
export SA_VLLM_SMOKE_GPU_UTIL="${SA_VLLM_SMOKE_GPU_UTIL:-0.80}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"

# ===== 执行；无需 sudo，不修改系统驱动或训练环境 =====
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
  echo '需要 Linux x86_64；请把脚本放在 A800 服务器执行。' >&2; exit 2;
}
(( $# == 0 )) || { echo '通过脚本顶部参数或环境变量配置，不接受位置参数。' >&2; exit 2; }
for command_name in nvidia-smi dpkg-deb; do
  command -v "$command_name" >/dev/null || {
    echo "缺少 $command_name；本脚本要求已安装 NVIDIA 驱动和 dpkg-deb（Ubuntu/Debian 默认提供）。" >&2
    exit 2
  }
done
if ! command -v conda >/dev/null; then
  echo '请先初始化 Miniconda/Anaconda：source /你的conda路径/etc/profile.d/conda.sh' >&2
  exit 2
fi
[[ "$SA_VLLM_CONDA_ENV" =~ ^[a-zA-Z0-9_-]+$ && "$SA_VLLM_CONDA_ENV" != base ]] || {
  echo '环境名只允许字母、数字、下划线和短横线，且不能为 base。' >&2; exit 2;
}
mkdir -p "$PROJECT_ROOT/artifacts/environments"
LOG_PATH="$PROJECT_ROOT/artifacts/environments/sa-vllm-install-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG_PATH") 2>&1
trap 'echo "安装或验证失败，请检查日志：$LOG_PATH" >&2' ERR
nvidia-smi
if ! conda run -n "$SA_VLLM_CONDA_ENV" python -c 'import sys; assert sys.version_info[:2] == (3, 12)' >/dev/null 2>&1; then
  conda create -y --no-default-packages -n "$SA_VLLM_CONDA_ENV" python=3.12 pip
fi
# --no-capture-output keeps download and GPU verification logs visible.
conda run --no-capture-output -n "$SA_VLLM_CONDA_ENV" \
  python "$PROJECT_ROOT/scripts/tools/py/01_setup_vllm_conda.py" install
echo "日志：$LOG_PATH"
