#!/usr/bin/env bash
# 共享 wiki18 的加速/断点续传；说明：docs/20_data.md#download-resume。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '正式运行请使用 Linux；Windows 可运行 CPU 检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

export HF_HUB_OFFLINE=0
# 持久缓存目录；断点续传必须沿用同一路径，不放临时作业目录。
export SA_OUTPUT_DIR=artifacts/cache/qa-evidence/wiki18_100w_bcafb8dd
# 公共下载模式：auto 优先 aria2c，否则 curl；也可选择 hub/xet/hf-transfer。
export SA_DOWNLOAD_ENGINE="${SA_DOWNLOAD_ENGINE:-auto}"
# aria2 单文件连接/分段数，1..16；curl 忽略。先用 8，限流时降低。
export SA_DOWNLOAD_CONNECTIONS="${SA_DOWNLOAD_CONNECTIONS:-8}"
# 网络失败尝试次数；退出后重跑同一脚本可继续，保留全部续传文件。
export SA_DOWNLOAD_ATTEMPTS="${SA_DOWNLOAD_ATTEMPTS:-5}"
# 官方站；可改为可访问的 HTTPS 镜像源，内容必须匹配固定 SHA256。
export SA_DOWNLOAD_ENDPOINT="${SA_DOWNLOAD_ENDPOINT:-https://huggingface.co}"

export SA_ENTRY=data/02_download_wiki18
export SA_LAUNCHER="$SCRIPT_DIR/02_download_wiki18.sh"
source "$PROJECT_ROOT/scripts/lib/download.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/py/02_download_wiki18.py"
