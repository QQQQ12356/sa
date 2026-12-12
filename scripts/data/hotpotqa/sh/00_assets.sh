#!/usr/bin/env bash
# 默认官方证据资源；共享语料可设 CORPUS_SOURCE=wiki18_100w 并使用新 VERSION。
# 独立数据集入口；参数说明：docs/datasets/README.md、docs/60_parameters.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '正式运行请使用 Linux；Windows 可运行 CPU 检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

export HF_HUB_OFFLINE=0

# 已有本统一入口的 prepared/兼容索引时可用 verify（OFFLINE=1），随后从需要的阶段继续。
# 旧 32/42 的 v1 环境继续使用旧入口；不在此覆盖或迁移已有产物。
export SA_PHASE=download-data

export SA_VERSION=official_v1

export SA_REVISION='bcafb8dd07d453be3cbeeeb3f78be1841bddf92c'

export SA_TITLE_WEIGHT=1.0

export SA_INDEX_REPO=''

export SA_INDEX_REVISION=''

export SA_CORPUS_LIMIT=0

# official：本数据集官方语料/证据；wiki18_100w：共享FlashRAG语料。
export SA_CORPUS_SOURCE=official
# 仅NQ官方HF语料支持revision；空使用代码固定commit，与题目REVISION独立。
export SA_CORPUS_REVISION=''
# 可选本地资源；official 按原格式导入，wiki18 可填 02_download_wiki18 输出的 ZIP。
export SA_CORPUS_PATH=''
# 官方长文按固定词数切分；0保留全文。共享wiki保持原100词段落和ID。
export SA_CORPUS_CHUNK_WORDS=1024

export SA_ENTRY=data/hotpotqa/00_assets
export SA_LAUNCHER="$SCRIPT_DIR/00_assets.sh"
# 统一加速/续传参数：scripts/lib/download.sh；可在运行前 export 覆盖。
source "$PROJECT_ROOT/scripts/lib/download.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/hotpotqa/py/00_assets.py"
