#!/usr/bin/env bash
# 参数只在本文件修改；完整说明：docs/datasets/README.md。
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux；Windows 可编辑及运行单元检查。' >&2; exit 2; }
(( $# == 0 )) || { echo '请编辑 SH 参数，不接受命令行附加参数。' >&2; exit 2; }
cd -- "$PROJECT_ROOT"

# download-data/download-corpus 同时获取官方held-out来源题排除表；旧环境可单独执行download-associations。
# PHASE：download-data 下载 train；download-corpus 下载 train/dev/test 候选段落源；
# prepare 汇总去重语料；index 本地构建；download-index 下载兼容索引（必须填写 INDEX_REPO）。
# verify 离线校验已有 prepared/兼容索引和关联清单；已完成阶段无需重跑。
export HF_HUB_OFFLINE=0
export SA_PHASE=download-data
# VERSION：整个语料环境版本；改变来源/语料/索引配置时换名。
export SA_VERSION=official_v2
# REVISION：原始数据 HF commit/tag；空首次解析 main，后续复用固定 commit。
export SA_REVISION=''
# TITLE_WEIGHT：SQLite BM25 标题权重，正文固定 1；必须与下载索引一致。
export SA_TITLE_WEIGHT=1.0
# INDEX_REPO：可选 HF dataset repo，根目录需有 index.sqlite 和 index.manifest.json。
# 没有默认官方 SQLite 索引；首次使用 PHASE=index，不能填其他检索器的索引。
export SA_INDEX_REPO=''
# INDEX_REVISION：索引仓库 commit/tag；空解析 main 并记录实际 commit。
export SA_INDEX_REVISION=''

# 内部入口身份，无需修改。
export SA_ENTRY=data/musique/00_assets
export SA_LAUNCHER="$SCRIPT_DIR/00_assets.sh"
# 统一加速/续传参数：scripts/lib/download.sh；可在运行前 export 覆盖。
source "$PROJECT_ROOT/scripts/lib/download.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/data/musique/py/00_assets.py"
