#!/usr/bin/env bash
# 所有数据/模型/索引下载入口共用。参数可在调用前 export，也可在此修改默认值。
# docs/20_data.md#download-transport；原生 hf_transfer 仅限独立 Hub 0.x 环境。
export SA_DOWNLOAD_ENGINE="${SA_DOWNLOAD_ENGINE:-auto}"
export SA_DOWNLOAD_HTTP_ENGINE="${SA_DOWNLOAD_HTTP_ENGINE:-auto}"
export SA_DOWNLOAD_ENDPOINT="${SA_DOWNLOAD_ENDPOINT:-}"
export SA_DOWNLOAD_CONNECTIONS="${SA_DOWNLOAD_CONNECTIONS:-8}"
export SA_DOWNLOAD_WORKERS="${SA_DOWNLOAD_WORKERS:-2}"
export SA_DOWNLOAD_ATTEMPTS="${SA_DOWNLOAD_ATTEMPTS:-5}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-0}"
if [[ -n "$SA_DOWNLOAD_ENDPOINT" ]]; then
  export HF_ENDPOINT="$SA_DOWNLOAD_ENDPOINT"
fi
# 在 Python 导入 huggingface_hub 前设置；hub 模式保留用户自己的 Xet 配置。
case "$SA_DOWNLOAD_ENGINE" in
  xet)
    export HF_HUB_DISABLE_XET=0
    export HF_HUB_ENABLE_HF_TRANSFER=0
    ;;
  hf-transfer)
    export HF_HUB_DISABLE_XET=1
    export HF_HUB_ENABLE_HF_TRANSFER=1
    ;;
  hub|auto|aria2|curl) ;;
  *) echo 'SA_DOWNLOAD_ENGINE 必须为 auto/aria2/curl/hub/xet/hf-transfer。' >&2; exit 2 ;;
esac
