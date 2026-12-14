#!/usr/bin/env bash
# 数据集独立评测；参数及隔离：docs/datasets/README.md、parameters.md。
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
[[ $(uname -s) == Linux ]] || { echo '此入口仅支持 Linux。' >&2; exit 2; }
unset SA_SERVE_PORT
if (( $# )); then
  [[ $# == 2 && $1 == serve && $2 =~ ^[0-9]+$ ]] || { echo '用法：bash 本脚本 [serve PORT]' >&2; exit 2; }
  export SA_SERVE_PORT="$2"
fi
cd -- "$PROJECT_ROOT"

export HF_ENDPOINT=https://huggingface.co
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export SA_BENCHMARK_DIR=artifacts/benchmarks/nq/flashrag_v1

export SA_TRAINING_RUN=artifacts/experiments/plain/nq-deepseek-trajectories/REPLACE_WITH_RUN
export SA_CHECKPOINT=''  # 空值使用最终模型；也可填 checkpoint-200。
export SA_RUN_NAME=plain-nq-official-read
export SA_OVERLAP=off  # QA 始终拒绝训练/评测原题重合。
export SA_OVERLAP_THRESHOLD=0.30
export SA_RESUME_FROM=''  # 从已完成评测扩展题数时填写旧评测根目录。
export SA_EVALUATION_DIR=''  # 填已有评测根目录时，仅重新评分。
export SA_SCORE_AFTER_GENERATION=false  # EVALUATION_DIR 为空时生效。false 仅生成。

export SA_GENERATION__PROMPT_PROFILE=official
export SA_GENERATION__SNIPPET_TOKENIZER_PATH=/models/Qwen3-0.6B  # 本地官方片段 tokenizer，必填。
export SA_PROMPT_DATA=''  # 固定官方任务模板，不接受训练 system 覆盖。
export SA_GENERATION__NUM_WORKERS=1
export SA_GENERATION__SNIPPET_TOKENS=512
export SA_GENERATION__READ_TOKENS=4096
export SA_GENERATION__MAX_TOOL_TOKENS=32768
export SA_GENERATION__TOOL_CALL_RETRIES=1
# true 允许 get_document，false 仅 search。与训练主分片对齐，切换时更新 RUN_NAME。
export SA_GENERATION__ALLOW_VISIT=true

export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-${SA_VLLM_GPU_MEMORY:-0.90}}"
export SA_GENERATION__VLLM_URLS=http://127.0.0.1:8020/v1
export SA_GENERATION__VLLM_CONCURRENCY=32
export SA_GENERATION__VLLM_TIMEOUT=300

export SA_GENERATION__LIMIT=-1
# 可填 86 导出的同题库清单。固定清单续测时，留空按数据集顺序自动补题，填新清单按其顺序追加未测 ID。LIMIT 为累计上限，-1 全量。
export SA_GENERATION__QUESTION_SELECTION=''
export SA_GENERATION__OBSERVATION_WINDOW=0
export SA_GENERATION__MAX_TURNS=200
export SA_GENERATION__MAX_CONTEXT=32768
export SA_GENERATION__MAX_NEW_TOKENS=8192
export SA_GENERATION__TOOL_COUNT=200
export SA_GENERATION__DECODING=greedy
export SA_GENERATION__REPETITION_PENALTY=1.0

export SA_GENERATION__PRESENCE_PENALTY=0.0
export SA_GENERATION__TEMPERATURE=1.0
export SA_GENERATION__TOP_P=1.0
export SA_GENERATION__GENERATION_SEED=42

# bm25 或 dpr-nq。DPR 先运行 scripts/data/nq/sh/00_dpr.sh，目录留空使用默认值。
export SA_GENERATION__RETRIEVER=bm25
export SA_GENERATION__VECTOR_INDEX_DIR=''
export SA_GENERATION__EMBEDDING_MODEL_PATH=''
export SA_GENERATION__EMBEDDING_DEVICE=cuda:0  # 仅 DPR 编码，可改为 cpu。
export SA_GENERATION__VERIFY_INDEX=true
export SA_GENERATION__TITLE_WEIGHT=1.0  # 必须与 00_assets 的 TITLE_WEIGHT 一致。
export SA_GENERATION__TOPK=5


# Optional semantic accuracy alongside EM/F1. Enable scoring above or set SA_EVALUATION_DIR.
export SA_JUDGE__LLM_JUDGE=false
export SA_JUDGE__JUDGE_BACKEND=local  # local or openai (requires OPENAI_API_KEY)
export SA_JUDGE__JUDGE_MODEL=/models/Qwen3.5-4B  # local directory or API model name
export SA_JUDGE__JUDGE_URL=https://api.openai.com/v1
export SA_JUDGE__JUDGE_TIMEOUT=120
export SA_JUDGE__JUDGE_MAX_TOKENS=4096
export SA_JUDGE__JUDGE_ATTEMPTS=3
export SA_JUDGE__JUDGE_MAX_CONTEXT=32768
export SA_JUDGE__JUDGE_ENABLE_THINKING=false
export SA_JUDGE__JUDGE_TEMPERATURE=0
export SA_JUDGE__JUDGE_TOP_P=0.8
export SA_JUDGE__JUDGE_TOP_K=20
export SA_JUDGE__SEED=42

export SA_ENTRY=plain/nq/01_evaluate
export SA_LAUNCHER="$SCRIPT_DIR/01_evaluate.sh"
exec "$PYTHON_BIN" "$PROJECT_ROOT/scripts/plain/nq/py/01_evaluate.py"
