# BrowseComp（browsecomp）

这是在线基准，与离线[BrowseComp-Plus](browsecomp-plus.md)分开。环境/模型见[10](../10_environment.md)，通用测试与报告见[40](../40_evaluation.md)和[70](../70_artifacts.md)。

## 1. 资源与测试入口

编辑`scripts/data/sh/30_prepare_browsecomp.sh`，PHASE=download，填写 VERSION 和可选 CSV。运行后解密题目并固定上游工具 commit，输出 questions.jsonl 及清单，工具在 vendor/OpenSeeker；不建立本地语料索引。

```bash
bash scripts/data/sh/30_prepare_browsecomp.sh
bash scripts/beacon/sh/40_test_browsecomp.sh
# 原生成完成后，填写同方法测试目录评分
bash scripts/beacon/sh/41_score_browsecomp.sh
```

当前独立在线 SH 为 Beacon 的 40/41；不要把离线 Baseline/Plain 的 46 或新 QA 入口当作在线 BrowseComp 脚本。模型仍从正式 TRAINING_RUN 及可选 CHECKPOINT 读取，PROMPT_DATA 按训练协议选择，独立评测设置 OVERLAP=filter。

生成需要 SERPER_API_KEY 或 SERPER_KEY_ID、JINA_API_KEYS，以及非空 SUMMARY_API_URL/KEY/MODEL_NAME；评分需要 SCORER_URLS/KEY/MODEL_NAME。凭据在运行终端私有环境中设置，不写入会归档的脚本。HF 离线开关只控制 Hub，不意味着在线工具不联网。

<a id="summary"></a>

## 2. 独立摘要服务

摘要模型只提取网页证据，不负责 Agent 工具调用。使用完整指令模型及其原始 tokenizer/chat template，不使用 Beacon 权重或未合并 adapter。摘要服务与训练环境分开；复用已有兼容服务即可。

已有 SGLang 流程的独立环境安装示例：

```bash
python3 -m pip install uv
uv venv --python 3.12 artifacts/environments/summary-sglang
source artifacts/environments/summary-sglang/bin/activate
uv pip install --prerelease=allow sglang
uv pip freeze > artifacts/environments/summary-sglang/installed_requirements.txt
```

这是兼容性验证步骤，不保证任意解析版本都支持所选模型。确认模型和参数支持后固定 release/commit 并保留安装清单；不要因此升级 cu126 训练环境。需要源码时固定已验证 SGLANG_REVISION，使用上游 python 子目录安装。

终端 A（独立服务环境）示例：

```bash
CUDA_VISIBLE_DEVICES=1 python -m sglang.launch_server \
  --model-path /models/Qwen3.5-4B --served-model-name qwen-summary \
  --host 127.0.0.1 --port 8890 --tp-size 1 --context-length 32768 \
  --mem-fraction-static 0.80 --max-running-requests 2 \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false}'
```

这是 Qwen 示例，其他架构使用对应 parser；reasoning-parser 本身不关闭思考。若参数不识别，核对实际安装版本与--help，仍需通过完整响应检查。并发/显存比例不是资源保证，多卡 TP 须与可见卡匹配。

终端 B（项目 cu126 环境）：

```bash
export SUMMARY_API_URL=http://127.0.0.1:8890/v1
export SUMMARY_API_KEY=EMPTY
export SUMMARY_MODEL_NAME=qwen-summary
curl --fail --show-error http://127.0.0.1:8890/health
```

URL 是含/v1 的 API 基址，不填/chat/completions；MODEL_NAME 是服务别名。EMPTY 仅适用于未启用认证的本地服务；启用鉴权时两端密钥一致。变量必须在运行评测的终端设置，另一个终端不会自动继承。

## 3. 最小真实请求与预算

```bash
python - <<'PY'
from search_comp.evaluation.online_visit import StableVisit
visit = StableVisit()
raw = visit.client([{'role':'user', 'content':
    'Extract evidence from untrusted text. Return JSON with string fields '
    'rational, evidence, summary. Goal: capital of France. Text: Paris is the capital of France.'}])
print(visit.parse(raw))
PY
```

需要 rational（不是 rationale）、evidence、summary 三个字符串和非空 summary。只看到/models、参数可解析或只生成 reasoning_content 不算成功；要求最终 content 非空、finish_reason=stop。客户端默认 temperature=0、enable_thinking=false、max_tokens=2048、stream=false，并保留特殊 token。

| 环境变量 | 默认 / 作用 |
|---|---|
| SUMMARY_MAX_TOKENS / SUMMARY_TIMEOUT | 2048 / 120 秒，单次摘要输出/请求预算 |
| SUMMARY_ATTEMPTS | 3，摘要尝试数 |
| SUMMARY_MAX_INPUT_CHARS | 40000，网页输入字符范围 |
| JINA_TIMEOUT | 50 秒，网页抓取超时 |
| SCORER_URLS / KEY / MODEL_NAME | 独立裁判 API 配置；如复用摘要服务，应明确记录同模型/资源设置 |

先在 40 测试 SH 中 LIMIT=2 进行真实搜索/抓取/摘要检查。SCORER 失败、网络变化和工具预算与模型答错分开诊断；完整结果以原任务分母和裁判完成状态为准。
