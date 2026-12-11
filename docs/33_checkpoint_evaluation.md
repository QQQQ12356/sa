# 33 选择测试检查点

Baseline 通过 `SA_MODEL_PATH` 指向下载的原始 Qwen3.5-4B。Plain 和 Beacon 在各自脚本的 `SA_TRAINING_RUN` 填写同方法的正式训练实验根目录，目录中有 `job.json` 与 `experiment.json`。计划任务只有配置。默认留空 `SA_CHECKPOINT`，使用成功训练的 `models/model/train_summary.json` 中 `final_model_path`。

要评测已保存的周期权重，将 `SA_CHECKPOINT` 改为 `checkpoint-200`，也可填该训练实验 `models/model/checkpoint-200` 的完整路径。训练仍在运行或任务失败时可用已完整保存的检查点。确认该目录在评测期间会被保留。

Beacon 的 immediate/delay 是评测推理子模式，由 `SA_GENERATION__BEACON_MODE` 选择，可使用同一最终权重或周期 adapter，不需要另建 delay 训练检查点。delay 要求检查点 `beacon_preserve_native_linear_state=false`；不满足时会报错，不自动改写模型配置。两种模式使用独立 RUN_NAME，机制、开销与对照口径见 [31 §5.2](31_beacon.md#52-beacon-子模式立即压缩与延迟一轮)。

| 权重类型 | Plain | Beacon |
|---|---|---|
| 全量权重 | vLLM 读取原目录，包含 config 与完整权重或分片 | 原生加载器读取模型参数和 Beacon 配置 |
| 最终 LoRA | 训练自动合并，测试读取 `final_model_path` | 训练流程保存 Beacon 权重和配套配置 |
| 周期 LoRA | 先生成同级的 `checkpoint-200_merged`，再设置原步数 `checkpoint-200` | 直接加载 adapter 和对应的 `beacon_state.pt` |

Delay 训练的权重和 adapter 仍使用上述同一目录规范，`beacon_train_mode=delay` 随 Beacon config 保存；不新增权重格式。加载这类权重后，带 labels 的验证前向使用 delay；生成子模式仍以测试脚本配置为准，不自动继承训练模式。训练设置和监督语义见 [31 §5.3](31_beacon.md#53-delay-训练与验证损失)。

用 cu126 环境合并 Plain 的周期 adapter。将环境变量 `TRAINING_RUN` 和 `MODEL_PATH` 改为实际实验目录和训练基座路径。

```bash
python -m search_comp.trainer.merge_lora \
  --base_model_path "$MODEL_PATH" \
  --adapter_path "$TRAINING_RUN/models/model/checkpoint-200"
```

Plain 的 46 会从原检查点解析到同级的 `checkpoint-200_merged`。同一次实验的不同权重应使用独立的 `SA_RUN_NAME`。启动 vLLM 后检查 `/v1/models` 的名称与路径，测试完成后检查 `results/manifest.json` 中的 `model` 字段。Beacon 的周期检查点与提示词选择按 [31 Beacon](31_beacon.md) 配置。

已有结果在同方法、同题集的入口填入 `SA_EVALUATION_DIR`。三种方法均用各自的 46 评 BrowseComp-Plus，用 47 评 HotpotQA。旧 Beacon 独立评分入口保留用于兼容旧实验。读取 `results/predictions.jsonl` 核对题目、轨迹和答案。使用 `scripts/tools/sh/81_prediction_report.sh` 可将轨迹和匹配的评分记录渲染为同一份 HTML 报告。

所有模型生成测试入口（baseline/plain/beacon 的 46–51 中已有入口、Beacon 的 40/42/44，以及工具 84）均显式配置 presence penalty：

```bash
export SA_GENERATION__PRESENCE_PENALTY=1.5
```

在所运行的 `.sh` 内修改该值；脚本内的显式 export 会覆盖调用者预先设置的同名环境变量。直接调用底层评测 CLI 时用 `--presence-penalty 1.5`。取值须为有限数且位于 `[-2, 2]`；0 关闭，正数抑制重复，负数鼓励重复。底层 CLI/API 默认仍为 0，便于兼容已有调用。评分和 Judge 参数不受此设置影响。

vLLM、原生 Transformers 和 Beacon 采用相同作用域：每轮 assistant 生成重新计数，只对本轮已经生成过的 token 的 logit 减去该值，每个候选 token 只扣一次，不随出现次数累加；问题、历史轮次和本轮检索输入不计入。greedy 和 sample 都生效；惩罚在温度和 top-p 筛选之前执行。结果的 `generation_config` 记录 `presence_penalty` 和 `presence_scope=current_completion`。

1.5 是抗复读实验起点，需用相同题集比较 0、0.5、1.0、1.5 的准确率、完成率和输出 token 数后选值。对比 Plain/Beacon/Baseline 时保持相同设置。新参数不会修复旧输出；更改后用新 `SA_RUN_NAME` 重跑生成，不能仅重跑评分，也不要混入旧参数生成的续跑结果。
