# 30 训练配置

前置：[环境](10_environment.md)、[数据处理](20_data.md)和[数据集说明](datasets/README.md)。字段全集见 [60 参数](60_parameters.md)，模型产物见 [70](70_artifacts.md)。Baseline 直接测试原始模型，没有训练入口。

## 1. 选择入口与数据身份

| 输入 | Plain / Beacon 入口 | DATASET_NAME |
|---|---|---|
| 五个 QA 数据集 | `scripts/<method>/<dataset>/sh/00_train.sh` | `<dataset>-deepseek-trajectories` |
| 混合轨迹 | `scripts/<method>/mixed/sh/00_train.sh` | mixed |
| OpenSeeker | `scripts/<method>/sh/10_train_openseeker.sh` | openseeker |
| Research | `scripts/<method>/sh/11_train_research.sh` | research |
| BrowseComp-Plus 上游 SFT | 同上，修改来源和目录 | browsecomp-sft |
| BrowseComp-Plus 本地教师 | 同上，修改来源和目录 | browsecomp-plus-deepseek-trajectories |

`<method>` 为 plain/beacon，`<dataset>` 为 hotpotqa、nq、triviaqa、2wikimultihopqa、musique。入口复用共享训练逻辑，不通过文件名猜数据身份。

## 2. 必改配置

| 配置 | 作用与约束 |
|---|---|
| MODEL_PATH / MODEL_FAMILY | 本地基座，family=qwen35/qwen3；路径必须出现在 prepared.tokenizers 中，计长身份匹配 |
| DATASET_DIR / DATASET_NAME | prepared 目录和注册身份，二者一致，目录含 manifest 及三个 split |
| RUN_NAME | 新实验标签，自动追加时间与唯一后缀 |
| TRAINING.max_length | 不小于 prepared 长度上限，不静默截断 |
| TRAINING.per_device_batch_size | 当前 collator 要求 1，用 grad_accum_steps 增大有效 batch |
| learning_rate / num_epochs / max_train_steps | 正的 max_train_steps 覆盖 epoch，单位 optimizer step |
| save_freq_steps / logging_steps / 评估字段 | 检查点、日志与 loss 验证；验证 loss 不是生成式 benchmark 成绩 |
| CUDA_VISIBLE_DEVICES / NPROC_PER_NODE | 可见物理 GPU 与进程数；进程内编号从 0 开始 |
| DISTRIBUTED_BACKEND / TRAINING.deepspeed | 单卡、DDP 或 ZeRO；ZeRO 完整配置由本 SH 的 DISTRIBUTED 块生成 |

新 QA 产物含冻结 isolation，启动前重新检查实际 train 是否命中保护题和冻结的 MuSiQue 单跳关联规则；混合结果保留零权重来源提供的规则。结构化原生浏览器数据另外校验 tokenizer 模板、native encoding 和上下文契约。完整字段见 60，修改后检查归档配置。

## 3. 校验计划与正式训练

先设 `SA_PLAN_ONLY=true`，运行所选入口：

```bash
bash scripts/plain/nq/sh/00_train.sh
# 或同一 prepared 数据的 Beacon 配置
bash scripts/beacon/nq/sh/00_train.sh
```

计划检查来源、协议、tokenizer、长度、划分和多卡配置，生成 train.yaml，不加载模型。确认后把同一 SH 改为 PLAN_ONLY=false，再运行以建立正式实验。operation=plan 不能作为测试模型。

正式训练保存脚本、最终配置、日志、数据指纹及模型。默认 LoRA 结束后合并，最终路径见 `models/model/train_summary.json` 的 final_model_path。最终模型要求正式训练成功；运行中/失败实验已完整保存的周期检查点可以[单独评估](40_evaluation.md#checkpoints)。

## 4. Plain

默认 LoRA，通过 TRAINING.use_lora、lora_r、lora_alpha、lora_dropout、lora_target_modules 配置。关闭 use_lora 是全参数训练，需要重新配置资源与优化器。

显存设置包括普通 gradient checkpointing、输出 loss 分块/重算、CPU activation offload；plain_loss_chunk_size 和 plain_cpu_offload_threshold 控制分块/阈值。支持单卡、DDP、ZeRO-2、ZeRO-3。多卡设置变化后重新运行 PLAN_ONLY。

## 5. Beacon

默认 configured 布局、whole 观测压缩、窗口关闭、固定 beacon_ratio=16。只压缩工具正文，保留 system、问题、assistant 监督和工具边界；与 Plain 使用相同 prepared 和监督标签。

| 实验 | 配置及联动 |
|---|---|
| 固定比例 | BEACON.beacon_ratio；推理读取 checkpoint，比例越小 Beacon 越多 |
| 随机比例训练 | beacon_compression_mode=random、beacon_compression_ratios；按样本采一次，推理仍用固定 ratio |
| 窗口布局 | beacon_information_mode=window、beacon_window_enabled=true、beacon_window/beacon_stride；stride 不大于 window |
| 兼容整段布局 | TRAINING.beacon_layout_policy=whole 会规范化部分字段，检查 train.yaml |
| Qwen3.5 线性状态 | beacon_linear_writer_rank 控制 writer；beacon_preserve_native_linear_state 为原生状态消融 |
| 问题条件记忆 | beacon_question_memory_v1、beacon_question_max_tokens，默认关闭 |
| 输出蒸馏 | beacon_output_distill_weight>0 额外加载 teacher；配置温度、选点、文档依赖权重及 teacher 路径/设备 |
| 辅助监督 | beacon_information_loss、beacon_continuation_loss_weight、beacon_readout_distill_weight；开关和正权重同时满足才生效 |
| 显存优化 | beacon_checkpoint_blocks、beacon_checkpoint_loss、beacon_cpu_offload_activations；不用普通 gradient_checkpointing 替代有状态压缩路径的重算 |

除 TRAINING 项外，上表压缩字段均位于 BEACON，SH 前缀为 SA_BEACON__，完整参数见 60。Beacon 多卡支持 DDP/ZeRO-2。teacher 的 auto/cuda 按 LOCAL_RANK 放置；cuda:N 相对于可见 GPU，需与进程匹配，并为 teacher 预留额外资源。

分段损失：Plain 位于 TRAINING.loss_segments，Beacon 位于 BEACON.loss_segments。默认权重均 1，0 表示不监督该段；工具观测体仍按协议屏蔽。恢复过的非法调用只有在预处理 RECOVERY_POLICY=mask 并通过契约重验后才屏蔽，不能直接删除上下文。

<a id="delay-training"></a>

## 6. Beacon delay 训练

训练/验证 loss 与生成的压缩时机分别配置：

```bash
# 训练 SH
export SA_BEACON__BEACON_TRAIN_MODE=delay
export SA_BEACON__BEACON_PRESERVE_NATIVE_LINEAR_STATE=false
# 测试 SH；按实验设计独立选择
export SA_GENERATION__BEACON_MODE=delay
```

训练默认 immediate，beacon_train_mode 写入训练与模型配置，控制带 labels 的前向；生成另读 GENERATION.beacon_mode，可以比较四种训练/推理组合。delay 要求 enable_beacon=true、preserve_native_linear_state=false。

每批工具正文 D 与随后 assistant 真实序列 A：从已提交历史分出可微 reader，读取 D 原文及 A，计算 A 的主 CE 一次；恢复读取 D 前的状态，以 Beacon 和 strict writer 提交压缩状态；在压缩状态上重放 A 建立下一轮状态，不重复计算 CE。原文 reader 的循环/卷积末态不直接继承。

| 损失 | delay 读出位置 |
|---|---|
| 主 CE | 原文 reader，首次检索前走普通路径 |
| 输出 KL | 压缩后重放分支，沿用选点、温度和文档依赖权重 |
| information 续写 | 正式 Beacon 压缩窗口，不在 reader 重复计算 |
| writer readout | 正式压缩提交，保留原问题记忆条件 |

压缩/重放保留 autograd 图，不 detach 历史，后续轮 CE 可以训练旧 Beacon/writer。轮次由原 labels 判断：工具正文之间有 assistant 监督才分轮，多调用/子文档不额外分轮。支持固定/随机比例、block/loss checkpoint、CPU offload。

最后一批正文的原文 CE 不直接训练自身随后提交的 Beacon，需依赖后续轮、压缩后 KL 或辅助损失。只有单轮观测且关闭辅助监督时，不能认为自身压缩表示已获监督。delay 增加前向、重放和激活成本，真实 4B 显存和质量仍需实验测量。

## 7. 训练后检查

核对 job.status、train_summary、最终权重/分片完整性，记录 prepared 的 counts 与计长分布。独立 benchmark 按[40 测试](40_evaluation.md)执行；`tools/84` 的训练题生成只作拟合诊断，不是泛化成绩。
