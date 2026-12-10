# 实验配置与结果

口径。Development 用于选模，Confirmation 与 Final Blind 是锁定候选后的两套评测。每套 800 条记录。Final Blind 已使用，未来只能作历史测试集。下表 N/A 表示未评测、不适用或原始证据未恢复，并在相应段落说明。训练配置和资源数字以档案中记录的计时口径列出。无单独的全参数微调新结果。

## 共用基座和环境

`Qwen/Qwen3-1.7B`，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，单张 NVIDIA H200（143,771 MiB），Python 3.10.21、Torch 2.7.1+cu128、Transformers 4.52.4、PEFT 0.15.2、TRL 0.19.1。Base 是未经本项目微调的基座。Base 没有项目 LoRA、学习率、优化器、训练批次、累积、轮次、步、训练时间或训练显存。统一评测 batch 16、greedy、1 beam、最多 128 个新 token，所有完成阶段和分片记录以 [模型锁](../reports/final_model_lock_20261210.json) 为准。

## LoRA SFT 搜索及最终选择

起点均为同一原始基座，数据均为 7,200 条 Train。每个 run 用 AdamW、权重衰减 .01、batch 16、累积 1、Dev batch 32、seed 42、dropout .05、无 warmup、梯度裁剪 1，FP32 参数配 CUDA BF16 autocast。对照中按 QKVO、或 QKVO 与 gate/up/down 配置模块，最终无额外 embedding 更新。单 run 用 Dev success 和 completion loss 选 epoch，跨 run 使用 Dev success、tool、argument、JSON 与 completion loss。三轮组从基座重训，不从初始 450 步续训。

| Run | 起点 / rank / alpha | LR | Epoch / Step | 可训练参数 | GPU 峰值分配 / 保留 MiB | 训练耗时秒 | Dev Task Success |
|---|---|---|---|---:|---|---:|---:|
| qkvo_r32_lr1e4（初始） | Base / 32 / 64 | 1e-4 | 1 / 450 | 12,845,056 | 42,806.27 / N/A | 186.14 | 776/800 |
| qkvo_r64_lr1e4 | Base / 64 / 128 | 1e-4 | 1 / 450 | 25,690,112 | 43,055.87 / N/A | 185.94 | 775/800 |
| qkvo_r128_lr1e4 | Base / 128 / 256 | 1e-4 | 1 / 450 | 51,380,224 | 43,549.45 / N/A | 186.77 | 756/800 |
| qkvo_r64_lr5e5 | Base / 64 / 128 | 5e-5 | 1 / 450 | 25,690,112 | 43,055.87 / N/A | 186.34 | 769/800 |
| attention_ffn_r64_lr1e4 | Base / 64 / 128 | 1e-4 | 1 / 450 | 69,730,304 | 52,879.68 / N/A | 212.43 | 775/800 |
| sft_qkvo_r32_3ep（最终） | Base / 32 / 64 | 1e-4 | 3 / 1350 | 12,845,056 | 42,816.63 / 52,538 | 556.60 | 779/800 |

单轮五组的 Confirmation 与 Final Blind 均 N/A。三轮组的结果见末表。配置和命令见 [搜索配置](../configs/sft_search.json)、[运行命令](../commands.sh)、[最终选定配置](../adapters/lora_sft_final/selection.json)。资源和单轮 Dev 来自 [历史归档表](../reports/sft_development_search.md) 与 [任务状态](../TASK_STATE.md)，五个单轮及三轮的完整逐步原始日志未在当前副本找到。

## 标准 DPO、SFT 正则化 DPO

都从三轮 SFT 初始化；Reference 是冻结的独立 SFT 副本。仍为 attention QKVO、rank 32、alpha 64，只训练全部 12,845,056 个 LoRA A/B 参数。权重配置中的 dropout .05 在 DPO 更新期间因 eval 模式关闭。输入是同一 320 对 Train 偏好样本，batch 8 对、Dev batch 32、无梯度累积（每批一步）、AdamW 无 weight decay、LR 1e-6、β=.1、seed 42，40 步单遍处理 320 对。运行到 40 步和选择中间 checkpoint 是两个概念。以 Dev 指标选择标准组与辅助组，标准组也比较 Step 0。

| Run | Chosen CE 系数 | 实跑 / 入选 Step | Dev Task Success | 秒（含验证） | 峰值 GPU 分配 / 保留 MiB | 记录 |
|---|---:|---|---:|---:|---|---|
| standard | 0 | 40 / 40 | 782/800 | 88.54 | 45,827.32 / 47,252 | [逐步损失及 margin](../logs/dpo_standard_steps.jsonl)、[配置](../adapters/lora_dpo_best/selection.json) |
| aux 0.1 | 0.1 | 40 / 40 | 782/800 | 124.41 | 67,590.51 / 69,428 | [历史归档](../reports/dpo_diagnosis.md) |
| aux 0.3 | 0.3 | 40 / 40 | 776/800 | 123.76 | 67,590.51 / 69,428 | [历史归档](../reports/dpo_diagnosis.md) |
| aux 0.5 | 0.5 | 40 / 20 | 792/800 | 123.37 | 67,590.51 / 69,428 | [已选配置](../adapters/lora_dpo_sft_aux_best/selection.json)、[历史归档](../reports/dpo_diagnosis.md) |

Aux 0.1/0.3 未进入最终锁定评测，其 Confirmation 与 Final Blind 为 N/A。辅助组原始逐步日志未恢复，表中资源数字来自历史记录。标准日志第一步 loss 0.693147，末步 0.588451，不同 step 采用不同训练批次，不能把首尾 margin 视为同样本对照。DPO 没有单独的 KL 日志，参见 [`run_dpo.train`](../source/run_dpo.py#L134)。偏好数量、来源与负例准确性见 [原始审计](../datasets/dpo_preference_audit.json)。

## GRPO 三组实际训练

共享 7,200 条 Train 的 prompt 池。原起点 adapter 冻结，添加 rank 32、alpha 64、dropout .05 的 PEFT LoRA 到旧 QKVO wrapper 的内部 Linear，共 12,845,056 个新参数可训练。TRL 0.19.1 GRPO、AdamW Torch、cosine、warmup ratio .05、training batch 4、累积 1、生成 batch `4×G`、top-p .9、completion cap 128、β .02、BF16、gradient checkpointing、seed / data seed 42。三个都是按步数停止的短跑，没有完成一个 Train epoch。Trainer 记录的终点 epoch 约 .000926/.002083/.001389，见各自 `trainer_log_history.json`。按 Dev 成功率、JSON 和较早 step 比较。

| Run | 起点 | 步数 / G / 温度 / LR | 已记 rollout | Dev 按 step（/800） | 选择 / 最佳非零 | 峰值分配 / 保留 MiB | Trainer / 含初始化与验证秒 |
|---|---|---|---|---|---|---|---|
| [DPO smoke](../runs/grpo_dpo_smoke_nested_fix/summary.json) | 标准 DPO Step 40 | 10 / 6 / 1.0 / 1e-6 | 8 组 48 条；零方差 6/8 | 0:785，10:783 | 0 / 10 | 10,773.70 / 12,458 | 69.26 / 138.96 |
| [DPO 短跑](../runs/grpo_dpo_lr3e7_t1p2_g8_30/summary.json) | 标准 DPO Step 40 | 30 / 8 / 1.2 / 3e-7 | 16 组 128 条；零方差 11/16 | 0:785，10:782，20:770，30:780 | 0 / 10 | 12,089.91 / 14,064 | 192.21 / 248.43 |
| [SFT 起点对照](../runs/grpo_sft_lr3e7_t1p2_g8_20/summary.json) | LoRA SFT Step 1350 | 20 / 8 / 1.2 / 3e-7 | 12 组 96 条；零方差 8/12 | 0:778，10:775，20:777 | 0 / 20 | 12,089.91 / 14,064 | 122.01 / 184.74 |

Smoke 未进入最终锁定评测。正式表报告 DPO 短跑的 Step 0 和 Step 10、SFT 对照的 Step 20。GRPO run 里的 Step 0 与相应历史 Dev 训练阶段数值有小幅差别，原因未单独隔离；run 内以记录的同协议结果为比较基准。可用原始文本日志在 [logs](../logs/)，逐步 loss/KL/reward/entropy/梯度、配置和 checkpoint metadata 在 [runs](../runs/) 与 [训练曲线](../metrics/grpo_training_curves_20261210.csv)。训练权重和 optimizer 不随仓库打包。

### 旧 GRPO 失败与排错

| 诊断 | 历史命令和可证实结果 | 不可复核或不适用字段 |
|---|---|---|
| `grpo_dpo_smoke` 初次合并 | 创建 trainer 前的 BF16 logit 守卫报告差值 0.3125，未产生优化更新。计划 DPO 起点、rank32、LR 1e-6、G=4、T=.7、β=.02、10 步 | GPU / 耗时 / Dev / Confirmation / Blind 均 N/A |
| `grpo_dpo_smoke_mergefix` 与 `grpo_dpo_smoke_fix3` | [历史命令](../commands.sh) 含入口与计划参数。同上配置，单凭命令不能确认更新 | 实际步数、训练参数量、batch、耗时、显存与所有评测均 N/A |
| `grpo_dpo_smoke_fix2` 合并式中间运行 | 历史记录为真实更新 10 步后摘要写入失败，11/12 组奖励零方差。记录中的合并 Step 0 为 771/800，独立 DPO 当时为 782/800 | 原始逐步日志和权重未随当前快照同步。训练参数量、GPU、耗时、非零 Dev、Confirmation/Blind N/A |
| `grpo_dpo_smoke_nested` | DPO 起点、rank32、G=6、T=1、LR 1e-6、计划 10 步，旧 adapter 意外解冻被前置检查拦截，未更新 | 实际训练步 0；训练资源与评测 N/A |
| BF16/FP32 合并探针 | 16 条提示，历史报告记 FP32 logit 最大差约 0.00159、BF16 约 4.625、16/16 greedy 一致。说明小样本不足以认证全量等价 | 比较探针无训练，GPU/耗时 N/A，原始 probe JSON N/A |

这些 run 的命令与可得诊断保留在 [GRPO 合并诊断](../reports/grpo_merge_diagnosis.md) 和 [任务状态](../TASK_STATE.md)。其中部分原始失败日志与旧 checkpoint 由报告引用，但当前快照缺失，仓库未重造。

## 锁定后统一指标

| 候选 | Development 成功 | Confirmation 成功 | Final Blind 成功 |
|---|---:|---:|---:|
| Base | N/A | 541/800，67.625% | 548/800，68.50% |
| Full SFT | N/A | N/A | N/A |
| 最终 LoRA SFT | 779/800 | 750/800，93.75% | 775/800，96.875% |
| 标准 DPO Step 40 | 782/800 | 765/800，95.625% | 775/800，96.875% |
| DPO+SFT α .5 Step 20 | 792/800 | 756/800，94.50% | 775/800，96.875% |
| DPO→GRPO 选择 Step 0 | 785/800 | 765/800，95.625% | 775/800，96.875% |
| DPO→GRPO 非零 Step 10 | 782/800 | 760/800，95.00% | 775/800，96.875% |
| SFT→GRPO 非零 Step 20 | 777/800 | 752/800，94.00% | 774/800，96.75% |

见 [Confirmation CSV](../predictions/confirmation_locked_20261210/metrics.csv)、[Final Blind CSV](../predictions/final_blind_locked_20261210/metrics.csv)、[汇总指标](../metrics/frozen_split_model_metrics_20261210.csv) 与 [配对统计](../metrics/frozen_split_paired_comparisons_20261210.csv)。Base→SFT 净增 227/800，配对 Bootstrap 95% CI 为 +25 至 +32 个百分点。标准 DPO、辅助 DPO、DPO→GRPO Step 0/10 与 SFT 在 Final Blind 的全预测文件相同。SFT→GRPO Step 20 在 Final Blind 少 1 条成功。数据、模型及代码摘要保留在 [模型锁](../reports/final_model_lock_20261210.json)，本包中的机器路径为占位符。
