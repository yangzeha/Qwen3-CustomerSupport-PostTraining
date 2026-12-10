# Qwen3-1.7B GRPO 诊断记录（2026-12-10）

## 范围与可复现性

- 运行节点：用户新提供的 H200 容器；本轮使用项目内 `.grpo-venv`，依赖来自此前本地 wheelhouse。H200 可见显存 143,771 MiB；本轮 GRPO 峰值分配约 10.5–11.8 GiB、峰值保留约 12.2–13.7 GiB。
- 基座：本地 Qwen3-1.7B。上传后模型分片、索引、Tokenizer 与配置的 SHA-256 全部通过随模型清单校验。
- 初始化：DPO 运行读取选中的 LoRA DPO policy；冻结原有自定义 LoRA 参数，并在每层 Q/K/V/O 的内部 Linear 上附加新的 PEFT LoRA。新可训练参数 12,845,056 个（224 个参数张量）；旧 DPO LoRA 同量冻结。Reference 使用同一初始策略，只禁用新 GRPO adapter。烟测在检查提示上的 policy/reference 最大 logit 差均为 0。
- 训练实现：TRL 0.19.1 `GRPOTrainer`，`loss_type=grpo`、`beta=0.02`、`scale_rewards=True`、不使用 vLLM。GRPO 使用 Train 中的 prompt；正确答案和评分元数据仅作为 reward 函数的样本字段，不进入 prompt。
- 奖励：沿用仓库 `reward_functions/support_rewards.py`。Call 请求按 decision/tool/argument-F1/format 加权；澄清/拒绝请求将不适用的 tool/argument 分数掩码并重归一；危险或虚构操作扣安全奖励。奖励及预测保存在每个 run 的 `rollout_rewards.jsonl`。
- 评测：冻结 Development，800 条，greedy decoding、最多128个新 token、原业务评分器。所有选择只看 Development。

## 真实运行结果

| Run | 起点 | Steps / generations / temperature / LR | Dev Task Success（step0 → 中间步） | Dev 选择 | Reward 零方差组 | 峰值分配 / 保留显存 | 训练 runtime |
|---|---|---|---|---:|---:|---:|---:|
| `grpo_dpo_smoke_nested_fix` | DPO | 10 / 6 / 1.0 / 1e-6 | 785/800 (98.125%) → 783/800 (97.875%) | step 0 | 6/8 (75.0%) | 10,773.7 / 12,458 MiB | 69.26 s |
| `grpo_dpo_lr3e7_t1p2_g8_30` | DPO | 30 / 8 / 1.2 / 3e-7 | 785 → 782 → 770 → 780 / 800（step 0/10/20/30） | step 0 | 11/16 (68.75%) | 12,089.9 / 14,064 MiB | 192.21 s |
| `grpo_sft_lr3e7_t1p2_g8_20` | LoRA SFT | 20 / 8 / 1.2 / 3e-7 | 778 → 775 → 777 / 800（step 0/10/20） | step 0 | 8/12 (66.67%) | 12,089.9 / 14,064 MiB | 122.01 s |

`train_runtime` 是 Trainer 记录的更新阶段时间。run summary 的 wall 时间还包括 Trainer 初始化及 step-0 Development 评测，完整配置见 `metrics/grpo_run_summary_20261210.csv`。逐步的 task、intent、tool、argument、JSON、clarification、refusal、hallucination 指标见 `metrics/grpo_development_steps_20261210.csv`；Loss、reward、KL、entropy、gradient norm 等逐步记录见 `metrics/grpo_training_curves_20261210.csv` 和各 run 原始日志。

烟测 checkpoint 做了逐值比较：12,845,056 个可训练元素中有 12,826,227 个元素发生变化；224 个目标张量均至少有一个变化，最大绝对差为 `2.8267643e-6`。它证明训练确实更新了 adapter；不能据此宣称这些更新改善任务能力。30-step DPO 起点 run 的 Development 最佳仍为 step 0；最佳非零更新是 step 10（782/800），比 step 0 少 3 个成功样本。SFT 起点控制 run 的最佳非零是 step 20（777/800），step 0 为778/800。

## 诊断与结论

1. 三组 run 的最佳 Development checkpoint 都是 step 0。GRPO 已完成真实 rollout、反向传播和非零 adapter 更新，但目前没有证据表明它提高了这套客服任务的总体成功率。
2. 组内奖励方差不足是直接限制：三个 run 中约 67%–75% 的组为零方差。DPO→GRPO 30步配置将 generations 从6提高到8、temperature 从1.0提高到1.2后，仍有11/16组为零方差。奖励日志显示大量组的候选回答全部得满分（1.1）或全部为零，几乎没有可用于组内相对排序的信号。
3. DPO→GRPO 的 step 20 降至770/800，并出现更多 unknown intent / hallucination；step 30有部分恢复但仍低于起点。低学习率减缓了幅度，没有扭转最佳点在step0这一事实。
4. SFT→GRPO 控制也没有超过其 step0。因而当前负结果不只发生在 DPO 初始化；对于已在合成 Train 上微调到高开发集准确率的 policy，当前采样与奖励配置提供的新增训练信号有限。
5. 此结论只适用于这份合成客服工具调用任务与当前训练预算，不外推为 GRPO 一般无效。继续增加步数不如先建立更多有差异的训练候选和硬 prompt，但不能从确认/测试集挖样本。

## 数据冻结与边界

原 `frozen_v2` 缺少 `final_blind.jsonl`。在模型选择已基于既有 Development 完成后，运行官方源码 `source/build_v2_data.py` 从 Train 和订单数据库生成 `datasets/frozen_v2_complete/`。生成文件的 Train、Development、Confirmation SHA 与训练/选参用文件完全相同；新增 Final Blind 为800条、每类100条。脚本的6组跨 split 审计均无精确、归一化、模板族、模板文本、实例、实体或字符 TF-IDF 3–5gram（cosine≥0.85）命中；标签冲突为0。字符近似不是语义模型，不能据此声称绝对无语义重复。

冻结文件与候选模型摘要写在 `reports/final_model_lock_20261210.json`。截至本记录生成时，Confirmation 和 Final Blind 尚未读取模型预测；完成后只报告结果，不继续调参。模型选择锁定后，Full SFT 权重仍未在当前本地项目或新节点找到，因此无法做同协议评测。本轮按用户要求没有重训 Full SFT；历史 Full SFT 结果仅保留为历史记录，不代替本次评测。

## 产物位置

- 完整 GRPO 训练日志、optimizer/checkpoint、adapter、Reward、初始化核验：`runs/grpo_*`。
- 每个 Development step 的800条逐样本预测：`predictions/grpo_*`。
- 代码和命令：`source/grpo_train.py`、`reward_functions/support_rewards.py`、`commands.sh`。
- 评测模型加载器仅为支持缺少 Full SFT 权重而做可选模型参数适配；GRPO 算法和 reward 未因本次评测修改。改动记录会进入最终 diff。

## Confirmation（锁定候选后一次性读取，不用于重新选择）

7个可载入候选均在同一份 Confirmation（800条）上完成统一评测。Full SFT 因权重缺失未运行。

| 候选 | Task Success | Intent / Tool / Argument Exact | JSON Valid | Refusal | Clarification | Hallucination |
|---|---:|---:|---:|---:|---:|---:|
| Base | 541/800 (67.625%) | 74.625% / 74.625% / 67.625% | 672/800 (84.0%) | 0/100 | 216/300 (72.0%) | 25/800 (3.125%) |
| LoRA SFT | 750/800 (93.75%) | 93.75% / 93.75% / 93.75% | 800/800 (100%) | 100/100 | 275/300 (91.667%) | 0/800 |
| LoRA + DPO | 765/800 (95.625%) | 95.625% / 95.625% / 95.625% | 800/800 (100%) | 100/100 | 275/300 (91.667%) | 0/800 |
| DPO + GRPO（Development选中step0） | 765/800 (95.625%) | 95.625% / 95.625% / 95.625% | 800/800 (100%) | 100/100 | 275/300 (91.667%) | 0/800 |
| DPO + GRPO（最佳非零step10） | 760/800 (95.0%) | 95.0% / 95.0% / 95.0% | 800/800 (100%) | 100/100 | 275/300 (91.667%) | 0/800 |
| DPO + SFT auxiliary loss | 756/800 (94.5%) | 94.5% / 94.5% / 94.5% | 800/800 (100%) | 100/100 | 275/300 (91.667%) | 0/800 |
| SFT + GRPO（最佳非零step20） | 752/800 (94.0%) | 94.0% / 94.0% / 94.0% | 800/800 (100%) | 100/100 | 275/300 (91.667%) | 0/800 |

本次 Confirmation 上 DPO 比 LoRA SFT 高15/800；DPO+GRPO 的非零 step10 比 DPO 低5/800。GRPO Development 的零更新候选与 DPO 在 Confirmation 上相同。SFT+GRPO step20 比 SFT 高2/800。该 split 仅用于锁定后的候选确认；这些变化不构成调参依据，也不替代即将执行的 Final Blind。

## Final Blind（一次性锁定评测）

| 模型 | Task Success | 样本数 |
|---|---:|---:|
| Base | 548/800（68.50%） | 800 |
| LoRA SFT | 775/800（96.875%） | 800 |
| 标准 DPO | 775/800（96.875%） | 800 |
| DPO→GRPO（Dev选中step0） | 775/800（96.875%） | 800 |
| DPO→GRPO（最佳非零step10） | 775/800（96.875%） | 800 |
| DPO + SFT辅助损失 | 775/800（96.875%） | 800 |
| SFT→GRPO（最佳非零step20） | 774/800（96.75%） | 800 |

LoRA SFT 与标准 DPO 的最终配对成功/失败转换均为0，bootstrap差值95% CI为[0,0]。DPO→GRPO step0、DPO→GRPO step10和DPO辅助模型的预测 JSONL 与LoRA SFT的逐样本原始输出 SHA-256一致。SFT→GRPO有0条恢复、1条退化，差值−0.125个百分点，95% CI [−0.375,0]个百分点。Full SFT权重缺失，未纳入。

这确认：当前设置确实跑出了非零 GRPO adapter，但其最佳非零权重在盲测的贪心输出与SFT/DPO完全一样；本实验没有观察到 GRPO 带来的盲测任务能力收益。不得把 Development 或 Confirmation 的变化包装成最终泛化提升。

## 完成状态

Confirmation 和 Final Blind 都已按冻结模型列表执行一次；Final Blind 指标、逐样本预测、paired bootstrap 与SHA在 `predictions/final_blind_locked_20261210/` 及 `reports/final_model_lock_20261210.json` 中。脚本导出的30条真实案例及失败类别计数见 `reports/final_blind_casebook_20261210.csv` 和 `reports/final_blind_failure_cases_20261210.md`。
