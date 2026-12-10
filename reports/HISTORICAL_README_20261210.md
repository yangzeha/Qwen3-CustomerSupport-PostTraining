# Qwen3 Customer Support Post-training v2

本目录保存 2026-12-10 在新 H200 节点继续执行的 Qwen3-1.7B 客服工具调用实验，以及历史 T5/Qwen 工程源码、训练状态、数据、checkpoint、日志与逐样本结果。

## 本轮结果速览

Final Blind 为模型与配置锁定后的一次性 800 样本评测：

| 模型 | Task Success | 说明 |
|---|---:|---|
| Qwen3-1.7B Base | 548/800 (68.50%) | 未微调 |
| LoRA SFT | 775/800 (96.875%) | 开发集选定的 SFT adapter |
| LoRA + DPO | 775/800 (96.875%) | DPO 在 Dev/Confirmation 有变化，但 blind 输出与 SFT 一致 |
| DPO + GRPO（Development 选择） | 775/800 (96.875%) | 选择 step 0；没有增量 GRPO 更新 |
| DPO + GRPO（最佳非零 step 10） | 775/800 (96.875%) | 实际 GRPO 更新，blind 输出仍与父模型一致 |
| DPO + SFT auxiliary | 775/800 (96.875%) | 作为诊断变体，blind 输出与 SFT 一致 |
| SFT + GRPO（最佳非零 step 20） | 774/800 (96.75%) | 控制组；相对 SFT 1 条退化、0 条恢复 |
| Full SFT | N/A | 当前无 checkpoint；本轮按要求未重训 |

本任务使用的是本地合成数据和确定性模拟业务规则，不是线上客服系统，也不代表真实客户工单。Final Blind 结果只支持对当前合成协议的判断。GRPO 实际运行了多候选 rollout 和反向更新，但 Development 选择的 checkpoint 均为 step 0，当前实验未观察到 GRPO 的独立泛化收益。

## 先读这些文件

1. `TASK_STATE.md`：节点恢复、训练与盲测的完整时间线。
2. `reports/reproduction_report_20261210.md`：环境、数据隔离、训练和两套冻结评测结果。
3. `reports/grpo_diagnostics_20261210.md`：GRPO 运行、奖励零方差与 paired comparison。
4. `CORE_CODE_GUIDE_20261210.md`：函数调用图、行号和 758 行精读路线。
5. `INTERVIEW_GUIDE_20261210.md`：面试讲述、技术问题和准确的简历表述。
6. `reports/final_model_lock_20261210.json`：模型/数据/代码及最终评测哈希。

## 目录

- `source/`：训练、数据、加载和评测实现。
- `reward_functions/`、`simulator/`：可审计 reward 与业务模拟代码。
- `datasets/frozen_v2_complete/`：Train 7,200；Development、Confirmation、Final Blind 各 800；另含订单库、split manifest、评分协议和隔离审计。全部为合成数据。
- `adapters/`：本轮选择的 LoRA SFT、DPO、DPO+SFT auxiliary 权重。
- `runs/`：GRPO adapters、每 10 步 Trainer checkpoint、优化器状态、训练汇总与奖励记录。
- `predictions/`：Development step 评测、锁定后的 Confirmation/Final Blind 完整逐样本预测。
- `metrics/`：训练曲线摘要、统一模型指标、paired bootstrap 对照。
- `logs/`：运行日志。`.pid` 文件仅为历史进程记录，不可视为当前进程状态。
- `reports/`：中文复现报告、病例册、数据与模型 lock。
- `commands.sh`：已执行训练与评测命令记录；环境路径需按目标主机调整。

## 复现条件

本地环境为新节点项目隔离的 `.grpo-venv`：Python 3.10.21、PyTorch 2.7.1+cu128、Transformers 4.52.4、TRL 0.19.1、PEFT 0.15.2、Accelerate 1.4.0、Datasets 3.6.0。实测 GPU 为 NVIDIA H200。

结果 ZIP 不包含约 3.8 GB 的 Qwen3-1.7B base 权重。运行前需要在授权的本地目录提供该模型；预期的远端模型目录和逐文件 SHA-256 在 `reports/final_model_lock_20261210.json`。LoRA adapter 不能独立替代 base 权重。项目内保留了 adapter、数据、源码、训练日志、优化器状态和逐样本预测。

解压后，在 Linux 项目根目录按本地模型路径和虚拟环境修改 `commands.sh` 的 `PROJECT`、`PY`、`BASE`，并使用项目原有依赖环境。Final Blind 评测入口要求 lock 文件且校验冻结模型集合；不要在看过 Final Blind 后重新训练或选择 checkpoint。

## 报告口径

- Development 用于选择；Confirmation 和 Final Blind 均在锁定后只评测一次。
- 不可用 Full SFT 权重标记为 N/A，未用旧报告分数代替本轮同协议评测。
- GRPO step 0 是有效的父模型/零更新选择项；同时保留非零 checkpoint 作为真实训练诊断。
- 字符 n-gram 相似审计不能替代语义模型审计；所有数据均为合成样本。
- 更完整的逐样本结果、统计定义和限制见中文复现报告。
