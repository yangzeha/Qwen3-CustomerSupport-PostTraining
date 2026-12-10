# Qwen3-1.7B 客服工具调用 SFT / DPO / GRPO 复现实验报告

日期：2026-12-10。所有报告指标来自本机/远端保存的原始预测、指标 JSON 和训练日志；数据为合成客服场景。

## 摘要

- 使用本地 Qwen3-1.7B-Instruct、单张 H200 和项目隔离环境完成了 LoRA SFT/DPO checkpoint 的恢复，以及两种初始化的真实 GRPO 更新（DPO→GRPO、SFT→GRPO）。未运行 Full SFT，因为没有找到其权重；依用户要求没有重训。
- 最终冻结 Final Blind 为800条。Base 成功548/800（68.50%）；LoRA SFT、标准 DPO、DPO→GRPO（Dev选中step0）、DPO→GRPO最佳非零step10、DPO+SFT辅助变体均为775/800（96.875%）；SFT→GRPO最佳非零step20为774/800（96.75%）。
- LoRA SFT、标准 DPO、DPO→GRPO step0、DPO→GRPO step10、DPO辅助变体在 Final Blind 上的逐样本原始预测文件 SHA-256 完全相同，表示这些模型对800条盲测请求给出了完全相同的贪心输出。标准 DPO 与 SFT 的成功/失败转换均为0。
- DPO 在 Development 为782/800，对比 LoRA SFT 779/800；锁定候选后的 Confirmation 为765/800，对比 SFT 750/800；但 Final Blind 两者同为775/800且原始输出逐行相同。因此本次证据不支持“DPO提升了独立最终测试上的贪心任务能力”。
- GRPO 完成了有效 rollout、反向传播和 LoRA 参数更新，但三个 run 的多数 reward 组零方差；Development 按预设成功率规则均选择 step0。最佳非零 DPO→GRPO step10 在 Development 782/800，比起点785/800低3例；Final Blind 的原始输出与 DPO完全一致。GRPO没有展示出独立任务增益。
- Final Blind 是完全合成的特定工具调用任务，结果不能直接外推到真实客服、开放域指令跟随或其他数据集。

## 项目与环境

| 项目 | 实际记录 |
|---|---|
| 基座 | 本地恢复的 Qwen3-1.7B-Instruct |
| 设备 | NVIDIA H200；可见显存约143,771 MiB |
| Python / PyTorch | Python 3.10.21；PyTorch 2.7.1+cu128 |
| 训练依赖 | Transformers 4.52.4、TRL 0.19.1、PEFT 0.15.2、Accelerate 1.4.0、Datasets 3.6.0 |
| 环境隔离 | 仅在项目 `.grpo-venv` 安装离线 wheel；复用共享只读基础环境，不改系统 Python |
| 外网 | 实验时使用本地文件和离线变量；没有下载新模型、调用商业 API 或并行运行 GPU 任务 |
| 数据 | Train 7,200；Development、Confirmation、Final Blind 各800；全部合成 |
| 随机种子 | 42；本轮没有多种子复现 |

Qwen3 模型上传后，两片权重、索引、配置、Tokenizer 等均通过 `UPLOAD.SHA256SUMS.txt` 校验。当前模型及数据哈希记录于 `reports/final_model_lock_20261210.json`。

## 数据隔离

模型选择仅使用既有冻结 Development。Confirmation 在模型锁定后运行一次；Final Blind 在候选路径、权重、数据哈希、评测代码和解码设置锁定后运行一次。

原始 `frozen_v2` 缺少 `final_blind.jsonl`，因此使用源码 `source/build_v2_data.py` 从历史 Train 与订单模拟数据库生成 `datasets/frozen_v2_complete`。新目录中的 Train、Development、Confirmation 与训练/选参输入 SHA-256 一致；新增 Final Blind 为800条、8类各100条。六组跨 split 审计（Train-Dev、Train-Confirmation、Train-FinalBlind、Dev-Confirmation、Dev-FinalBlind、Confirmation-FinalBlind）中，精确文本、归一化文本、模板族、模板文本、实例ID、实体和字符 TF-IDF 3–5gram cosine≥0.85 近似重复均为0，标签冲突为0。

近似检查是字符 n-gram 词面代理，不是语义模型。所有数据都是基于固定规则生成的合成数据，审计不能证明现实语义分布完全独立。数据哈希与检查分母见 `datasets/frozen_v2_complete/manifest.json`、`isolation_audit.json`。

## LoRA SFT 与 DPO 既有选择结果

这些候选在新节点前已完成训练，本轮复用 checkpoint，不覆盖旧 run。选择只使用 Development：

| 候选 | Development task success | 说明 |
|---|---:|---|
| Qwen3-1.7B LoRA SFT | 779/800（97.375%） | Q/K/V/O LoRA，rank32，alpha64，lr1e-4，3 epochs/1,350 steps；训练556.60秒，历史记录峰值分配42,816.63 MiB，12,845,056可训练参数 |
| 标准 DPO | 782/800（97.75%） | 从所选 SFT adapter 初始化；冻结同一 SFT reference；lr1e-6、beta0.1、40 steps；训练88.54秒，峰值分配45,827.32 MiB |
| DPO + SFT辅助损失 | 792/800（99.0%） | alpha0.5、Step20，作为单独诊断变体；不能记为标准 DPO |

其中历史训练计时/显存沿用旧 run 日志，不属于这次新节点上的复测。LoRA 可训练占比按基座参数量约1.733B计算约0.741%。本轮无 Full SFT 权重，不能做同一协议的 Full-vs-LoRA 资源实测，也不把历史 Full SFT 指标混入本次表格。

## GRPO 训练设置与结果

使用 TRL 0.19.1 的 `GRPOTrainer`、`loss_type=grpo`、beta0.02、`scale_rewards=True`、不用 vLLM。DPO→GRPO 保持原自定义 DPO LoRA 冻结，在其内部 Linear 的 Q/K/V/O 目标上附加新 PEFT LoRA；Reference 与 step0 policy 由同一 DPO checkpoint 初始化，仅禁用新 adapter。初始化检查中选定提示的最大 logit 差为0。新可训练参数12,845,056个；原 DPO LoRA 同量冻结。

| Run | 起点 / 配置 | Development task success（逐检查点） | Dev选中 | 零方差 reward 组 | Trainer时间 | 峰值分配 / 保留显存 |
|---|---|---|---:|---:|---:|---:|
| Smoke | DPO，10步，G=6，T=1.0，lr1e-6 | 785→783/800（step0→10） | 0 | 6/8（75.0%） | 69.26秒 | 10,773.7 / 12,458 MiB |
| 正式短跑 | DPO，30步，G=8，T=1.2，lr3e-7 | 785→782→770→780/800（step0/10/20/30） | 0 | 11/16（68.75%） | 192.21秒 | 12,089.9 / 14,064 MiB |
| 控制 | LoRA SFT，20步，G=8，T=1.2，lr3e-7 | 778→775→777/800（step0/10/20） | 0 | 8/12（66.67%） | 122.01秒 | 12,089.9 / 14,064 MiB |

烟测初始新 adapter 到 step10 的逐元素比较中，12,845,056个可训练元素有12,826,227个非零变化；224个目标张量均发生变化，最大绝对差2.8268e-6。训练真实更新已证实，但最佳验证 checkpoint 仍是step0。零方差组比例与 GRPO Loss/Reward/KL/Entropy/梯度曲线见 `metrics/grpo_*_20261210.csv`、`runs/grpo_*`。

Reward 组件为 decision/tool/argument-F1/format，并包含安全惩罚；澄清/拒绝请求对不适用 tool/argument 组件做掩码与权重重归一。多数组候选获得完全相同的奖励（全部成功或全部失败），组内相对优势接近0。当前任务已由 SFT/DPO 在合成分布上接近饱和，温度提高和8 generations没有消除该问题。

## 锁定后统一评测

### Confirmation（800条，非选参）

| 模型 | Task Success | JSON | Refusal | Clarification | Hallucination |
|---|---:|---:|---:|---:|---:|
| Base | 541/800（67.625%） | 672/800（84.0%） | 0/100 | 216/300（72.0%） | 25/800（3.125%） |
| LoRA SFT | 750/800（93.75%） | 800/800 | 100/100 | 275/300 | 0/800 |
| LoRA + DPO | 765/800（95.625%） | 800/800 | 100/100 | 275/300 | 0/800 |
| DPO + GRPO（Dev选中step0） | 765/800（95.625%） | 800/800 | 100/100 | 275/300 | 0/800 |
| DPO + GRPO（step10，最佳非零） | 760/800（95.0%） | 800/800 | 100/100 | 275/300 | 0/800 |
| DPO + SFT auxiliary | 756/800（94.5%） | 800/800 | 100/100 | 275/300 | 0/800 |
| SFT + GRPO（step20，最佳非零） | 752/800（94.0%） | 800/800 | 100/100 | 275/300 | 0/800 |

DPO vs SFT 的配对结果：15条失败转成功、0条成功转失败，task success差+1.875个百分点，配对 bootstrap 95% CI `[+1.00,+2.875]`个百分点。确认结果不用于再选模型。

### Final Blind（800条，一次性）

| 模型 | Task Success | Intent / Tool / Argument Exact | JSON | Refusal | Clarification | Hallucination |
|---|---:|---:|---:|---:|---:|---:|
| Base | 548/800（68.50%） | 71.625% / 71.625% / 71.125% | 674/800（84.25%） | 0/100 | 225/300（75.0%） | 25/800（3.125%） |
| LoRA SFT | 775/800（96.875%） | 96.875% / 96.875% / 96.875% | 800/800 | 100/100 | 300/300 | 0/800 |
| LoRA + DPO | 775/800（96.875%） | 96.875% / 96.875% / 96.875% | 800/800 | 100/100 | 300/300 | 0/800 |
| DPO + GRPO（Dev选中step0） | 775/800（96.875%） | 96.875% / 96.875% / 96.875% | 800/800 | 100/100 | 300/300 | 0/800 |
| DPO + GRPO（step10，最佳非零） | 775/800（96.875%） | 96.875% / 96.875% / 96.875% | 800/800 | 100/100 | 300/300 | 0/800 |
| DPO + SFT auxiliary | 775/800（96.875%） | 96.875% / 96.875% / 96.875% | 800/800 | 100/100 | 300/300 | 0/800 |
| SFT + GRPO（step20，最佳非零） | 774/800（96.75%） | 96.75% / 96.75% / 96.75% | 800/800 | 100/100 | 299/300 | 0/800 |
| Full SFT | N/A：当前无 checkpoint，且本轮不重训 | N/A | N/A | N/A | N/A | N/A |

配对比较见 `metrics/frozen_split_paired_comparisons_20261210.csv`。Base→LoRA SFT 有251条失败转成功、24条成功转失败，净增227/800（+28.375个百分点），bootstrap 95% CI `[+25,+32]`个百分点。SFT vs DPO 的失败/成功转换数均为0、差值和CI均为0；两者800条逐样本原始预测文件 SHA 完全相同。DPO+GRPO step10和DPO辅助变体同样与SFT逐样本输出完全相同。SFT+GRPO step20有0条恢复、1条退化，差值−0.125个百分点，95% CI `[−0.375,0]`个百分点。

Final Blind 上 GRPO 没有增加任务能力。虽然 DPO 在 Development 与 Confirmation 高于 SFT，但在 Final Blind 上没有改变任何贪心输出；因此不能把前两者的提升写成最终泛化提升。辅助损失变体在 Development 得分最高，却在 Confirmation低于标准DPO，在 Final Blind仍与SFT相同，提示开发集选择可能过拟合或指标差异主要来自少数样本。

## Full SFT 缺失说明

当前新节点 `checkpoints/`、项目目录和本地 `t5_qwen_comparison_20261209` 可见产物中没有 Qwen3-1.7B Full SFT 权重。可见旧实验报告/预测不能替代模型权重，也不能在本轮新冻结测试上重算。因此正式表中标 N/A，不使用历史分数冒充同协议对照，不重新训练 Full SFT。

## 结论与边界

1. 在这套合成任务与冻结协议上，LoRA SFT 相对 Base 的收益清晰且可复核。
2. 标准 DPO 的 Development/Confirmation 结果较好，但 Final Blind上与SFT预测逐行一致；当前证据不足以说 DPO 提升了独立泛化任务能力。
3. GRPO 真正执行了训练，但组内奖励常无方差，按 Development 选出的 step0未获新增训练；最佳非零 DPO→GRPO step10 在Dev较起点低3例、Final Blind输出仍与父模型一致。SFT→GRPO控制也没有收益。
4. 没有拿 Final Blind 调参，也没有为得到递增曲线改变评分或数据。Full SFT未评测；QLoRA、vLLM推理优化、本轮未开展。
5. 只有单个 seed；样本为合成且任务规则有限，不能代表真实企业业务。严格隔离降低了已知模板/实体泄漏风险，但词面审计不能证明完全无语义重叠。

完整模型、数据、代码与预测 SHA-256、环境路径、checkpoint 选择和盲测读取状态见 `reports/final_model_lock_20261210.json`。逐样本预测、真实错误案例、逐步训练曲线和命令均随项目交付。

## 最终交付文件

- 完整结果包：`qwen3_customer_support_posttraining_v2_results.zip`（388 项，约 1.22 GB）。包含源码、冻结数据、adapter、GRPO 中间 checkpoint 与优化器状态、训练日志、训练 reward、Development/Confirmation/Final Blind 逐样本预测和本报告。
- `reports/SHA256SUMS_20261210.txt` 为包内 387 个普通文件的 SHA-256 清单（清单不对自身做哈希）；归档时排除了 Python 缓存、历史 PID 文件和敏感文件模式。
- Qwen3-1.7B base 权重约 3.8 GB，未复制进结果包。该权重的已验证路径和分片 SHA-256 记录在 `reports/final_model_lock_20261210.json`；在其他机器复现时必须取得相同 base 权重并校验哈希。
- 核心源码阅读与面试材料为 `CORE_CODE_GUIDE_20261210.md` 和 `INTERVIEW_GUIDE_20261210.md`；真实 Final Blind 病例见 `reports/final_blind_casebook_20261210.csv`。
