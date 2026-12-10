# 面试准备：Qwen3 客服工具调用后训练复现

## 90 秒项目介绍

我在单张 H200 上复现了一个合成企业客服工具调用任务，使用本地 Qwen3-1.7B-Instruct，做了 LoRA SFT、标准 DPO 及 TRL GRPO 短跑。数据集包含订单查询、物流、退款、取消、澄清和拒绝等场景，并按模板/实例划分 Train、Development、Confirmation 与一次性 Final Blind。模型输出结构化工具调用，再由确定性本地评分器检查 JSON、工具、参数和业务结果。LoRA SFT 在 Final Blind 上达到 775/800（96.875%），Base 为 548/800（68.5%）。DPO 在 Development 和 Confirmation 有提升，但 Final Blind 的输出与 SFT 完全相同；GRPO 有真实采样和参数更新，然而 Development 最佳候选为 step 0，组内奖励零方差比例约 67%–75%，未观察到独立测试收益。我把这些负结果和数据、模型哈希、预测及日志一起保留，没有把训练更新夸大成任务能力提升。

## 高频问题与简明回答

### 1. 为什么选择 Qwen3-1.7B？

本轮目标是在已有客服工具调用后训练项目上验证 LoRA、DPO、GRPO 链路；1.7B 能在单张 H200 上进行真实采样式 GRPO，同时保留历史 T5 结果作背景。本轮没有重训 T5、Qwen 0.6B 或 Full SFT。

### 2. 训练数据是什么？是否真实客户数据？

数据是固定 seed 的本地合成请求、订单状态和目标工具调用。工具行为由本地确定性规则模拟；没有真实客户数据、商业 API 或付费数据。报告明确承认合成任务可能有模板偏差。

### 3. SFT 到底优化什么？

Qwen 用 chat template 构造系统消息、用户请求和工具 schema。目标为结构化 tool-call completion，并追加 EOS。编码器把 prompt token 的 label 设为 `-100`，因此 causal LM 交叉熵只监督 completion。SFT 用 BF16 autocast、AdamW、梯度裁剪，并按 Development 任务成功率及 completion loss 保存模型。

### 4. LoRA 的公式和本项目配置是什么？

线性层输出为 `W x + (alpha/r) B A dropout(x)`；底座权重冻结，只训练低秩 A/B。Qwen SFT 选择 attention 的 Q/K/V/O projection；本轮最终 SFT rank 32、alpha 64、dropout 0.05。rank32 adapter 训练参数数约 12,845,056（约 0.741% 的 1.733B 参数，按项目日志口径）；这是参数效率，不等同于端到端显存一定同比下降。

### 5. DPO 如何避免 reference 不一致？

策略与 reference 均从同一 SFT checkpoint 初始化；reference 是独立深拷贝且冻结。代码在 step 0 核验 chosen/rejected 的 policy/reference log-prob 一致，训练后检查 reference 没有梯度、policy LoRA 有变化。目标是 `-log sigmoid(beta * (policy_margin - reference_margin))`。额外的 SFT auxiliary loss 是单独变体，不能叫标准 DPO。

### 6. DPO 的结果应该怎么解释？

Development：LoRA SFT 779/800，标准 DPO 782/800；Confirmation：750/800 对 765/800；但一次性 Final Blind 两者都为 775/800，且 800 条原始贪心预测文件 SHA 一致。因此只能说 DPO 在开发与确认集上有较高分，不能声称已改善盲测泛化任务表现。

### 7. GRPO 与 DPO 的训练样本有什么不同？

DPO 直接用 chosen/rejected pair 计算相对 log-prob 优化；GRPO 只给 Train 请求和工具 schema，让模型在线采样多个 completion，再由 reward function 给分并做组内相对优势。Prompt 没有包含 gold target。该实现使用 TRL 0.19.1 GRPOTrainer，不调用 vLLM。

### 8. 本项目 GRPO 的奖励包括什么？

决策 0.45、工具 0.25、参数 F1 0.25、格式 0.05，并加权 ±0.10 的安全项。对澄清/拒绝，工具和参数项不适用，decision/format 权重重新归一化。格式不是全部奖励；错误拒绝、错误执行、虚构参数或非法工具调用会被安全项惩罚。

### 9. 为什么 GRPO 没效果？

三个短跑都有真实 rollout 和反向更新，但 Development 选出的 checkpoint 均为 step 0；DPO→GRPO 正式短跑的 step20 从 785 降到 770，step30 回到 780，仍低于起点。组内零方差 reward 比例分别约 75%、68.75%、66.67%，意味着大量组内样本全对或全错，组相对优势信号弱。Final Blind 上 DPO→GRPO 非零 step10 与 SFT/DPO 输出完全一样，因此本实验不支持 GRPO 获得了新增任务能力。

### 10. 为什么 Final Blind 很高，也不能直接说已经解决客服？

数据完全合成，工具环境确定且封闭，Final Blind 与训练模板/实体经过脚本隔离审计，但字符 n-gram 不等于语义模型，也无法证明覆盖真实业务表达。因此结果只适用于当前合成协议。需要真实脱敏工单、线上工具权限与人工审计才能验证生产迁移。

### 11. 如何避免用测试集选模型？

GRPO checkpoint 选择使用 Development；Confirmation 和 Final Blind 在模型锁、权重哈希、数据哈希和评测脚本锁定后各跑一次，只报告，不再用其结果改超参或重训。Final Blind 不是调参集。

### 12. 项目未完成什么？

当前节点没有 Full SFT checkpoint，用户明确不要求重训，所以同协议结果为 N/A。也未进行量化、vLLM 性能优化和真实线上评测。GRPO 是短预算控制实验，不代表完整规模 RLVR 训练。

## 简历表达建议

**Qwen3-1.7B 客服工具调用后训练复现**：基于合成订单业务环境实现并评测 LoRA SFT、DPO 与 TRL GRPO；建立按模板族/业务实例隔离的 7,200 Train + 三个 800 样本评测 split，保存数据/模型 SHA、逐样本预测与配对 bootstrap。LoRA SFT 在独立 Final Blind 达到 775/800，较 Base 548/800；DPO 与 GRPO 的盲测输出和成功率未超过 SFT，进一步定位到 GRPO 分组 reward 零方差比例偏高，保留并分析负结果。

简历需保留“合成数据”“独立 Final Blind”“GRPO 未观察到提升”等边界，避免描述成真实企业部署或生产级 Agent。
