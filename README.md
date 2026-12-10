# Qwen3 企业客服工具调用后训练

基于 Qwen3-1.7B 的单卡 H200 个人项目。模型从一条合成客服请求选择工具和参数，由本地确定性订单环境执行并评分。覆盖订单查询、物流、退款资格、取消、澄清、拒绝。无真实客服数据或外部业务调用。

## 盲测结果

| 锁定候选 | 历史 Final Blind Task Success |
|---|---:|
| Base | 548/800（68.50%） |
| LoRA SFT | 775/800（96.875%） |
| 标准 DPO / DPO+SFT 辅助变体 | 各 775/800 |
| DPO→GRPO，Dev 选择 Step 0 / 最佳非零 Step 10 | 各 775/800 |
| SFT→GRPO 非零 Step 20 | 774/800 |
| Full SFT | N/A，当前未取得 checkpoint |

LoRA SFT 相对 Base 高 28.375 个百分点，配对 bootstrap 95% CI 为 +25 至 +32 个百分点。DPO 与 GRPO 未获得额外盲测收益。三组 GRPO 实际训练且保存过非零更新，Dev 均选 Step 0。历史 Final Blind 已使用，不用于未来未知盲测。

## 阅读入口

1. [中文项目架构](docs/PROJECT_ARCHITECTURE_CN.md) · [十大章节代码指南](docs/CODE_WALKTHROUGH_CN.md)
2. [实验配置、失败实验和结果](docs/EXPERIMENTS_CN.md) · [简历证据](docs/RESUME_EVIDENCE_CN.md)
3. [完整文件目录和代码行数](docs/FILE_INDEX.md) · [环境与复现说明](docs/REPRODUCIBILITY_CN.md) · [历史运行命令](commands.sh)
4. [冻结数据与审计](datasets/frozen_v2_complete/) · [盲测预测和指标](predictions/final_blind_locked_20261210/) · [模型锁](reports/final_model_lock_20261210.json)

仓库存放真实运行源码、7,200 条 Train、三套各 800 条评测记录、320 对偏好数据、已保存 rollout、日志、配置、逐样本预测及诊断。大文件权重、optimizer 状态和虚拟环境由原实验归档另存。仓库依据实际证据整理，机器路径以占位符表示。[快照说明](docs/REPRODUCIBILITY_CN.md) · [许可和来源](THIRD_PARTY_NOTICES.md)
