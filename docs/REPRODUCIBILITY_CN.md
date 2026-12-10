# 复现与文件校验

本仓库是训练结束后的私有证据快照。原项目实验文件保持原状。仓库保留了运行实现及配置和原始日志，包括早期失败阶段的可得文字记录。分片、adapter、optimizer、tokenizer、虚拟环境、缓存和 PID 不随包分发。checkpoint 目录中只保留可用的配置和 Trainer 状态，实际权重须从原实验归档恢复。需要区分当前证据快照的文件和模型锁指向的历史文件。

- [环境记录](../reports/environment.md)、[观测版本表](../configs/observed_requirements.txt) 与 [基座来源](../configs/base_model_provenance.json) 提供依赖和权重校验信息。版本表是观测配置记录，含平台 Torch 版本，未提供可在任意平台直接安装的 wheel 锁。
- [历史复现命令](../commands.sh) 是已执行及失败尝试的顺序档案。机器路径替换为安全占位符，文件含重复运行段，不应整段直接运行。按阶段选段、换成本机模型与 Python 路径、指定隔离的新输出目录。源码默认会拦截覆盖已有 run 目录。
- 原训练入口使用 `datasets/frozen_v2/`。当前完整历史评测读取 `datasets/frozen_v2_complete/`。两个目录的 Train/Development/Confirmation 三份 JSONL 同字节。项目保留原始 manifest 与数据哈希。
- [模型锁](../reports/final_model_lock_20261210.json) 的路径字段有脱敏，权重哈希、评测哈希、候选集合和指标未改动。配置和报告的机器路径脱敏使用相同替换规则，见 [逐文件脱敏哈希](SNAPSHOT_REDACTIONS.json)。某些配置 JSON 的原始文件哈希因此与当前脱敏副本不同，锁继续记录原始历史值。
- 旧 `reports/SHA256SUMS_20261210.txt` 属于原完整结果快照，包含本副本未分发的文件。当前归档以根目录 `SHA256SUMS.txt` 校验。权利来源见 [第三方声明](../THIRD_PARTY_NOTICES.md)。
- [GRPO Prompt 索引](../datasets/grpo_logged_train_prompt_index.json) 将实际保存的 rollout ID 接回 Train，保留组序和用户请求。每组的真实预测、分项奖励与优势见 `runs/*/rollout_rewards.jsonl` 和 `group_advantages.jsonl`。索引覆盖可见记录。
- 两套锁定评测中的逐样本预测、各 Development checkpoint 指标及可得日志均可直接学习和复算。历史 Final Blind 已公开给本项目参与者，复现时只能将其作为已知历史测试。Full SFT 权重、早期 merged smoke 原始 trace 和部分旧 SFT/DPO 日志在当前归档不可用。

### 源码入口

按实际命令文件中的 flags 逐项阅读，到需要恢复环境时设定官方模型目录。获取同 revision 基座后，将它放在独立本地目录并对照 `configs/base_model_provenance.json` 的 SHA。参考步骤为 `build_v2_data.main` → `run_sft.cli` → `select_sft.main` → `run_dpo.main` → `select_dpo.main` → `grpo_train.main` → `evaluate_models.main`。数据审计和原始预测读取无需加载模型。
