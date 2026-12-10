# V2 TASK_STATE

更新于 2026-12-08（Asia/Shanghai）。

## 数据与模型

- V2 使用已有 T5-base 预训练权重，在本地模拟订单库上评测客服工具调用。冻结的完整数据含 2,000 条训练、300 条验证、400 条测试和 200 条挑战样本。`data_v2/manifest.json` 记录文件 SHA-256、模板划分与重复检查。
- Windows 本地模型目录是 `D:\LISRec_seed42\data\models\google-t5-t5-base`。实测 `model.safetensors` 的 SHA-256 是 `a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4`，与项目原 `model_manifest.json` 一致。

## H200 实际训练记录

- `v2/runs/sft_lora_r16_seed20261207` 完成 250 步。验证 JSON 合法率为 0%，该版本冻结了花括号所需的新增嵌入行。
- `v2/runs/sft_lora_r16_jsonrows_seed20261208` 在启动前被错误的词表大小断言拦截。T5 嵌入矩阵有 32,128 行，实际 tokenizer 长度为 32,100，新增词元放在现有填充行中。
- `v2/runs/sft_lora_r16_jsonrows_v2_seed20261208` 在 H200 完成 375 步。训练时长 60.988 秒，峰值分配显存 3,021.5 MiB，最佳验证任务成功 270/300，JSON 合法 300/300。训练日志与 checkpoint 位于远端项目目录 `/path/to/experiments/t5-ticket-lora-repro-20261204`。
- 早期评测脚本跳过了 tokenizer 扩展，导致测试集与挑战集 SFT 的 JSON 合法率均为 0%。上传正确入口后，验证集重载恢复到任务成功 270/300、JSON 合法 300/300。代码复核还发现高级索引的 `.copy_()` 未写回嵌入矩阵。本机已改用 `index_copy_()`，8 个单元测试通过，真实 T5 已验证两行嵌入精确保存和加载。
- SSH 会话被重置，随后 SCP 与 SSH 限时连接超时。修正后的 H200 最终评测和 checkpoint 回传等待节点恢复。已建立远端续跑脚本 `run_eval_jsonrows_20261208.sh`，它先逐条比对验证预测，再进行测试与挑战集评测。

## 本机 CPU 对照实验

- 本机使用 Python 3.10.4、PyTorch 1.13.1+cpu、Transformers 4.46.3、Safetensors 0.8.0。第一轮遇到旧 PyTorch 的 CUDA autocast 初始化报错，日志保存在 `D:\PostTrainingWorkspace\cpu_recovery_20261208`。修正后 CPU 使用 FP32。
- 实验目录是 `D:\PostTrainingWorkspace\cpu_sft_20261208`。使用 seed 20261208，每个训练模板固定抽取 4 条，共 120 条。每个验证模板抽 3 条，共 54 条。测试、挑战和订单库文件逐字节复用冻结版本。
- `python -m v2.run_cpu_fallback` 依次运行 SFT、checkpoint 重载验证、三组正式评测和报告。运行状态写入 `status.json`，每阶段命令记录在 `commands.jsonl`。正式成绩以完成后生成的 `reports/metrics.csv` 为准。
- CPU 已完成 180 步训练，耗时 557.092 秒。第 2 轮验证任务成功 21/54，按这个指标保存最佳 checkpoint。独立进程重载后，54/54 条验证记录逐条一致，核对结果见 `logs/checkpoint_reload.json`。
- CPU 统一评测与打包已完成。测试集任务成功数为规则 340/400、基座 0/400、SFT 148/400。挑战集为规则 120/200、基座 0/200、SFT 40/200。SFT 的 JSON 合法率在两套数据上均为 99%。
- 结果落在 `D:\PostTrainingWorkspace\cpu_sft_20261208`，归档为 `D:\PostTrainingWorkspace\enterprise-support-agent-results-20261208.zip`。工作区报告位于 [reports/cpu_sft_20261208](reports/cpu_sft_20261208/reproduction_report.md)，学习包为 [learning-source.zip](learning-source.zip)。归档包含模型小权重、逐样本预测、训练日志、30 个案例与 SHA-256 清单。

## H200 恢复与 DPO

- SSH 已恢复。修正嵌入写回后，375 步 SFT 的完整验证集重载与内存评测 300/300 逐条相同。H200 SFT 测试集成功 361/400，挑战集成功 158/200。两组 JSON 合法率均为 100%。
- `v2/dpo_study_20261208` 两组 DPO 各完成 480 对、120 步。两组从同一冻结 SFT 参考初始化，训练仅更新 LoRA，冻结两个花括号嵌入行。原测试及挑战集继续使用原文件，另冻结 120 条合成 Holdout 任务。
- H200 五组评测和 D 盘校验已完成。Test、Challenge、Holdout 的成功数分别为 SFT 361/400、158/200、108/120，Broad DPO 279/400、125/200、80/120，Targeted DPO 229/400、91/200、66/120。两组 DPO 重载前后，各自的 300 条验证记录逐条一致。
- 实际训练的两组拒绝样本全是规则构造。Targeted 依据验证集错误频次调整三类负例比例，没有采纳训练集 SFT 预测文本。已校验两组训练 prompt 均来自同一批 Train 请求，和 Validation、Test、Challenge、Holdout 均无重合。
- 归档为 `D:\PostTrainingWorkspace\dpo_study_20261208_results.zip`，包含 3 份 Adapter、960 对偏好、3,600 条逐模型预测和完整训练日志。工作区 [复现报告](reports/dpo_study_20261208/reproduction_report.md) 和 [核心代码阅读指南](reports/dpo_study_20261208/CORE_CODE_GUIDE.md) 已同步。

## H200 退化诊断和修复

- H200 上完成 11 组主实验、43 个验证 checkpoint，以及早停同预算 SFT 对照。策略 Step 0 和 SFT 的 300 条验证预测完全一致。对三个历史 checkpoint 的独立显式 decoder 右移和 float64 计分检查，逐对 DPO Loss 最大绝对差为 9.68e-8。
- 原学习率 5e-5 跑至 120 步重现了 Broad 验证 76.00%、Targeted 验证 63.00%。固定 36 对验证诊断面板里，Broad 有 34 对、Targeted 有 32 对出现 Chosen/Rejected 的 log P 同降且相对偏好差增大。
- 保守选择为 A、1e-6、Beta 0.3、10 步。原 Test/Challenge/Holdout 和新增测试分别为 361/400、158/200、108/120、120/120，和原 SFT 及同预算继续 SFT 相同。仅按验证挑出的早停是原 Targeted 第 10 步，验证 280/300，Challenge 145/200，仍低于 SFT。
- 数据 D 的 480 次 greedy 训练生成全部正确。固定种子的采样得到 335 个真实失败负例，其中 334 个为格式或字段错误、1 个为参数错误。所有训练数据方案均使用 Train 请求。
- 主结果和早停分支已下载并核对 H200 的 SHA-256。完整交付目录为 `D:\PostTrainingWorkspace\dpo_repair_study_20261208_v2`，结果 ZIP 为 `D:\PostTrainingWorkspace\dpo_repair_study_results.zip`。
