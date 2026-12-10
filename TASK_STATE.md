# TASK_STATE

## 当前路线

继续使用现有 Qwen3-1.7B 客服工具调用工程与 H200。T5-base 历史实验保留；本轮不重训 Base、Full SFT、T5 或 0.6B，不使用 SimPO。

## 节点切换续跑

- 用户提供新 SSH 端口后，旧端口不再重试。新容器没有旧 `/path/to/experiments` 工作树或模型缓存，因此从本机已有 D 盘资源恢复到相同的项目相对路径。
- 新容器中 H200 显存143,771MiB，Python3.10.21，既有 `graphcl` 环境提供PyTorch2.7.1+cu128且CUDA可用。仅在项目新建 `.grpo-venv` 并安装本地Linux wheelhouse中的固定版本；没有修改共享 `graphcl` 或系统Python。
- 本机完整项目（约0.22GiB）与wheelhouse（约58MB）已上传。Qwen3-1.7B本机模型（约3.81GiB）正通过SFTP上传到新项目 `models/Qwen3-1.7B`；完成后用随模型保存的 `UPLOAD.SHA256SUMS.txt` 校验两片权重与tokenizer。

## 已完成

- 新建独立远端项目目录 /path/to/Qwen3-CustomerSupport-PostTraining/。
- 建立隔离 .grpo-venv；未改系统 Python 或既有 .qwen-venv。依赖导入确认：PyTorch 2.7.1+cu128、Transformers 4.52.4、TRL 0.19.1、PEFT 0.15.2、Accelerate 1.4.0、Datasets 3.6.0、PyArrow 19.0.1。
- 保留历史 LoRA SFT、历史 DPO、历史 Full SFT checkpoint 的新目录副本；原路径没有覆盖。基座继续引用旧缓存，不复制进项目。
- 固定历史 Train 7,200 条，构建新的 Development、Confirmation、Final Blind，各 800 条；每个新集八类各100条。所有数据均为合成数据。
- 数据集 SHA-256 已核验；跨集精确、归一化、模板族、模板文本、实例、实体和字符 TF-IDF(3–5 gram, cosine >=0.85) 审计无重叠标记。此方法不等价于语义模型审计。
- 五组 LoRA SFT 开发集搜索已完成：qkvo rank 32/64/128，qkvo rank64低学习率，attention+MLP rank64；各组1 epoch、7200条、450步，按顺序运行。
- 第一组 qkvo rank32、alpha64、lr1e-4 已完成：Development 776/800=97.0%，450步，186.14秒，峰值分配42.8 GiB、峰值保留51.3 GiB（代码日志原单位MiB）。
- 扩展 qkvo rank32、alpha64、lr1e-4 的3 epoch训练已完成：1350步，训练用时556.60秒，峰值分配42,816.63 MiB、峰值保留52,538 MiB；Development 779/800=97.375%，工具正确782/800，参数Exact 779/800，JSON 800/800，clarification 279/300。该checkpoint作为当前 LoRA SFT。
- 其余四个 SFT 候选：qkvo-r64/lr1e-4成功率96.875%；qkvo-r128/lr1e-4为94.5%；qkvo-r64/lr5e-5为96.125%；attention+FFN-r64/lr1e-4为96.875%。最终按冻结的 Development 规则选择 qkvo-r32 三轮模型，adapter SHA-256 `1e44d3ca376233f4ae0f0c7d98ad76709448f0e38475cf03b5ce43e5a9aa99219`。
- CPU reward 单元测试在 `PYTHONPATH=source` 下通过4项；首次因未设置源码路径失败，完整错误保留在交互记录中。
- 标准 DPO 与 alpha=0.1/0.3/0.5 三个 SFT 辅助变体均完成40步，使用同一320对偏好数据，随机种子42，模型选择只看Development。标准DPO选中Step40：782/800=97.75%，tool 799/800，args exact 783/800，JSON 800/800，clarification 283/300；训练88.54秒、峰值分配45,827MiB、仅12,845,056个LoRA参数可训练。标准DPO adapter SHA-256 `3357ff089b983445e7bbde7d83170207eeea5655060309c5b732d607f3a4a082`。
- DPO+SFT辅助候选中alpha=0.5、Step20由Development规则选中：792/800=99.0%，tool 795/800，args exact 792/800，clarification 292/300，未见JSON错误及hallucination。它独立保留为诊断变体，不冒充标准DPO。alpha=0.1/0.3/0.5运行训练成本分别约124.41/123.76/123.37秒，峰值分配约67,591MiB。所有辅损变体保留真实40步记录。
- 标准DPO checkpoint在Development前32条请求上完成两次独立加载，raw与解析后贪心输出完全一致。Reward CPU测试新增参数错误单调性后共5项通过。
- GRPO 合并式诊断运行完成10步，保留 Trainer state、奖励记录、adapter 和预测；因 summary 阶段旧回调列表引用报错，目录未生成最终 summary。该错误已修正。
- 合并式GRPO step0 Development为771/800，而同一标准DPO为782/800；16条抽样测试虽贪心一致，但全Development仍有11条输出差异。合并路径因此不用于正式GRPO。该短跑12个奖励组中11组零方差，后期梯度趋近0，也不用于模型选择。
- GRPO不合并的嵌套适配器方案首次烟测在训练前发现PEFT的名称规则也将旧自定义DPO LoRA标记为可训练；安全检查拦截了这项不符合要求的状态，未更新参数。代码已在Trainer构建优化器前明确冻结旧DPO 12,845,056参数，保留新PEFT LoRA可训练。源代码在本地Python3.10完成compileall；下一步等待新节点模型传完后，以6 generations、temperature=1.0在新目录重跑，正式GRPO尚未开始。

## 数据隔离边界

- 新 Development 可用于调参和模型选择。
- 新 Confirmation 仅在开发集选择完成后做一次候选确认，不用于继续选参。
- 新 Final Blind 在所有模型和运行配置锁定前不运行模型预测。
- DPO/GRPO 训练样本只来自 Train。GRPO Prompt 不含目标答案；奖励用 Train 元数据。
- 旧 Confirmation/Final Blind/历史 Holdout 全部已用过，本轮不再作为独立确认集或盲测。

## 下一步

1. 检查DPO→GRPO烟测的初始化一致性、reward方差、KL、loss和Development指标；若训练稳定，运行50步正式DPO→GRPO，并运行20步SFT→GRPO控制组。
2. 在Development锁定标准DPO、DPO辅助变体及GRPO模型后，写模型锁文件；再仅用新Confirmation做一次确认，不能据此调参。
3. 仅在模型和命令锁定后评测新Final Blind一次。
4. 导出统一CSV、逐样本预测、置信区间、资源指标、失败案例、源码阅读指南和结果ZIP。

## 失败路线与限制

- 本轮不依赖远端外网；依赖来自已审核的本地 Linux wheelhouse。
- 尚未验证 TRL GRPO 前向/反向；版本虽已成功导入，仍需真实烟测。
- Final Blind 目前仅由数据生成器做金标准自评分和隔离检查，尚未读作模型评测集。

## 2026-12-10 新节点恢复

- 用户提供的新 SSH 端口已连通；旧端口不再尝试。远端新目录与本机工作副本保持相同相对路径。
- Qwen3-1.7B 本地副本已上传。远端 `UPLOAD.SHA256SUMS.txt` 校验全部通过：两片 safetensors 权重、权重索引、config、generation config、tokenizer、vocab、merges、LICENSE 和 README。
- 远端已有独立 `.grpo-venv`，模型、Train/Development 数据、DPO adapter 均存在。正式计算仅使用单张 H200。
- 已在远端后台启动全新隔离的 `grpo_dpo_smoke_nested_fix`：10 steps、6 generations、temperature 1.0、beta 0.02、lr 1e-6、rank 32；完整输出写入 `logs/grpo_dpo_smoke_nested_fix.log`，checkpoint/predictions 位于各自独立目录。此 run 尚待完成和核验，未计作成功训练。
- `source/grpo_train.py --help` 成功显示实际 CLI；帮助进程已退出，没有占用 GPU。
- 下一步：读取初始化核验、分组奖励方差、训练步数/梯度、step10 Development 指标。仅在烟测通过且存在非零有效更新后，才启动独立正式短跑。

## 2026-12-10 后续 GRPO 实验进度（覆盖前文“待跑”状态）

- 新节点模型上传完成，随模型 SHA 清单全部通过。项目局部 `.grpo-venv` 和 H200 训练均可用；没有连接旧端口或安装系统级依赖。
- `grpo_dpo_smoke_nested_fix` 已完成：TRL GRPO 10步，6 generations，temp1.0，lr1e-6，beta0.02。DPO policy/reference 检查样本的最大 logit 差为0；新 LoRA 12,845,056个可训练参数，旧 DPO LoRA 同量冻结。逐值对比 12,826,227 元素变化，224个目标张量均变化。Development 785/800→783/800，最佳为step0；8组中6组奖励零方差。完整结果在远端及本地 `runs/grpo_dpo_smoke_nested_fix`。
- `grpo_dpo_lr3e7_t1p2_g8_30` 已完成：DPO起点30步，8 generations，temp1.2，lr3e-7，beta0.02。Development task success step0/10/20/30为785/782/770/780；按预定Development指标选中step0，最佳非零step10为782/800。奖励零方差11/16组；Trainer runtime192.21秒，峰值分配12,089.9MiB、保留14,064MiB。
- `grpo_sft_lr3e7_t1p2_g8_20` 控制组已完成：LoRA SFT起点20步，其他采样/优化设置相同。Development step0/10/20为778/775/777，选中step0，最佳非零step20。奖励零方差8/12组；Trainer runtime122.01秒，峰值分配12,089.9MiB、保留14,064MiB。
- GRPO奖励组方差不足且Development近饱和；三次run都未超过step0，30步DPO起点配置step20出现退化。所有非零checkpoint、Trainer状态、Reward、日志、逐样本Development预测已下载到本地；CSV及 `reports/grpo_diagnostics_20261210.md` 已生成。此结果不宣称GRPO改善。
- 使用 `source/build_v2_data.py` 从冻结Train和订单数据库生成 `datasets/frozen_v2_complete`：Train7200、Development800、Confirmation800、Final Blind800。新目录Train/Dev/Confirmation哈希和已有训练/选择输入一致；六个跨集检查精确/归一化/模板族/模板/实例/实体/char-TFIDF(3-5gram, cosine>=0.85)全部0，label conflict 0。全合成数据，字符代理不是语义模型。
- `reports/final_model_lock_20261210.json` 已锁定本轮模型路径、权重 SHA、数据 SHA、评测代码 SHA。最终盲测尚未读取。当前后台只运行冻结候选的 Confirmation 评测，输出到 `predictions/confirmation_locked_20261210`；完成后不根据 Confirmation 改配置。
- Full SFT权重在新节点项目目录与本地 Qwen 对照产物中均未找到。遵循“不重训 Full SFT”，因此无法纳入本轮同协议确认/盲测；只保留历史指标，报告中明确标不可比/未评测。
- `source/evaluate_models.py` 做了报告适配：Full SFT参数可选；增加显式 best-nonzero GRPO checkpoint 评测标签；最终盲测锁文件按实际模型列表校验。该改动不修改训练或评分器；本地 `py_compile` 通过并已上传远端。

## 当前待办

1. 等待一次性 Confirmation 评测结束，读取 CSV/逐样本输出并下载。
2. 不因 Confirmation 改模型。按已锁定 SHA 使用 Final Blind 运行一次评测，保存 paired bootstrap 和逐样本预测。
3. 汇总四组可运行主模型与 GRPO非零/aux控制的指标；Full SFT列标 `N/A（权重缺失）`，不能回填历史成绩。
4. 生成最终中文报告、面试指南、SHA manifest、代码差异和结果压缩包。

## Frozen confirmation completed

- Seven available candidates completed one locked 800-row Confirmation pass; no Full SFT checkpoint was supplied, so it was skipped and remains N/A.
- Task success: Base 541/800; LoRA SFT 750/800; standard DPO 765/800; selected DPO+GRPO step0 765/800; best trained nonzero DPO+GRPO step10 760/800; DPO+SFT auxiliary 756/800; best nonzero SFT+GRPO step20 752/800.
- DPO vs LoRA SFT: 15 fail→success, 0 success→fail, paired bootstrap +1.875 percentage points, 95% CI [+1.00,+2.875] pp. Selected DPO+GRPO step0 raw outputs were identical to DPO for all 800 Confirmation requests. Nonzero GRPO step10 had 0 recoveries and 5 regressions relative to DPO.
- Full raw metrics, predictions, pairwise bootstrap, and evaluator logs are local at `predictions/confirmation_locked_20261210/` and `logs/eval_confirmation_locked_20261210.log`.
- No model/config/data changes were made based on Confirmation. The single final blind pass is currently running in `predictions/final_blind_locked_20261210/` with the existing lock file.

## 2026-12-10 completion update (supersedes the pending state above)

- Confirmation and Final Blind are both complete. The 800-row Final Blind was evaluated once after the model/data/code lock; it was not used for checkpoint selection or tuning. `reports/final_model_lock_20261210.json` now records both evaluation completion flags and metric/prediction hashes.
- Final Blind: Base 548/800 (68.50%); LoRA SFT 775/800 (96.875%); DPO 775/800; Development-selected DPO→GRPO step 0 775/800; best nonzero DPO→GRPO step 10 775/800; DPO+SFT auxiliary 775/800; best nonzero SFT→GRPO step 20 774/800. Full SFT is N/A because its checkpoint was unavailable and was not retrained.
- SFT/DPO/selected DPO→GRPO/nonzero DPO→GRPO/aux predictions are byte-identical across all 800 Final Blind prompts. SFT→GRPO recovers 0 and regresses 1. Base→SFT recovers 251 and regresses 24; paired bootstrap difference +28.375 percentage points, 95% CI [+25,+32] pp.
- GRPO training runs, checkpoints, optimizer state, reward rollouts, development predictions and logs are preserved under `runs/`, `predictions/`, and `logs/`. All three GRPO runs selected step 0 by Development; nonzero checkpoints are retained and reported as diagnostics, not as improvements.
- Final docs added: `reports/reproduction_report_20261210.md`, `reports/grpo_diagnostics_20261210.md`, `CORE_CODE_GUIDE_20261210.md`, and `INTERVIEW_GUIDE_20261210.md`. The blind casebook is `reports/final_blind_casebook_20261210.csv` (30 real examples); observed categories with zero cases remain zero.
- Full SFT remains unavailable. Quantization, vLLM performance benchmarking, and production/customer-data evaluation were not performed. The base Qwen checkpoint is not bundled in the local result package; its remote path and per-file SHA-256 are recorded in the lock file.
- Final packaging is complete: `reports/SHA256SUMS_20261210.txt` lists SHA-256 hashes for 387 packaged files; `D:\PostTrainingWorkspace\qwen3_customer_support_posttraining_v2_results.zip` contains those assets plus the manifest (388 archive entries, about 1.22 GB). The 3.8 GB base model is deliberately excluded; its remote path and per-file hashes remain in `reports/final_model_lock_20261210.json`.
- No further GPU training or Final Blind evaluation is planned. The current final blind result is frozen; do not use it for new checkpoint selection.
