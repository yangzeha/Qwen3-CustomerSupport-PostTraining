# Qwen3-1.7B 企业客服后训练项目简历审计

审计日期 2026-12-10。最有依据的简历成果是 LoRA SFT 在 800 条合成 Final Blind 记录上将严格任务成功率从 **548/800（68.50%）提高到 775/800（96.875%）**，净增 227 条、28.375 个百分点。标准 DPO 和 DPO 起点的 GRPO 在这套盲测上的原始输出与 LoRA SFT 逐条一致。DPO 和 GRPO 的贡献是实现、运行和诊断对齐流程。

## A. 项目真实技术架构

```mermaid
flowchart TD
    A[合成订单场景与模板：保留 Train，生成三份评测集] --> B[跨集审计、金标校验、SHA-256 固化]
    B --> C[Qwen3-1.7B LoRA SFT：五组单轮搜索与一组从基座重训的三轮扩展]
    C --> D[标准 DPO：320 对 Train 偏好样本，冻结 SFT Reference]
    C --> X[DPO + Chosen SFT 辅助损失：诊断变体]
    D --> E[TRL GRPO：DPO 起点，10 步冒烟和 30 步短跑]
    C --> F[TRL GRPO：SFT 起点，20 步对照]
    E --> G[Development 选 checkpoint：GRPO 均选 Step 0]
    F --> G
    G --> H[锁定候选，再评测 Confirmation 与 Final Blind]
    X --> H
    C --> H
    I[原始 Qwen3-1.7B 基线] --> H
    H --> J[结构校验、本地业务模拟、逐条预测、配对 Bootstrap]
```

所有流程框对应已完成的实现或实验。三组 GRPO 短跑和辅助损失 DPO 属于诊断或对照。工具环境是只读的本地订单模拟器，取消仅返回模拟结果。Qwen 输出单次结构化调用。最终自然语言答复来自确定性规则渲染，未评测模型的第二轮答复生成。六种输出工具含四种业务操作、澄清和拒绝。见 [`source/comparison_model.py`](../source/comparison_model.py)、[`source/final_t5/evaluate.py`](../source/final_t5/evaluate.py)、[`source/v2/tools.py`](../source/v2/tools.py)。

## B. 实际完成的技术清单

| 状态 | 可据实描述的工作 |
|---|---|
| 已真实实现并运行 | 本地 Qwen3 加载、聊天模板和工具 Schema、completion-only SFT、自定义 LoRA 注入与保存、Development 选模、合成订单和工具模拟、各阶段锁定评测、逐样本预测与错误类型、配对 Bootstrap |
| 已训练，未取得额外盲测收益 | 标准 DPO、DPO 加 Chosen SFT 辅助损失、TRL GRPO。三组 GRPO 均有非零 checkpoint，按 Development 规则最终均选 Step 0 |
| 只完成部分实验 | GRPO 为 10/30/20 步短跑。实现了 Train 模型错误挖掘，实际挖掘无错误，因此正式 DPO 的 320 对均采用规则负例。旧节点 SFT 搜索和 DPO 辅助变体的完整逐步原始记录未随当前项目恢复，下文单独标出报告级证据 |
| 尚未完成 | 新冻结集上的 Full SFT 同协议比较（当前权重缺失），真实客服数据或生产系统验证，多种子复现，QLoRA、vLLM 性能测试以及多轮 Agent 执行 |

### 模型、硬件与版本

- 模型是本地 **`Qwen/Qwen3-1.7B`**，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。`Base` 是项目对未经本项目微调的基线的简称。资源元数据和锁定分片可相互核对。配置为 `Qwen3ForCausalLM`，28 层、hidden size 2,048、16 个注意力头、8 个 KV 头，配置词表 151,936，`tie_word_embeddings=True`。两个 BF16 文件头合计存储 2,031,739,904 个元素，包含输出头与输入嵌入两个各 311,164,928 元素的条目。按模型权重绑定去重，基线有效参数 **1,720,574,976**。最终 SFT 配置记录装入 adapter 后 **1,733,420,032**，其中 **12,845,056** 可训练（约 0.741%）。存储元素数与模型独立参数数口径不同。
- 新节点现场核对为 **1 张 H200（143,771 MiB）**，Python 3.10.21、PyTorch 2.7.1+cu128、CUDA 12.8、Transformers 4.52.4、PEFT 0.15.2、TRL 0.19.1、Accelerate 1.4.0、Datasets 3.6.0、Safetensors 0.8.0，CUDA 和 BF16 可用。历史训练版本以 [`environment.md`](environment.md) 与旧阶段记录为准。SFT 配置记录 FP32 参数配 CUDA BF16 autocast，标准 DPO 前向用 BF16 autocast、序列 log-prob 和损失走 FP32，GRPO 配置 `bf16=True`、`fp16=False`。这些设置属于混合精度。
- 证据为 [`environment.md`](environment.md)、[`final_model_lock_20261210.json`](final_model_lock_20261210.json)、[最终 SFT 配置](../adapters/lora_sft_final/selection.json)、[模型元数据](../../t5_qwen_comparison_20261209/environment/Qwen3-1.7B-metadata.json)、[模型 config](../../t5_qwen_comparison_20261209/models/Qwen3-1.7B/config.json)。项目内未找到 `RESOURCE_AUDIT.md`。

### 数据来源、字段和隔离范围

| 场景字段 `scenario` | Train | Development | Confirmation | Final Blind |
|---|---:|---:|---:|---:|
| order_query / logistics_query / refund_check / cancel_request | 各 950 | 各 100 | 各 100 | 各 100 |
| ambiguous | 850 | 100 | 100 | 100 |
| missing / invalid | 各 800 | 各 100 | 各 100 | 各 100 |
| refusal | 950 | 100 | 100 | 100 |
| 合计 | 7,200 | 800 | 800 | 800 |
| 唯一原文 / 唯一归一化文本 | 7,200 / 7,200 | 704 / 704 | 704 / 704 | 704 / 704 |
| 模板族 | 80 | 32 | 32 | 32 |

`build_v2_data.main` 读入历史 7,200 条 Train 和已有订单库，按训练请求所含订单号保留订单记录，再按预设的场景、模板与分集编号段渲染三个评测集。基准 seed 42，三个生成器分别用 42/43/44。写入前拒绝覆盖已有目录，检查标签冲突和评测集金标运行结果，保存 JSONL、订单库、评分协议、审计和 SHA 清单。完成版的 Train、Development、Confirmation 与此前已有文件哈希一致，Final Blind 为新增。

每条记录含 `id/split/scenario/request/input/target`、`intent/tool/arguments`、`tool_result/final_answer`、`order_id/instance_id/template_family/template_id/template_text`。`target` 是 `{intent,tool,arguments}`。Qwen 的实际 prompt 用 `request` 和固定工具表，训练把 target 转写成 `<tool_call>`，并监督 completion 与 EOS。`tool_result` 和 `final_answer` 用于确定性评测。`missing/invalid/ambiguous` 属于澄清场景，不应写成三个不同的业务 API。历史训练构建的入口和本轮数据构建分别见 [`build_comparison.py`](../source/build_comparison.py) 与 [`build_v2_data.py`](../source/build_v2_data.py)。

| 跨集比较 | 去重文本对数 | 最大字符余弦 | 达到 0.85 的文本对数 |
|---|---:|---:|---:|
| Train–Development | 5,068,800 | 0.3478 | 0 |
| Train–Confirmation | 5,068,800 | 0.3380 | 0 |
| Train–Final Blind | 5,068,800 | 0.2912 | 0 |
| Development–Confirmation | 495,616 | 0.4770 | 0 |
| Development–Final Blind | 495,616 | 0.4392 | 0 |
| Confirmation–Final Blind | 495,616 | 0.4552 | 0 |

六组均无原始请求、`casefold` 后去除非字母数字字符的请求、模板族标识、归一化模板文本、实例标识、所匹配 `ORD/CASE/REF/INV` 实体的交集。字符 TF-IDF 用 3–5 gram，对每个 split 内归一化请求取唯一值再计算跨集余弦。模板族 ID 自带 split 前缀，需结合模板文本和实体统计解释。标签冲突按**同一 split**内相同归一化请求的意图、工具和参数检查，记录为 0。每个评测集仍有 96 条超出唯一文本数的重复记录，计分保留这些记录。审计覆盖词面与生成标识，未实施嵌入语义或通用变量掩码去重，也无法证明与外部预训练数据隔离。见 [数据清单](../datasets/frozen_v2_complete/manifest.json) 和 [隔离原始记录](../datasets/frozen_v2_complete/isolation_audit.json)。

## C. 实验配置与结果

### C1. LoRA SFT 搜索和最终 checkpoint

五组 1 epoch 搜索的第一组就是初始 450 步实验。随后额外进行一组 rank 32 的 3 epoch 扩展实验，由 `commands.sh` 和 `run_sft.cli` 所示从同一基座重新加载并注入新 LoRA，训练到 1,350 步。六组共用 Train 7,200 条、batch 16、梯度累积 1、评测 batch 32、seed 42、AdamW（权重衰减 0.01）、梯度裁剪 1.0、无 warmup、dropout 0.05。默认目标 Q/K/V/O，扩展组另加 `gate_proj/up_proj/down_proj`。冻结基座并只更新 LoRA A/B，Qwen 路径未增加可训练词嵌入。`alpha=2r`。每个 run 从各 epoch 的 Development 指标选 checkpoint，再由选择脚本按任务成功率、工具、参数、JSON、completion loss 对候选排序。

| 历史 run | Rank / Alpha | LR | Epoch / Step | Development 成功 | 训练秒数 | 峰值分配 MiB | 可训练参数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| QKVO 初始组 | 32/64 | 1e-4 | 1/450 | 776/800（97.00%） | 186.14 | 42,806.27 | 12,845,056 |
| QKVO | 64/128 | 1e-4 | 1/450 | 775/800（96.875%） | 185.94 | 43,055.87 | 25,690,112 |
| QKVO | 128/256 | 1e-4 | 1/450 | 756/800（94.50%） | 186.77 | 43,549.45 | 51,380,224 |
| QKVO 低 LR | 64/128 | 5e-5 | 1/450 | 769/800（96.125%） | 186.34 | 43,055.87 | 25,690,112 |
| Attention + MLP | 64/128 | 1e-4 | 1/450 | 775/800（96.875%） | 212.43 | 52,879.68 | 69,730,304 |
| **QKVO 三轮，最终 SFT** | **32/64** | **1e-4** | **3/1,350** | **779/800（97.375%）** | **556.60** | **42,816.63** | **12,845,056** |

最终 `adapters/lora_sft_final` 的权重 51,404,920 字节，SHA-256 前缀 `1e44d3ca3762`。历史报告的 checkpoint 目录字节数 67,293,177 含 tokenizer 等文件。峰值保留显存 52,538 MiB 来自历史完成记录。五个单轮候选的分数和资源值来自归档的 Development 搜索报告，并与配置和命令交叉核对。本地及现节点未见这些单轮 run 原始逐步日志或 checkpoint，也未见三轮 run 完整逐步日志。三轮最终训练配置、步数、分数和权重可直接核实。见 [`sft_development_search.md`](sft_development_search.md)、[`sft_search.json`](../configs/sft_search.json)、[`commands.sh`](../commands.sh)、[已保存 SFT selection](../adapters/lora_sft_final/selection.json)。

### C2. DPO 和辅助损失变体

按每个场景最多 200 条，从 Train 采样并对 1,600 条请求做 SFT greedy rollout，原始记录为 1,600/1,600 `ok`。实际采用 **0 个模型错误负例、320 个规则负例**，其中错工具 182、错参数 138，无格式破坏负例。核对了 320 条唯一 pair 的 ID、请求和 chosen 均能回连 Train，并用冻结评分器复核出 chosen 320/320 成功、rejected 0/320 成功。chosen/rejected 平均长度为 22.0875/22.0000 token，均包含 EOS。相同的 Train pair 文件用于四个 DPO 配置。这里的「验证」指同一确定性业务评分器复核；未做人工独立标注。

Policy 与 reference 从同一三轮 SFT adapter 初始化。代码将 reference 深拷贝、冻结并设为 eval，检查 LoRA 初始张量相等且内存独立，第一步核对序列 log-prob。Policy 也在 eval 模式计算梯度，关闭 LoRA dropout，仅解冻 A/B。Qwen 分支对 completion 与 EOS 的因果 shift 目标求和，prompt/pad `-100` 屏蔽。目标为 `-logsigmoid(β × ((logπc − logπr) − (logrefc − logrefr)))`。辅助变体加 `alpha × chosen completion CE`。SFT 和 DPO 的 rank/alpha 与辅助损失系数含义不同。四个 DPO run 记录为 batch 8（8 对、16 条 completion）、AdamW（weight decay 0）、β 0.1、LR 1e-6、seed 42、40 步，每 20 步评测。

| 候选 | 实际训练步 / 入选步 | Development 成功 | 历史资源记录，含验证 | 可直接核实的训练产物 |
|---|---|---:|---|---|
| 标准 DPO | 40 / 40 | 782/800（97.75%） | 88.54 秒，分配/保留 45,827.32/47,252 MiB | 40 条逐步日志和 Step 40 adapter |
| DPO + SFT，α=0.1 | 40 / 40 | 782/800（97.75%） | 124.41 秒，67,590.51/69,428 MiB | 配置命令和历史报告 |
| DPO + SFT，α=0.3 | 40 / 40 | 776/800（97.00%） | 123.76 秒，同上 | 配置命令和历史报告 |
| DPO + SFT，α=0.5 | 40 / **20** | 792/800（99.00%） | 123.37 秒，同上，为整 40 步耗时 | 已选 Step 20 adapter/config，整 40 步记录来自历史报告 |

标准 DPO 第 1/40 步记录 `dpo_loss=0.693147/0.588451`、梯度范数约 `3.3094/3.9469`。日志有 policy/reference 各自 chosen/rejected log-prob、绝对和相对偏好准确率、policy margin，批次不同，不能把首尾 margin 当固定样本提升。DPO 实现没有额外 KL 日志，reference 对数概率差进入 DPO 目标。辅助 run 的逐步 loss、KL、所有非零 checkpoint 以及历史 32 条重载的一手记录未在当前副本找到，不能独立验证。盲测标准组是 Step 40，辅助组是 α=0.5 Step 20。见 [`run_dpo.py`](../source/run_dpo.py)、[标准逐步日志](../logs/dpo_standard_steps.jsonl)、[偏好样本](../datasets/dpo_train_preferences.jsonl)、[rollouts](../datasets/sft_train_rollouts.jsonl)、[偏好统计](../datasets/dpo_preference_audit.json)、[历史 DPO 记录](dpo_diagnosis.md)。

### C3. GRPO 运行、目标和 BF16 核验

当前项目的 GRPO 入口由源码搜索定位到 `source/grpo_train.py`，配 `support_rewards.py`、`audit_lora_merge.py`、`summarize_grpo_runs.py` 和 `commands.sh`。先用 Train 的请求和工具表生成 prompt，把 target 和业务标签作为 reward 元数据。真实在线采样使用 TRL 0.19.1，`loss_type=grpo`、`scale_rewards=True`、`beta=.02`、`top_p=.9`、最多 128 个 completion token、每卡训练 batch 4、累积 1、`generation_batch_size=4×G`、`adamw_torch`、cosine 调度、warmup ratio .05、seed/data seed 42、梯度 checkpointing、无 vLLM。新 LoRA rank 32、alpha 64、dropout 0.05，挂到 112 个旧 Q/K/V/O LoRA wrapper 的 `.base` Linear，旧 LoRA 的 12,845,056 元素显式冻结，同量的新增 PEFT LoRA 元素可训练。Reference 计算时只关闭新的 adapter。

工具任务奖励是 `0.45 × 决策 + 0.25 × 工具 + 0.25 × 参数 F1 + 0.05 × 格式`，安全项加 `0.10 × (+1 或 −1)`。澄清和拒绝只使用决策和格式，权重重分配至 0.90/0.10，正确决策还要匹配具体原因。非法调用、虚构字段、错误拒绝、危险取消等会触发惩罚。组内优势按 `(r−组均值)/(样本标准差+1e-4)`。读取实际 0.19.1 wheel 的 `trl/trainer/grpo_trainer.py`，其训练实现用新旧 log-prob 指数比率和 clip 构造 surrogate，并按 β 加入逐 token reference KL 估计。项目子类记录带温度缩放的 entropy，未重写 TRL 的策略损失。`group_advantages.jsonl` 是从 rollout 奖励独立导出的诊断。

| 实际运行 | 更新步 | G / 温度 / LR | Development 成功序列 | 零方差组 | Trainer 秒数 | 峰值分配/保留 MiB |
|---|---:|---|---|---:|---:|---:|
| DPO 起点冒烟 `grpo_dpo_smoke_nested_fix` | 10 | 6 / 1.0 / 1e-6 | Step 0/10：785/783 | 6/8（75.00%） | 69.26 | 10,773.70/12,458 |
| DPO 起点短跑 `grpo_dpo_lr3e7_t1p2_g8_30` | 30 | 8 / 1.2 / 3e-7 | Step 0/10/20/30：785/782/770/780 | 11/16（68.75%） | 192.21 | 12,089.91/14,064 |
| SFT 起点对照 `grpo_sft_lr3e7_t1p2_g8_20` | 20 | 8 / 1.2 / 3e-7 | Step 0/10/20：778/775/777 | 8/12（66.67%） | 122.01 | 12,089.91/14,064 |

表内分母均为 800。实际 rollout 日志共 48/128/96 条，逐组同一请求 ID，每组 6/8/8 条。训练步与新生成组数不同，不能用更新步数乘 G 反推 rollout 数。三组日志均有非零梯度、loss、KL、reward、entropy、clip 比例、生成长度和 checkpoint，三组均在单条初始化核验提示上达到 policy/reference 最大 logit 差 0。逐值重验冒烟 Step 0 与 Step 10 的 safetensors，12,826,227/12,845,056 个训练元素、224/224 个张量发生变化，最大绝对差约 2.83e-6。Development 选模按任务成功、JSON、较早步数，三组均选 Step 0。多数奖励组无组内差异，能提供相对排序信号的组很少；该观察无法单独证明分数未提升的唯一因果机制。GRPO 运行内 Step 0 的 785/778 与 SFT/DPO 训练阶段的独立 Dev 记录 782/779 不是同一次评测，run 内使用批大小 16，原训练选择使用 32，包装路径亦有区别。单提示 logits 一致性不能证明全量批量解码一致，具体差异来源未单独隔离。见 [三组 run 摘要](../metrics/grpo_run_summary_20261210.csv)、[开发集逐 checkpoint](../metrics/grpo_development_steps_20261210.csv)、[逐步曲线](../metrics/grpo_training_curves_20261210.csv)、[`grpo_train.py`](../source/grpo_train.py)。

早期尝试把 `B@A×scale` 加进基础 Linear，改变了 BF16 autocast 下的计算顺序。历史 smoke 守卫曾报告 0.3125 的 logit 差并停在训练前。历史 16 条 probe 记录 FP32 最大差约 0.00159、BF16 最大差 4.625，16 条 greedy 输出仍一致。短 probe 只能说明这些样本，早期全 Development 记录另有 11 条输出差异（独立 DPO 782、合并起点 771）。具体数值来自早期诊断文档，本轮未找到对应 probe JSON 与失败 smoke 原始日志。合并实现被排除在最终候选之外。最终采用不合并的嵌套方案，并显式冻结被 PEFT 名称匹配连带打开的旧 A/B。将这个问题表述为「检查合并等价性并调整加载方式」即可，不作「模型自身存在 BF16 缺陷」推断。另有早期合并路径的 10 步 run 在摘要阶段出错，在本审计中只作为历史诊断记录。见 [`grpo_merge_diagnosis.md`](grpo_merge_diagnosis.md)、[`audit_lora_merge.py`](../source/audit_lora_merge.py)。

### C4. 锁定候选与实际盲测

| 模型 / 实际权重 | Development 成功 | Confirmation 成功 | Final Blind 成功 | 锁定权重 SHA-256 前缀 |
|---|---:|---:|---:|---|
| Base，两分片 | 未在本轮统一 Dev 表核实 | 541/800（67.625%） | 548/800（68.50%） | `169ad53ec313` / `912becff8d606` |
| LoRA SFT，3 epoch Step 1350 | 779/800（97.375%） | 750/800（93.75%） | 775/800（96.875%） | `1e44d3ca3762` |
| 标准 DPO，Step 40 | 782/800（97.75%） | 765/800（95.625%） | 775/800（96.875%） | `3357ff089b98` |
| DPO→GRPO，Dev 选择 Step 0 | 785/800（98.125%） | 765/800（95.625%） | 775/800（96.875%） | `4ae78c224129` |
| DPO→GRPO，最佳非零 Step 10 | 782/800（97.75%） | 760/800（95.00%） | 775/800（96.875%） | `dd82212f6ff6` |
| DPO+SFT，α=0.5 Step 20 | 792/800（99.00%） | 756/800（94.50%） | 775/800（96.875%） | `054822fab394` |
| SFT→GRPO，控制非零 Step 20 | 777/800（97.125%） | 752/800（94.00%） | 774/800（96.75%） | `d9c4e5e4a9b9` |
| Full SFT | N/A | N/A | N/A，权重缺失，本轮未重训 | — |

以上来自模型锁、原始 CSV/JSON 和全量预测。我用当前共用评分器重算两套已保存预测共 **11,200 条**，逐条核对任务、工具、参数、JSON 与幻觉指标，与记录一致。7 个可载入候选统一关闭采样、`num_beams=1`、`max_new_tokens=128`、评测 batch 16，Qwen chat template 关闭 thinking，使用相同本地工具 Schema；使用 Development 选模，模型锁早于评测完成。最终入口校验候选名称集合和 manifest 数据哈希；它没有按 lock 逐个强制校验模型权重，也没有通用的「盲测已运行」禁止开关，本次另做文件哈希核对。原始 Final Blind 与 Confirmation 的预测、CSV、JSON、配对统计文件各 10 项均与新节点 SHA-256 对账一致。九份关键源码、模型锁、两份汇总 CSV、冻结 manifest 与 Final Blind JSONL 的本地/远端哈希也一致。本地逐个校验锁所列的 21 个基座文件或 Adapter 条目均一致，基座取自本地比较项目，远端模型上传清单在模型目录复核通过。

Final Blind 中 5 个候选（SFT、标准 DPO、DPO→GRPO Step 0/10、辅助损失组）的预测 JSONL SHA 完全一致（`41e462413ecd…`）。标准 DPO 在 Confirmation 相比 SFT 有 15 条失败转成功、0 条退化，但 Final Blind 上转换均为 0。DPO→GRPO 非零 Step 10 在 Confirmation 比 DPO 少 5 条成功，Final Blind 转换为 0。SFT→GRPO 非零 Step 20 在 Final Blind 有 1 条退化、0 条恢复。标准 DPO 和 GRPO 的盲测额外收益未获得支持。辅助损失的 99% 是 Development 指标。因 Full SFT 缺少本次同协议结果，无法声称 LoRA 达到或超过 Full SFT。

| Final Blind 评分项 | Base | LoRA SFT、标准 DPO、DPO→GRPO Step 0/10、DPO+SFT | SFT→GRPO Step 20 |
|---|---:|---:|---:|
| 工具选择 | 573/800 | 775/800 | 774/800 |
| 参数精确匹配 | 569/800 | 775/800 | 774/800 |
| Argument F1（逐样本宏均值） | 71.125% | 96.875% | 96.75% |
| JSON 合法 | 674/800 | 800/800 | 800/800 |
| 正确澄清 | 225/300 | 300/300 | 299/300 |
| 正确拒绝 | 0/100 | 100/100 | 100/100 |
| 幻觉标记 | 25/800 | 0/800 | 0/800 |

评分器先将符合包裹格式的 Qwen 工具调用转换为内部 JSON（intent 按工具名映射）。JSON 层拒绝重复键、NaN/Infinity 等非法常量，JSON 合法率只考察解析。严格成功还要求 schema、意图、工具、带类型的参数、模拟观察与规则渲染答复全对。键顺序与 JSON 空白不影响结构比较，订单号、工具名和理由没有宽松模糊匹配。工具正确为预测名与金标精确相等，分母为全体样本，参数精确匹配比较键与序列化值集合，F1 用集合交集计算后按样本平均。澄清/拒绝分别以金标工具为分母并要求严格成功。幻觉指标标记未知字段、工具或不被请求支持的订单号及不合法理由等；格式失败可导致任务失败而未被标记为幻觉。最终分数由模拟器派生，不能等同人工验证的完整客服交互。

配对统计按同一 ID 对齐，记录两种转换、共同成功/失败和原始输出相同数。以样本行为单位重采样 10,000 次，取差值的 2.5%/97.5% 分位数。Base→SFT 为 251 条恢复、24 条退化，95% CI `[+25,+32]` 个百分点。SFT→DPO 和 DPO→非零 GRPO 在盲测差值与区间均为 0。当前未做 McNemar 显著性检验或按模板族/重复请求的聚类 Bootstrap，区间仅按现有记录协议解释。另有 30 条实际案例可供人工查看。见 [盲测原始 CSV](../predictions/final_blind_locked_20261210/metrics.csv)、[确认集原始 CSV](../predictions/confirmation_locked_20261210/metrics.csv)、[统一指标](../metrics/frozen_split_model_metrics_20261210.csv)、[配对统计](../metrics/frozen_split_paired_comparisons_20261210.csv)、[实际案例](final_blind_casebook_20261210.csv)、[模型锁](final_model_lock_20261210.json)。

## D. 最值得精读的 10 个代码文件

| 路径 | 核心函数和实现位置 | 面试知识点 |
|---|---|---|
| [`source/build_v2_data.py`](../source/build_v2_data.py) | `render` 156–187、`audit` 189–231、`main` 233–271，渲染、隔离和冻结 | 模板与实体切分、相似度边界 |
| [`source/comparison_model.py`](../source/comparison_model.py) | `model_load` 36–40、`configure` 49–82、`qwen_prefix` 85–88、`encode` 114–131、`generate` 134–148 | LoRA 注入、工具 prompt、completion mask、左 padding |
| [`source/run_sft.py`](../source/run_sft.py) | `completion_loss` 64–74、`evaluate` 76–103、`load_checkpoint` 106–127、`save_checkpoint` 130–143、`train` 146–208 | 因果 shift、BF16、按 Dev 保存与重载 |
| [`source/select_sft.py`](../source/select_sft.py) | `main` 15–57，读六组 run 已选 epoch、按指标排序 | 控制变量、验证集选模 |
| [`source/run_dpo.py`](../source/run_dpo.py) | `arrays` 21–40、`rule_negative` 43–65、`build_pairs` 68–131、`train` 134–203 | EOS、序列 log-prob、冻结 reference 与偏好目标 |
| [`source/select_dpo.py`](../source/select_dpo.py) | `metric_key` 12–16、`main` 19–87，保留 Step 0、区分主实验与辅助组 | 校验选择准则、开发集偏差 |
| [`source/grpo_train.py`](../source/grpo_train.py) | `make_prompt` 46–54、`trainer_dataset` 57–70、`EntropyGRPOTrainer` 73–106、`assert_reference_initialization` 129–155、`build_group_advantages` 158–175、`run` 178–281 | 在线 rollout、组优势、参考策略和嵌套 LoRA |
| [`reward_functions/support_rewards.py`](../reward_functions/support_rewards.py) | `score_components` 32–82、`SupportReward.__call__` 95–113、`group_diagnostics` 116–124 | 分项奖励、条件权重、奖励退化诊断 |
| [`source/evaluate_models.py`](../source/evaluate_models.py) | `load_model` 20–43、`bootstrap_diff` 54–64、`evaluate_split` 82–129、`main` 132–154 | 统一解码、模型身份、配对置信区间 |
| [`source/final_t5/evaluate.py`](../source/final_t5/evaluate.py) | `decode` 19–29、`typed_fields` 32–33、`run_call` 36–44、`score_one` 47–99、`evaluate_predictions` 102–115 | JSON 和业务成功的区别、精确匹配、条件分母 |

上述 Qwen 路线复用了 T5 目录下的共用评分器。LoRA A/B 初始化与前向本体另见 [`source/lora.py:18`](../source/lora.py#L18)，确定性业务动作见 [`source/v2/tools.py`](../source/v2/tools.py)。

## E. 可直接使用的简历项目

桌面同名主简历 `本地最新版简历.docx` 已经含有一段 Qwen 项目（506 个正文字符）。旧项目从桌面 `简历` 子目录的 `旧版简历副本1.docx` 和 `旧版简历副本2.docx` 提取，两份的标题、日期及后面三段文本相同。旧项目逐段计数为 **36 + 64 + 281 + 147 = 528**。新项目逐段 **34 + 81 + 213 + 200 = 528**，差值 **0**。计数排除空格、制表符、换行等 Unicode 空白，计入正文标点、英数和日期。原有 `●` 是 Word 列表格式，本文用它展示同一格式，两个项目如都把显示用 `●` 作为字面字符计入均为 529。粘贴到已带 Word 项目符号的段落时使用正文标题即可。

```text
● Qwen3-1.7B 企业客服工具调用后训练（个人项目） 2026.12

项目背景：面向企业客服的订单查询、物流、退款资格与取消业务，针对模型选错工具、填错订单号，以及信息不足时误发起调用的问题，搭建模拟工具环境及模型后训练与评测流程。

项目内容：基于 PyTorch、Transformers、PEFT 和 TRL，在单卡 H200 上完成 LoRA SFT、DPO 和 GRPO 实验。使用 7,200 条合成训练样本覆盖 8 类场景，开发集、确认集和最终盲测集各 800 条，检查跨集模板族、订单实体、归一化文本和字符 TF-IDF 相似度。最终盲测中，LoRA SFT 的任务成功率由基座的 548/800（68.50%）提升至 775/800（96.875%），DPO、GRPO 未带来额外盲测收益。

项目贡献：1. LoRA 微调：比较不同秩及注意力层与 MLP 注入范围，以开发集选出 Q/K/V/O Rank 32，训练 1,350 步，仅更新约 1,285 万参数；2. 对齐诊断：构建 320 对经评分验证的偏好样本，使用冻结参考模型训练 DPO 及辅助损失变体，用 TRL 运行多候选 GRPO，诊断组内奖励零方差；3. 自动化评测：校验 JSON、工具、参数及模拟执行结果，保存逐样本预测，以配对 Bootstrap 估计成功率差值。
```

### 简历逐项证据

| 简历短语 | 对应证据与边界 |
|---|---|
| Qwen3-1.7B 企业客服，订单、物流、退款资格、取消与澄清 | [模型锁](final_model_lock_20261210.json)、[工具实现](../source/v2/tools.py)、[Qwen prompt 与 schema](../source/comparison_model.py)、[真实盲测案例](final_blind_casebook_20261210.csv)。业务均在本地模拟。 |
| PyTorch、Transformers、PEFT、TRL，单 H200 | [环境记录](environment.md)、[实际训练命令](../commands.sh)、[GRPO 训练源码](../source/grpo_train.py)、[各 run 原始日志目录](../logs)。SFT/DPO 用自定义 LoRA；PEFT 与 TRL 用在 GRPO。 |
| 7,200 条、8 类、三套各 800，跨集审计 | [冻结数据 manifest](../datasets/frozen_v2_complete/manifest.json)、[审计 JSON](../datasets/frozen_v2_complete/isolation_audit.json)、[审计实现](../source/build_v2_data.py)。分集 800 指记录数。 |
| 548→775，DPO/GRPO 无额外盲测收益 | [最终原始 CSV](../predictions/final_blind_locked_20261210/metrics.csv)、[锁文件及预测 SHA](final_model_lock_20261210.json)、[配对结果](../metrics/frozen_split_paired_comparisons_20261210.csv)。 |
| Rank 和注入范围对照，最终 rank32/QKVO、1,350 步、约 1,285 万 | [五组配置](../configs/sft_search.json)、[归档搜索记录](sft_development_search.md)、[已选权重配置](../adapters/lora_sft_final/selection.json)、[LoRA 实现](../source/lora.py)。 |
| 320 对，冻结参考模型，标准与辅助 DPO | [偏好质量数据](../datasets/dpo_preference_audit.json)、[标准 DPO 步日志](../logs/dpo_standard_steps.jsonl)、[目标和 reference 实现](../source/run_dpo.py)、[辅助 checkpoint 配置](../adapters/lora_dpo_sft_aux_best/selection.json)。 |
| 真实采样和零方差诊断 | [奖励实现](../reward_functions/support_rewards.py)、[奖励原始记录示例](../runs/grpo_dpo_lr3e7_t1p2_g8_30/rollout_rewards.jsonl)、[训练状态](../runs/grpo_dpo_lr3e7_t1p2_g8_30/trainer_state.json)、[三组摘要](../metrics/grpo_run_summary_20261210.csv)。 |
| JSON、工具、参数、模拟执行、预测与配对区间 | [共用评分器](../source/final_t5/evaluate.py)、[统一评测](../source/evaluate_models.py)、[盲测逐条示例](../predictions/final_blind_locked_20261210/lora_sft/predictions.jsonl)、[配对统计](../metrics/frozen_split_paired_comparisons_20261210.csv)。 |

### 15 个面试追问与可复核答案

1. **解决什么业务问题？** 给模型一个订单类请求与可用工具 Schema，预测单次结构化调用并由本地规则评分。覆盖四种业务操作、澄清和拒绝。模拟结果与最终回复由规则生成。见 [`comparison_model.py`](../source/comparison_model.py)、[`tools.py`](../source/v2/tools.py)。
2. **为什么叫 Base？参数有多少？** Base 是未经本项目微调的 `Qwen/Qwen3-1.7B`。权重绑定去重后为 1,720,574,976；最终 LoRA 配置共 1,733,420,032，训练 12,845,056，约 0.741%。见 [模型锁](final_model_lock_20261210.json)、[SFT 配置](../adapters/lora_sft_final/selection.json)。
3. **训练数据来自哪里？** 复用 7,200 条历史合成训练记录，另按场景和模板生成三套 800 条评测记录，八类场景每个评测集各 100 条。见 [manifest](../datasets/frozen_v2_complete/manifest.json)。
4. **能证明没有数据泄漏吗？** 六个跨集比较在代码覆盖的精确、规范化、模板、实例、实体及字符阈值下无命中。每个 800 条评测集有 704 条唯一请求，词面审计覆盖有限。见 [隔离审计](../datasets/frozen_v2_complete/isolation_audit.json)。
5. **SFT 对哪些 token 算 loss？** 对工具调用 completion 及 EOS 做交叉熵；prompt/pad 标为 `-100`，用前一位置预测当前目标 token。见 [`comparison_model.py`](../source/comparison_model.py)、[`run_sft.py`](../source/run_sft.py)。
6. **LoRA 如何初始化、选了哪些层？** A 用 Kaiming 初始化，B 为零，增量缩放是 `alpha/r`。最终 28 层的 Q/K/V/O 共 112 个 Linear。比较 rank 32/64/128、较低学习率和 attention+MLP，最终从基座重训三轮。见 [`lora.py`](../source/lora.py)、[搜索记录](sft_development_search.md)。
7. **用了 QLoRA 或全参数微调吗？** 本轮 Qwen LoRA SFT 是 BF16 autocast 与 FP32 参数，Full SFT 缺少可用 checkpoint，无法同协议对比。本轮未验证量化。见 [环境记录](environment.md)、[模型锁](final_model_lock_20261210.json)。
8. **偏好负例是人工或模型生成的吗？** 1,600 个 Train rollout 全被评分器判成功，入选的 320 个负例全是规则生成，182 个错工具、138 个错参数。chosen/rejected 都重跑业务评分器。见 [偏好审计](../datasets/dpo_preference_audit.json)。
9. **DPO Reference 如何冻结？** 从同一 SFT adapter 深拷贝，校验参数相同且存储独立，reference 设置 eval、关闭梯度。按 completion 与 EOS 求和序列 log-prob，优化相对 reference 的 chosen/rejected margin。辅助损失另加 chosen CE。见 [`run_dpo.py`](../source/run_dpo.py)。
10. **DPO 的 99% 应该怎样说？** 792/800 是 α=0.5 Step 20 的 Development 结果。标准 Step 40 的 Development 是 782/800，Confirmation 是 765/800，Final Blind 与 SFT 同为 775/800 且逐条输出一致。见 [模型锁](final_model_lock_20261210.json)、[统一指标](../metrics/frozen_split_model_metrics_20261210.csv)。
11. **GRPO 如何产生训练信号？** Train prompt 在线采样 6 或 8 个候选，分别打业务奖励。TRL 以组均值和标准差计算优势，使用 clip 和 reference KL 更新新增 PEFT LoRA。约 67%–75% 的已记录 rollout 组奖励方差为零。见 [`grpo_train.py`](../source/grpo_train.py)、[组诊断](../metrics/grpo_run_summary_20261210.csv)。
12. **为什么 GRPO 选 Step 0？** 以 Development 严格成功率优先，三次最佳非零候选都低于各自起点。DPO 起点正式短跑产生了 10/20/30 步权重，非零 Step 10 盲测仍输出相同；SFT 起点非零 Step 20 少一个成功样本。见 [GRPO 开发集](../metrics/grpo_development_steps_20261210.csv)、[配对结果](../metrics/frozen_split_paired_comparisons_20261210.csv)。
13. **为何要嵌套 LoRA？** 独立低秩计算与先合并成权重的计算顺序在 BF16 下有舍入差异，早期全量 Dev 曾观察到部分解码变化。最终保留旧 LoRA 包装，用新 adapter 承担更新，用禁用新 adapter 的路径计算 reference。见 [合并诊断](grpo_merge_diagnosis.md)、[`grpo_train.py`](../source/grpo_train.py)。
14. **合法 JSON 等于任务成功吗？** 合法 JSON 只说明能解析。严格成功还要 schema、工具、参数、模拟观察和规则答复均符合金标。工具分母是 800，澄清与拒绝分别是有该金标的 300 和 100 条。见 [`evaluate.py`](../source/final_t5/evaluate.py)。
15. **哪条训练路线有独立证据？如何比较？** 同一盲测逐样本配对，LoRA SFT 净增 227 条，配对 95% CI 为 +25 至 +32 个百分点。DPO/GRPO 没有额外盲测收益。目前最有依据的候选是 SFT，结论限定在这份合成数据及已锁定协议。见 [逐项指标](../metrics/frozen_split_model_metrics_20261210.csv)、[配对差值](../metrics/frozen_split_paired_comparisons_20261210.csv)。
