# 核心代码学习指南

先打开 [目录与行数](FILE_INDEX.md)、[架构图](PROJECT_ARCHITECTURE_CN.md) 和 [实验表](EXPERIMENTS_CN.md)。以下行号对应仓库中的实际实现。\(B\) 是批大小，\(L\) 是 padding 后序列长度，\(H=2048\) 是 Qwen3 隐层宽度，\(V\) 是词表大小，\(G\) 是每个 GRPO 请求的生成数。只在实际有张量操作的章节给出维度。样例取自归档记录，未重新推理。

## 第一章 · 任务定义与客服工具

**作用与入口。** [`comparison_model.py:15–33`](../source/comparison_model.py#L15) 定义六工具 Schema，[`v2/tools.py:19–95`](../source/v2/tools.py#L19) 的 `validate_call → execute → render_answer` 执行本地规则，[`final_t5/evaluate.py:36–44`](../source/final_t5/evaluate.py#L36) 的 `run_call` 补充拒绝分支。入口接收明确的工具名和单字段参数，拒绝未知键、非法类型及不匹配意图。

**例与顺序。** Development `q3-development-0114` 问 `ORD490114` 的退款资格。工具输出为 `check_refund_eligibility(order_id="ORD490114")`，模拟器检索订单，按 `eligible = (status == delivered) and (days_since_delivery <= 30)` 返回资格与原因，规则模板渲染答复。见 [原始 gold](../datasets/frozen_v2_complete/development.jsonl)。

**选择和区别。** 只读、确定性执行令同一调用可重复评分。项目推理一次，评分器执行工具并渲染答复。常见 Agent 则会再把工具观察交回模型、调度多个工具或进行外部写操作。维度不适用。

**追问。** 为什么工具 JSON 合法仍可能失败？业务工具、授权参数、工具观察及最终规则答复都必须符合 gold。

## 第二章 · 训练数据构建与数据格式

**作用与入口。** [`build_comparison.py:141–260`](../source/build_comparison.py#L141) 中 `make_split → balanced_subset/audit → main` 生成历史比较数据。最终 [`build_v2_data.py:150–271`](../source/build_v2_data.py#L150) 的 `norm/entities/render/audit/main` 保留 Train，按独立编号段和模板渲染三套评测集，对 gold 执行模拟并写 JSONL 与 SHA。

**实际例。** `q3-development-0759` 中 `REF490759` 是无效引用。记录有 `scenario=invalid`、`intent=clarification`、`tool=request_clarification`、`arguments={"reason":"missing_order_id"}`，另存 `target/tool_result/final_answer/instance_id/template_family/template_text`；原文在 [Development](../datasets/frozen_v2_complete/development.jsonl)。构造顺序为场景→模板→编号→请求与 gold→模拟→审计→冻结。

**设计与公式。** `TfidfVectorizer(analyzer="char", ngram_range=(3,5))` 后计算 \(\cos(a,b)=a\cdot b/(\|a\|\|b\|)\)，阈值 0.85。原文、归一化文本、模板族、模板文本、实例和实体另外用集合交集。词面特征矩阵为唯一文本数×字符特征数；跨集比较矩阵为两组唯一文本数的乘积。这与按向量语义去重或把同一模板随机拆到不同 split 的做法有区别。评测集仍含 split 内重复行。

**追问。** 三个评测集每套 800 条为什么唯一文本只有 704？部分模板渲染后没有变化实体，重复行被记录和保留；审计比较的是跨集重叠。

## 第三章 · Tokenizer、Chat Template 和模型加载

**作用与顺序。** [`comparison_model.py:36–40,85–148`](../source/comparison_model.py#L36) 的 `model_load → qwen_prefix/qwen_answer → encode/generate → canonical_qwen` 加载本地 Qwen checkpoint 与 tokenizer，再把 system、request 和工具表交给官方 chat template，关闭 thinking。训练追加 EOS；推理为左 padding 的 prompt，切掉输入宽度部分后解码。[`run_sft.load_checkpoint`](../source/run_sft.py#L106) 恢复 adapter，并核对键集合和注入目标。

**实际例与维度。** [Train](../datasets/frozen_v2_complete/train.jsonl) 的 `cmp-augmented-2496` 目标为查询 `ORD112496`，序列目标转为 `<tool_call>{"name":"query_order","arguments":{"order_id":"ORD112496"}}</tool_call>`（实际序列在标签起止处有换行）。`input_ids/attention_mask/labels` 为 `[B,L]`。prompt/pad 为 `-100`，答案位置为实际 token ID。训练检查 prompt≤2048、答案含 EOS≤128；推理 greedy、至多 128 个新 token。

**数学与差别。** 特殊 token 和工具模板由已锁定 Qwen tokenizer 决定。因果对齐使用 `hidden[:, :-1]` 与 `labels[:, 1:]`，比整个文本都算 CE 更聚焦目标回答。T5 的兼容分支使用独立 encoder/decoder 输入。

**追问。** Qwen 推理为何使用左 padding？同批不同长度请求的右端对齐，生成后统一从 padding 后的输入宽度起切 completion。

## 第四章 · LoRA 原理与具体实现

**作用与流程。** [`lora.LoRALinear` 18–34](../source/lora.py#L18) 冻结原 Linear，A 用 Kaiming 初始化、B 从零开始。[ `comparison_model.configure` 49–82](../source/comparison_model.py#L49) 枚举目标 Linear，Qwen 最终选 28 层 Q/K/V/O 共 112 个模块，优化器只取 `requires_grad=True` 的参数。

**数学与维度。** 若 \(W\in\mathbb{R}^{d_o\times d_i}\)，则 \(A\in\mathbb{R}^{r\times d_i}\)、\(B\in\mathbb{R}^{d_o\times r}\)。前向 \(y=Wx+\frac{\alpha}{r}B\,A\,\mathrm{dropout}(x)\)。输入 `[B,L,d_i]` 经 A 成 `[B,L,r]`，再经 B 成 `[B,L,d_o]` 后与基座输出相加。B 为零保证起点增量为零。

**实际配置与选择。** [最终 selection](../adapters/lora_sft_final/selection.json) 是 rank 32、alpha 64、dropout .05、12,845,056 个可训练参数。Qwen 的 SFT/DPO 使用此自定义 wrapper，GRPO 才在内部另加 PEFT LoRA。优先选择 Development 最好的候选，rank 更大未带来更高开发集成功率。

**追问。** 为何 B 初始为零而不能让 A、B 全零？从零增量保留模型起点，非零 A 令 B 能收到首步梯度。

## 第五章 · SFT 训练流程

**作用与顺序。** [`run_sft.train` 146–208](../source/run_sft.py#L146) 构造可训练参数、B=16 的 AdamW 更新。每 epoch 固定 seed 随机打乱 → 编码 → BF16 autocast 前向 → FP32 CE → 反传与裁剪 → checkpoint 与 Development 评分。[`select_sft.main` 15–57](../source/select_sft.py#L15) 在各组的有效 checkpoint 中选最终模型。

**数学与张量。** [`completion_loss` 64–74](../source/run_sft.py#L64) 取掩码后有效的 \(M\) 个位置。trunk 输出 `[B,L,H]`，索引后 `[M,H]`，仅对有效位置投影出 `[M,V]` 与 `[M]` labels，再做 \(-\sum_{t\in M}\log p(y_t|x,y_{<t})/|M|\)。这是节省无用词表投影的实现选择，未据此宣称速度对照。

**实际输入输出。** 7,200 条合成 Train 每轮 450 步，三轮从基座重训得到 1,350 步，存下 `lora_sft_final/selection.json` 和 adapter 哈希，Development 779/800。历史对照与中间日志可得性见 [实验表](EXPERIMENTS_CN.md)。

**追问。** 450 步和 1,350 步实验如何避免混淆？五个搜索 run 均一轮，三轮 run 重新从同基座初始化，训练起点没有继承 450 步 adapter。

## 第六章 · DPO 偏好对齐

**作用与顺序。** [`run_dpo.build_pairs` 68–131](../source/run_dpo.py#L68) 生成 SFT Train rollout，按错误类型收集并以规则补齐，再经 `score_one` 验证。[`train` 134–203](../source/run_dpo.py#L134) 加载 SFT policy，深拷贝冻结 reference，按同请求打包 chosen/rejected，验证初始序列分数一致，再更新 policy A/B。

**实际输入输出。** [偏好数据](../datasets/dpo_train_preferences.jsonl) 的 `cmp-augmented-2150` 请求电话回拨。chosen 是 `refuse_request(unsupported_operation)`，rejected 是 `request_clarification(missing_order_id)`，评为 `wrong_tool`。1,600 条 Train rollout 全正确，所以 320 条 rejected 都由规则产生。训练输出 Step 40 标准 DPO 以及 0.5 辅助组 Step 20 的 metadata。

**数学与张量。** [`arrays` 21–40](../source/run_dpo.py#L21) 在 `[2B,L]` 去掉 prompt/pad，对有效 token 累加 log-prob 得到 `[2B]`，拆成每组 `[B]` 的 chosen/rejected 分数，EOS 参与。\(\Delta=(\log\pi_c-\log\pi_r)-(\log\pi_{ref,c}-\log\pi_{ref,r})\)，\(L_{DPO}=-\operatorname{mean}\log\sigma(\beta\Delta)\)。变体另加 \(\alpha L_{CE,chosen}\)。目的在固定偏好数据上比较相对概率；版本的实现没有另计算 KL 日志，也没有在线采样。

**追问。** 首步 loss 约 0.693 是否就能证明代码正确？还需要同输入对齐、EOS/mask、冻结参数、非共享存储和梯度检查。

## 第七章 · GRPO 强化学习

**作用与顺序。** [`grpo_train.py:46–70,129–281`](../source/grpo_train.py#L46) 把请求转成 prompt-only 输入，核对 step-zero 策略及禁用新 adapter 后的 reference，交给 TRL 在线采样、打分和更新。[`support_rewards.py:22–113`](../reward_functions/support_rewards.py#L22) 检查决策、工具、参数和格式，加安全奖励或惩罚。[`EntropyGRPOTrainer` 73–106](../source/grpo_train.py#L73) 扩展 log-prob/entropy 日志，TRL 保留实际 loss。

**实际例。** [已记录训练 Prompt 索引](../datasets/grpo_logged_train_prompt_index.json) 中三组的首个请求都是 `cmp-augmented-2420`（缺订单号）。在 [30 步 run 奖励记录](../runs/grpo_dpo_lr3e7_t1p2_g8_30/rollout_rewards.jsonl) 中一条正确澄清候选 decision=1、format=1、安全=1、总 reward=1.1。未记录部分的采样不能从训练步数乘 G 推算。

**数学与张量。** 奖励 reshape 为 `[P,G]`，组内 \(A_{ij}=(r_{ij}-\bar r_i)/(s_i+10^{-4})\)。展开为 `[P*G]` 广播给 completion token。TRL 根据新旧 token log-prob 构造 \(\rho=\exp(\log\pi-\log\pi_{old})\)，使用 clip surrogate 和 reference KL，log-prob 与 completion mask 同为 `[P*G,T]`。奖励的四项业务权重为 .45/.25/.25/.05，安全项 ±.10；澄清与拒绝重归一为 decision .90、format .10。对比 DPO，候选在当前策略下在线生成。

**追问。** 零方差组会发生什么？所有候选同奖，组相对优势为零；KL 项仍可产生与参考约束相关的梯度，不能把组优势为零直接写成整步不更新。

## 第八章 · 自动化评分与模型评测

**作用与顺序。** [`evaluate_models.load_model/evaluate_split`](../source/evaluate_models.py#L20) 载入锁定模型 → [`run_sft.evaluate`](../source/run_sft.py#L76) greedy → [`score_one` 47–99](../source/final_t5/evaluate.py#L47) 解析、校验并执行 → 输出每条 original/parsed prediction 和 metrics → [`bootstrap_diff` 54–64](../source/evaluate_models.py#L54) 按 ID 做配对统计。

**实际例。** [Final Blind 案例](../reports/final_blind_casebook_20261210.csv) 的 `q3-final_blind-0003` 应取消 `ORD492003`。Base 请求澄清，SFT 生成正确 `cancel_order`。评分器还有拒绝、澄清的条件分母，计算总体成功率时保留格式失败与所有任务类型。

**数学与选择。** 参数精确匹配比较带类型的键值对集合；参数 F1 = \(2|P\cap G|/(|P|+|G|)\)，宏平均按全体行求均值。配对 bootstrap 对每行两模型成功标记差 \(d_i\in\{-1,0,1\}\) 做同索引重采样，10,000 次取 2.5%/97.5% 分位。相比两个独立区间，保留同一任务的模型间相关性。当前未做模板级聚类 bootstrap，评分不是靠模型打分。

**追问。** 为什么个别候选同分不等于同输出？任务结果只有成功/失败，需另比较 raw 输出与文件哈希。本次有五个候选在 Final Blind 的整份预测文件确实一致。

## 第九章 · 实验设计、模型选择与数据隔离

**作用与顺序。** [`select_sft.main`](../source/select_sft.py#L15) → [`select_dpo.metric_key/main`](../source/select_dpo.py#L12) → [`grpo_train.run` 264–278](../source/grpo_train.py#L264) → [`evaluate_models.main` 132–154](../source/evaluate_models.py#L132)。先以 Dev 对比任务成功率等指标，然后固定候选和数据；锁定后才评测 Confirmation/Final Blind。

**实际例与准则。** SFT/DPO 候选按 `(success, tool, argument, JSON, -completion_loss)` 字典序比较，GRPO 按 `(success, JSON, -step)`。DPO→GRPO 30 步 run 在 Dev 为 785→782→770→780，故选 Step 0；最佳真实非零 Step 10 另评。锁文件标出这两种候选及数据与文件哈希。无模型张量变换。

**为什么这样做。** 单独呈现 Step 0，避免将「训练过」替换成「训练更好」。Final Blind 已评测，仅作历史复现。选择器依据 Development 数字；运行时校验候选集合与数据 manifest，权重文件还需按锁独立核验。

**追问。** 为什么 DPO 辅助组的 99% 不能写进盲测？792/800 来自 Development 的 α 0.5 Step 20，该候选盲测实际为 775/800。

## 第十章 · 失败实验与工程排查

**作用与路径。** [`audit_lora_merge.py:13–55`](../source/audit_lora_merge.py#L13) 比较合并前后的 FP32/BF16 logits、argmax 和 greedy。[`merge_custom_adapter` 30–43](../source/grpo_train.py#L30) 给出早期诊断合并方式。最终 [`run` 187–242](../source/grpo_train.py#L187) 使用嵌套 PEFT LoRA，冻结旧 A/B；[`assert_reference_initialization` 129–155](../source/grpo_train.py#L129) 检查仅新 A/B 可训练。

**实际证据与数学。** 理想实数下 \(Wx+sBAx=(W+sBA)x\)，其中 \(BA\) 和 \(W\) 均为 `[d_o,d_i]`；有限精度下计算顺序改变可能产生不同舍入。历史 16 条 greedy probe 输出一致，但全 Dev 记录中合并起点为 771/800，相比独立 DPO 782/800。正式嵌套 run 在核验提示的 logits 差为 0。早期另有 10 步运行于摘要阶段报错和一次旧 adapter 被意外解冻后前置检查拦截。可用证据、缺失日志及读取顺序见 [历史诊断](../reports/grpo_merge_diagnosis.md) 与 [实验表](EXPERIMENTS_CN.md)。

**选择与追问。** 为什么不直接提高 GRPO 步数？三个短跑中零方差组为 66.67%–75%，且所有非零 checkpoint 在 Dev 均未超过各自起点。单条初始化一致性只能证明该核验样本，不能消除全量批量解码差异。应该保留负结果和控制组。
