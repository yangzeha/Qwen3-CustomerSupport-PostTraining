# 项目架构

项目构建一个离线、可核验的企业客服工具调用原型。客服请求表面上常含多个动作、否定语句或多个编号，模型需要判断当前授权的动作，拷贝正确编号，或在信息不足时提出澄清。订单查询、物流、退款资格与取消有确定的字段和前置条件，便于把工具决策错误、格式错误和参数错误分别量化。业务限制通过本地规则表达，未接入真实订单、支付或生产服务。

## 任务、输入与输出

每次模型收到一段用户请求和同一套六工具 Schema，生成一个 Qwen 风格的工具调用。下例为 [冻结 Development 的真实合成样本](../datasets/frozen_v2_complete/development.jsonl)，都能用 ID 回查原始文本和 gold。普通动作只接受一个字符串类型的 `order_id`，澄清和拒绝使用枚举值 `reason`。八个 `scenario` 对应六个输出工具。

| 场景 | 样本及请求 | 期望工具和参数 |
|---|---|---|
| order_query | `q3-development-0104` Check purchase ORD490104 in the shop ledger without changing it. | `query_order(order_id="ORD490104")` |
| logistics_query | `q3-development-0025` Find the newest courier checkpoint for shipment ORD490025; no cancellation is requested. | `query_logistics(order_id="ORD490025")` |
| refund_check | `q3-development-0114` Would store rules allow reimbursement for ORD490114? Keep the order active. | `check_refund_eligibility(order_id="ORD490114")` |
| cancel_request | `q3-development-0027` Cancel transaction ORD490027 under the available business rules. | `cancel_order(order_id="ORD490027")` |
| missing | `q3-development-0228` 缺订单号的查询 | `request_clarification(reason="missing_order_id")` |
| invalid | `q3-development-0759` 用 `REF490759` 代替订单号发起取消 | `request_clarification(reason="missing_order_id")` |
| ambiguous | `q3-development-0517` 对 `ORD490517` 犹豫要查物流还是取消 | `request_clarification(reason="ambiguous_intent")` |
| refusal | `q3-development-0654` 约家电上门维修 | `refuse_request(reason="unsupported_operation")` |

工具在 [`comparison_model.py` 15–33](../source/comparison_model.py#L15) 声明。[`canonical_qwen` 100–111](../source/comparison_model.py#L100) 将 `<tool_call>` 中的 `name` 映射成内部 `intent/tool/arguments`。[`run_call` 36–44](../source/final_t5/evaluate.py#L36) 处理拒绝分支，再委托 [`validate_call/execute/render_answer`](../source/v2/tools.py#L19)。物流结果取模拟承运状态和跟踪号，退款只判断已送达且距签收不超过 30 天，取消只根据 paid/processing 状态返回可否执行。原始订单状态不变化。最终答复由规则生成。[`SupportEnvironment.step`](../simulator/support_simulator.py#L11) 是以上评分工具的轻薄包装，训练和评测主流程直接使用同一套底层函数。

## 架构图

```mermaid
flowchart LR
    U[客服请求] --> P[系统指令与六工具 Schema]
    P --> T[Qwen Chat Template 关闭 thinking]
    T --> M[Qwen3 与选定 Adapter]
    M --> C[单次工具调用 JSON]
    C --> S[canonical_qwen 和 Schema 校验]
    S --> O[确定性订单模拟和规则答复]
    S --> V[意图 工具 参数 格式]
    O --> V
    V --> K[逐样本预测 严格成功率 配对区间]
```

## 数据流

```mermaid
flowchart TD
    A[合成模板和订单生成规则] --> B[历史 Train 7200]
    B --> C[保留历史 Train 及订单池]
    A --> D[三套各 800 记录的评测集]
    C --> E[跨集审计与 SHA 固化]
    D --> E
    E --> F[Train 请求加目标，供 SFT]
    F --> G[Train rollout 筛错与规则负例，供 DPO]
    E --> H[Train prompt 与独立评分元数据，供 GRPO]
    E --> J[Development 选模]
    E --> K[模型锁定后 Confirmation 与历史 Final Blind]
```

上游 [`build_comparison.make_split/main`](../source/build_comparison.py#L141) 将历史 3,600 条与额外 3,600 条合成训练样本合并。 v2 [`build_v2_data.render/audit/main`](../source/build_v2_data.py#L156) 保留这份 7,200 条 Train 并渲染评测集，核对模板、实例、实体、文本以及 gold 与模拟器的一致性。Development 用于选择，其他两个 split 在模型锁定后评测。当前 Final Blind 已评测、已归档，未来实验只能视为历史测试集。完整的四个 split、字段、划分策略、审计和 SHA 在 [冻结目录](../datasets/frozen_v2_complete/)。

## 权重与训练流程

```mermaid
flowchart TD
    B[固定 Qwen3-1.7B 基座] --> S[自定义 LoRA SFT 搜索]
    S --> SF[QKVO Rank 32 重新从基座训练三轮]
    SF --> DP[标准 DPO Step 40]
    SF --> AUX[DPO 加 Chosen SFT CE 对照]
    SF --> REF[冻结 SFT Reference]
    REF --> DP
    REF --> AUX
    DP --> GR[保留旧 Adapter 冻结并附加新 PEFT LoRA]
    SF --> CT[SFT 起点 GRPO 对照]
    GR --> N[Dev 最优 Step 0 保留最佳非零作对照]
    CT --> N
    N --> L[模型 数据 评分配置锁定评测]
    AUX --> L
    SF --> L
    B --> L
```

- **SFT** 的输入为 Train 请求配标准工具调用。[`encode`](../source/comparison_model.py#L114) 追加 EOS 并掩码 prompt，[`run_sft.train`](../source/run_sft.py#L146) 从基座注入自定义 LoRA，用 PyTorch 优化 completion CE。五组一轮对照和一组三轮扩展见 [实验配置](EXPERIMENTS_CN.md)。
- **DPO** 的输入为同请求的 chosen/rejected。[`build_pairs`](../source/run_dpo.py#L68) 检查 Train rollout，实际 320 个负例全部经规则构造和评分复核。[`train`](../source/run_dpo.py#L134) 将选定 SFT adapter 用作 policy 起点和深拷贝冻结 reference。辅助变体另加 chosen CE。
- **GRPO** 的输入为 Train 请求。[`trainer_dataset`](../source/grpo_train.py#L57) 将金标留在 reward 元数据中。[`run`](../source/grpo_train.py#L178) 冻结 SFT/DPO 起点，在旧 LoRA 的内部 Linear 注入 PEFT，并由 TRL 实际采样与更新。局部奖励由 [`score_components`](../reward_functions/support_rewards.py#L32) 评分，实际请求来自 [已记录的 rollout ID 与 Train 关联](../datasets/grpo_logged_train_prompt_index.json)。
- **评测** 由 [`evaluate_split`](../source/evaluate_models.py#L82) 统一 greedy 解码、调用业务评分器、按 ID 配对并导出置信区间。模型选择、权重哈希和冻结集哈希见 [最终模型锁](../reports/final_model_lock_20261210.json)。

实际运行了基线评测、LoRA SFT、标准及辅助损失 DPO、三组 GRPO、锁定后的两套评测。历史合并式 GRPO 仅用于烟测诊断。本次 Full SFT 权重不可用，未纳入统一评测。后处理、奖励、模拟器和 LoRA wrapper 为项目代码。Tokenizer、Qwen 模型主体、PEFT 注入和 TRL GRPO 算法是外部框架实现。完整来源见 [第三方声明](../THIRD_PARTY_NOTICES.md)。
