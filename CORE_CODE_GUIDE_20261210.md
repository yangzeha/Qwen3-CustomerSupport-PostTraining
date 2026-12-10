# Qwen3 客服后训练：核心代码阅读指南

本文对应 `source/` 与 `reward_functions/` 中当前实际运行的实现。行号按 2026-12-10 同步到本地的文件计算；改动代码后请重新生成行号。

## 一、代码入口与运行链路

```text
source/build_v2_data.py
    └─ 生成/审计 Train、Development、Confirmation、Final Blind
source/comparison_model.py
    ├─ 加载本地 Qwen3、固定客服工具和 chat-template prompt
    ├─ 编码训练样本、生成结构化工具调用
    └─ 安装 LoRA 模块
source/run_sft.py
    └─ LoRA SFT：completion loss → Dev 选 checkpoint
source/run_dpo.py
    ├─ Train 请求 rollout 挖掘错误，配规则负例
    └─ 标准 DPO 或 DPO + SFT auxiliary loss
source/select_dpo.py
    └─ 只依据 Development 选择 DPO checkpoint
source/grpo_train.py + reward_functions/support_rewards.py
    └─ Train prompt → 多候选采样 → 模拟任务 reward → TRL GRPO
source/evaluate_models.py + source/final_t5/evaluate.py
    └─ 固定解码 → 本地业务规则评分 → paired bootstrap
```

Final Blind 与 Confirmation 的模型列表、模型权重及数据哈希保存在 `reports/final_model_lock_20261210.json`。这两个 split 的结果是锁定后的报告结果，未用于 GRPO 训练或 checkpoint 选择。

## 二、文件规模与精读范围

### 核心完整文件实际行数

| 文件 | 实际行数 | 主要职责 |
|---|---:|---|
| `source/build_v2_data.py` | 273 | split 生成、内容固化和跨集隔离审计 |
| `source/comparison_model.py` | 150 | Qwen 加载、LoRA 注入、prompt/target 编码和生成 |
| `source/lora.py` | 77 | 独立 LoRA Linear、保存与加载 |
| `source/run_sft.py` | 260 | 监督训练、验证、checkpoint 保存/恢复 |
| `source/run_dpo.py` | 240 | Train-only 偏好对、序列 log-prob 和 DPO 优化 |
| `source/select_dpo.py` | 91 | Development checkpoint 选择 |
| `source/grpo_train.py` | 306 | TRL GRPO、参考策略核验、rollout 和保存 |
| `reward_functions/support_rewards.py` | 124 | 工具任务 reward 和组内方差诊断 |
| `source/evaluate_models.py` | 162 | 模型统一加载、分集评测、配对 bootstrap |
| `source/final_t5/evaluate.py` | 115 | 共用业务评分器与本地工具模拟 |

上述完整文件合计 **1,798 行**。其中与本轮 Qwen 路径无关的 T5 兼容分支仍在共用模块中，因此这不是 1,798 行都必须逐字背诵。

### 一天内的最短精读路线

建议先精读以下实际代码区间，共 **758 行**（按包含边界的物理行计数；注释/空行照计）：

| 顺序 | 文件与行 | 行数 | 需要掌握的内容 |
|---:|---|---:|---|
| 1 | `source/comparison_model.py:49-82,85-111,114-148` | 96 | Q/K/V/O LoRA 目标、工具 prompt、答案编码、EOS、response-only label mask、greedy generation |
| 2 | `source/run_sft.py:64-74,76-103,106-127,146-208` | 124 | causal LM completion loss、评测输出、adapter 恢复、训练循环和 Dev 选模 |
| 3 | `source/run_dpo.py:21-40,68-131,134-203` | 154 | Qwen causal shift 与 EOS log-prob 求和、偏好对来源、标准 DPO 目标、冻结 reference、梯度与 checkpoint |
| 4 | `source/grpo_train.py:46-70,73-106,109-175,178-281` | 230 | prompt-only 数据、TRL trainer、reference 等价校验、奖励组优势、GRPO 训练和 Dev 选择 |
| 5 | `reward_functions/support_rewards.py:22-82,85-124` | 101 | 决策/工具/参数/格式/安全奖励及零方差组统计 |
| 6 | `source/final_t5/evaluate.py:47-99` | 53 | 任务成功定义、字段精确匹配、拒绝/澄清、幻觉识别 |

758 行是建议的完整精读范围，不是项目总行数；函数细节以表中起止行及源码为准。

## 三、模块、关键函数和调用关系

### 1. 数据构建与隔离

- `source/build_v2_data.py:156-187 render`：将预先定义的场景、模板、订单状态实例渲染成请求和结构化目标。
- `source/build_v2_data.py:189-231 audit`：计算各 split 精确、规范化、模板/实体和字符 n-gram 相似检查，并输出审计结果。
- `source/build_v2_data.py:233-271 main`：复用冻结历史 Train/Development/Confirmation，生成缺失的 Final Blind，写 manifest 与哈希。
- 数据全为脚本生成的合成客服任务；字符 n-gram 审计不能证明不存在语义重复。

### 2. 模型输入与 LoRA

- `source/comparison_model.py:36-40 model_load`：仅从本地 tokenizer/config/权重加载；没有在线回退。
- `source/comparison_model.py:49-82 configure`：冻结模型后按 `scope` 选择 attention（可选 MLP）Linear 并挂接 LoRA。
- `source/comparison_model.py:85-88 qwen_prefix`：用系统消息、用户请求和固定工具 schema 构造 Qwen chat-template 输入，关闭 thinking。
- `source/comparison_model.py:114-131 encode`：目标答案末尾追加 EOS，prompt 对应的 causal labels 设为 `-100`，只对答案 token 计算训练损失；超长样本直接报错。
- `source/lora.py:18-34 LoRALinear`：冻结 base Linear，计算 `base(x) + B(A(dropout(x))) * alpha/rank`；B 零初始化。
- `source/lora.py:37-49 install_lora`：T5 独立实现使用 q/v；本轮 Qwen 实际使用 `comparison_model.configure` 中 `q_proj/k_proj/v_proj/o_proj`。
- `source/run_sft.py:146-208 train`：AdamW、BF16 autocast、梯度裁剪、每 epoch 验证，按 Development 的任务成功率和 token loss 保存最佳 checkpoint。
- `source/run_sft.py:106-127 load_checkpoint`、`:130-143 save_checkpoint`：校验 LoRA 键集合/目标模块，持久化 adapter、tokenizer 与选择配置。

### 3. DPO

- `source/run_dpo.py:21-40 arrays`：Qwen causal LM 的 label 从位置 1 开始与前一位置 hidden state 对齐；`-100` 忽略；按有效 token gather log probability 并对每条序列求和，EOS 由编码目标包含。
- `source/run_dpo.py:68-131 build_pairs`：只接受 `split=train` 的请求；先用当前 SFT 生成错误，再以规则负例补齐；评分器必须确认 chosen 成功且 rejected 失败，并去重。
- `source/run_dpo.py:134-203 train`：reference 从相同 SFT policy 深拷贝并冻结；policy/reference 初始 log-prob 一致校验；标准损失为 `-logsigmoid(beta * ((πc-πr) - (refc-refr)))`；可选加 `alpha * chosen SFT loss`。参数选择仅使用验证集。
- `source/select_dpo.py:12-16 metric_key`、`:19-87 main`：按 task success、tool、argument、JSON 和 completion loss 对 Development checkpoint 排序；step 0 可作为候选。

### 4. GRPO 与 reward

- `source/grpo_train.py:46-70`：把 Train 请求转成 prompt-only Dataset；工具 schema 是 prompt 的上下文，gold 目标和 reward 标签只作为 Dataset 侧 reward metadata。
- `source/grpo_train.py:129-155 assert_reference_initialization`：比较训练前 policy/reference 与原 checkpoint 的 logits，并确保仅新增 PEFT LoRA 可训练，旧 DPO LoRA 冻结。
- `source/grpo_train.py:158-175 build_group_advantages`：独立导出分组均值、样本标准差、标准化 advantage 和零方差组比例，便于审计。
- `source/grpo_train.py:178-281 run`：保留 DPO adapter 为冻结 base，在其 Linear 内部注入新 LoRA；TRL `GRPOTrainer` 用真实采样 completion 更新；按 Development 保存/选择 checkpoint。
- `reward_functions/support_rewards.py:32-82 score_components`：调用共用评分器，区分 decision/tool/argument/format，并加安全惩罚；澄清/拒绝时不适用的工具和参数项屏蔽，decision/format 权重重新归一化。
- `reward_functions/support_rewards.py:95-113 SupportReward.__call__`：将每次真实 rollout 的组件和总 reward 追加写入 JSONL。
- `reward_functions/support_rewards.py:116-124 group_diagnostics`：统计每组 reward 全相同的比例；这对判断组相对优势能否提供学习信号很重要。

### 5. 统一评测

- `source/final_t5/evaluate.py:47-99 score_one`：先解析工具调用，检查 schema/工具/参数类型和值/业务结果/最终答案；严格任务成功要求这些条件全部成立。未知字段或编造订单/原因计为 hallucination。
- `source/evaluate_models.py:20-43 load_model`：在相同 base 上加载目标 adapter；GRPO 是在 parent adapter 上再加载新的 PEFT adapter。
- `source/evaluate_models.py:54-64 bootstrap_diff`：以样本为单位做 paired bootstrap，固定 seed，报告成功率差及 95% CI。
- `source/evaluate_models.py:82-129 evaluate_split`：统一 greedy 评测，保存 per-sample predictions、metrics 和配对比较。
- `source/evaluate_models.py:147-153`：Final Blind 必须提供已锁定且模型集合匹配的 lock。

## 四、实际实验读法

1. 先看 `reports/reproduction_report_20261210.md` 中 Development、Confirmation、Final Blind 表格；不要把 Development/Confirmation 的改进说成 Final Blind 泛化收益。
2. 看 `metrics/grpo_development_steps_20261210.csv` 与 `metrics/grpo_run_summary_20261210.csv`，再对照各 `runs/grpo_*/trainer_log_history.json` 和 `rollout_rewards.jsonl`。
3. 看 `metrics/frozen_split_paired_comparisons_20261210.csv`，理解逐样本成功/失败转换；Final Blind 上 LoRA SFT 与 DPO 预测完全相同，GRPO 非零 checkpoint 也没有带来盲测恢复。
4. 看 `reports/final_blind_failure_cases_20261210.md` 与 `reports/final_blind_casebook_20261210.csv`，抽查原始输出，不从报告中的摘要反推模型能力。

## 五、代码与结果边界

- 原模型：本地已上传的 Qwen3-1.7B-Instruct；模型权重不放入轻量源码学习包，依赖本地 base 路径与 lock SHA。
- 本次真实训练：历史恢复的 LoRA SFT、DPO checkpoint 作为起点；本轮执行了三个真实 GRPO run（DPO smoke、DPO 正式短跑、SFT 控制短跑）。
- Development 选中的 GRPO checkpoint 都是 step 0；非零更新确实存在，但没有胜过 step 0。Final Blind 上 DPO/GRPO 与 LoRA SFT 的贪心输出基本/完全重合。
- Full SFT 权重不可得，按“不重训 Full SFT”要求未训练、未同协议评测，指标必须填 N/A。
- 这些数据和模拟工具均为合成演示，不等于生产客服系统，也不能代表真实客户流量。
