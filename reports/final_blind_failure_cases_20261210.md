# Final Blind 实际案例与失败类型统计

导出 30 条真实预测案例；选择规则只用于报告展示，不用于模型选择。

## 可观测案例数量

- base_fail_lora_sft_success: 251
- base_fail_dpo_success: 251
- sft_success_dpo_fail: 0
- sft_fail_dpo_success: 0
- all_primary_fail: 1
- wrong_tool_or_intent: 102
- argument_error: 25
- format_error: 126
- clarification_case: 300
- refusal_case: 100

详细请求、gold JSON、各模型原始输出和评分列见 `reports/final_blind_casebook_20261210.csv`。若某类案例数为0，保留为0，不构造案例。