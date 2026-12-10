# V2 中文源码调用关系

```text
v2.data.prepare
  ├─ build_split -> 按 train/validation/test/challenge 独立模板族与订单号生成请求
  ├─ v2.tools.execute -> 生成标准模拟工具观察
  ├─ v2.tools.render_answer -> 生成标准业务回复
  └─ validate_dataset -> schema、重复、冲突、模板与订单 ID 隔离

v2.train_sft.main
  ├─ v2.evaluate.load_model -> 离线加载本地 T5-base
  ├─ lora.install_lora -> 冻结基座，在 q/v 投影加入 A/B
  ├─ v2.model_io -> 添加花括号词元，只允许两行共享嵌入接收梯度
  ├─ tokenize_batch -> padding 标签 -100
  ├─ T5.forward(labels=...) -> teacher forcing token 交叉熵
  ├─ AdamW -> 更新 LoRA A/B 与两行嵌入，H200 使用 BF16 autocast
  ├─ v2.evaluate.generate + evaluate_predictions(validation)
  └─ v2.model_io.save_v2_adapter -> 按验证集任务成功率保存 LoRA、词元和嵌入

v2.evaluate.main
  ├─ v2.model_io.load_v2_adapter -> 恢复 LoRA 和新词元对应的嵌入行
  ├─ v2.rules.rule_output 或 model.generate
  ├─ v2.agent.parse_call -> json.loads + v2.tools.validate_call
  ├─ v2.agent.run_agent -> v2.tools.execute -> render_answer
  └─ metrics.json + request_level_results.csv

v2.report.main
  ├─ 合并 rules/base/sft 的 test/challenge 逐样本预测
  └─ metrics.csv + failure_cases.md + human_evaluation.csv + reproduction_report.md

v2.run_cpu_fallback.main
  ├─ 按冻结的模板 ID 从 train 和 validation 固定抽样
  ├─ 执行 train_sft，重载并逐条比较验证预测
  └─ 顺序执行完整 test 和 challenge 三组评测，再生成报告
```

任务成功定义：schema 合法、意图/工具/参数与标准一致，且本地工具观察与最终回复和标准结果一致。人工评测表的人工判定列保持空白。
