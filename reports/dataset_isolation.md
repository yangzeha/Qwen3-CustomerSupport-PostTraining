# 新版数据构建与隔离审计

- seed=42；历史 train.jsonl 原样复制，7,200行，SHA-256 0ef4197b0014923988af8e2e9c1b3df2bba432ffb520a03cc670c2e153a8e5df。
- 新 Development / Confirmation / Final Blind 各800条，均为自建合成客户请求；每个集合八类各100条：订单查询、物流、退款资格、取消、缺失参数澄清、歧义澄清、拒绝、无效订单号澄清。
- 每个评测集含32个模板族；集合间模板族标签和模板文本互不相同。实体池从 ORD490000、ORD491000、ORD492000 开始，分别分配；没有复用历史评估实例。
- 订单状态由原项目 v2.data.make_order 固定生成；行为由原冻结 final_t5.evaluate.run_call/score_one 和 v2.tools 决定。取消仅为本地模拟，不调用真实服务。
- manifest.json 固化数据哈希；isolation_audit.json 保存六组跨集两两检查。检查字段：请求精确重复、归一化请求、模板族、模板文本、实例ID、实体，以及字符 TF-IDF 3–5 gram 余弦相似度 >=0.85 的样本对。
- 当前审计结果：6组跨集比较、0个被阈值标记的重叠对；Dev/Confirm/Final 的金标准各800/800通过冻结评分器。训练集本身有80个历史模板族，存在同族多样本，这是训练集内部设计，不视为跨分区泄漏。
- 字符 TF-IDF 只检查词面近似，不是语义模型；不能据此声称绝对不存在语义泄漏。
- DPO 偏好从训练请求及 SFT 在训练请求上的生成构造；Confirmation 和 Final Blind 不进入偏好构造、训练或选参。
- Final Blind 的数据由生成器生成并做了金标准一致性/隔离审计；在最终锁定模型前不运行任何模型预测。

数据SHA-256：

| 文件 | SHA-256 |
|---|---|
| train.jsonl | 0ef4197b0014923988af8e2e9c1b3df2bba432ffb520a03cc670c2e153a8e5df |
| development.jsonl | 64169bf1399739eeed878c4dc47918cae868acf905ffe68a88264edab3416050 |
| confirmation.jsonl | 28e4d38147bc0f3c037d3ae5d5f6531833588580c32179b63d1a6fbbaac5b419 |
| final_blind.jsonl | 089d1eda126a75493a2a4625e84b1bcd428489498c4406466b755436972068478 |
