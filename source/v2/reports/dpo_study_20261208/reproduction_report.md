# T5-base LoRA SFT 与两种 DPO 的实测对照

两组 DPO 从同一份 H200 SFT checkpoint 初始化策略和冻结的参考模型。训练仅更新 LoRA A/B，继承并冻结两个花括号对应的共享嵌入行。
两组固定训练一轮，学习率 5e-5，beta 0.1，batch size 4。没有根据 Test、Challenge 或新增 Holdout 调整参数。
Broad 与 Targeted 使用相同训练请求。Broad 均衡构造三类负例。Targeted 从 Validation 的失败类别频次选择负例类型，优先复用同类别的 Train 实际预测。验证请求和预测本身只参与失败类型统计。

- **broad** 完成 120 步、480 对，真实训练集预测负例 0 对。首步 Loss 0.693147，平均 Loss 0.274098，线上训练偏好准确率 97.9%。保存并重载后验证预测 300/300 条相同。
- **targeted** 完成 120 步、480 对，真实训练集预测负例 0 对。首步 Loss 0.693147，平均 Loss 0.253605，线上训练偏好准确率 95.2%。保存并重载后验证预测 300/300 条相同。

偏好准确率按当步策略相对冻结参考的偏好 margin 大于零计算，平局单独记录。目标序列按 T5 teacher forcing 计分，计入 EOS 并屏蔽 padding。

| 数据 | 模型 | 成功 | JSON 合法 | 正确工具 | 正确参数 |
|---|---|---:|---:|---:|---:|
| test | rules | 340/400 | 400/400 | 340/400 | 360/400 |
| test | base | 0/400 | 0/400 | 0/400 | 0/400 |
| test | sft | 361/400 | 400/400 | 363/400 | 381/400 |
| test | broad | 279/400 | 400/400 | 320/400 | 317/400 |
| test | targeted | 229/400 | 400/400 | 250/400 | 250/400 |
| challenge | rules | 120/200 | 200/200 | 120/200 | 187/200 |
| challenge | base | 0/200 | 0/200 | 0/200 | 0/200 |
| challenge | sft | 158/200 | 200/200 | 159/200 | 185/200 |
| challenge | broad | 125/200 | 200/200 | 130/200 | 152/200 |
| challenge | targeted | 91/200 | 200/200 | 117/200 | 117/200 |
| holdout | rules | 80/120 | 120/120 | 80/120 | 100/120 |
| holdout | base | 0/120 | 0/120 | 0/120 | 0/120 |
| holdout | sft | 108/120 | 120/120 | 108/120 | 118/120 |
| holdout | broad | 80/120 | 120/120 | 80/120 | 90/120 |
| holdout | targeted | 66/120 | 120/120 | 95/120 | 75/120 |

## 相对 SFT 的变化

- test 任务成功率相比 SFT，Broad 为 -20.50 个百分点，Targeted 为 -33.00 个百分点。Targeted 相比 Broad 为 -12.50 个百分点。
- challenge 任务成功率相比 SFT，Broad 为 -16.50 个百分点，Targeted 为 -33.50 个百分点。Targeted 相比 Broad 为 -17.00 个百分点。
- holdout 任务成功率相比 SFT，Broad 为 -23.33 个百分点，Targeted 为 -35.00 个百分点。Targeted 相比 Broad 为 -11.67 个百分点。

Holdout 在本轮训练和评测前冻结，包含独立模板及订单号。三套数据均使用模拟工具、同一提示和评分，模型采用 greedy 解码、最多 128 个新 token。
原 Test 和 Challenge 过去已查看，保留用于历史对照。Holdout 衡量同一合成业务环境内的迁移表现。

[指标表](metrics.csv) · [全量逐样本预测](predictions.csv) · [对照案例](failure_cases.csv) · [相对 SFT 的样本变化](transitions.csv) · [源码阅读指南](CORE_CODE_GUIDE.md)
