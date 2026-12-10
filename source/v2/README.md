# Enterprise Support Agent V2

这个实验通过 T5-base LoRA SFT 将合成客服请求转换成结构化工具调用，随后在模拟订单库中校验和执行。规则基线、基座和 SFT 使用同一任务评分。V1 的工单字段抽取与 DPO 使用另一套数据和评分协议。

## 协议

- 基座：当前用户已有的 T5-base 本地权重；模型为约 223M 参数，不是 Qwen 或生产客服系统。
- 数据：确定性生成的 2,000 train / 300 validation / 400 test / 200 challenge。订单号范围与模板文本按 split 隔离；数据库和每个 split SHA-256 记录在 `data_v2/manifest.json`。测试集与挑战集在训练前冻结。
- 输出：`{"intent":"...","tool":"...","arguments":{...}}`。只有一个工具调用。严格 JSON、字段、工具和参数校验；错误调用返回安全错误，不访问外部服务。
- 工具：`query_order`、`query_logistics`、`check_refund_eligibility`、`cancel_order`、`request_clarification`。取消只在本地模拟，无持久状态变更。
- 对照：固定规则基线、原始 T5、LoRA SFT。相同输入、greedy 解码、最大 128 个新 token，以及相同的工具执行和评测函数。验证集选最佳 adapter，测试和挑战集用于评估冻结方案。
- 指标：JSON 合法率、schema 合法率、意图/工具/参数准确率、模拟端到端成功率、补充信息判断准确率、虚构工具率、错误工具调用率。

## 模块

- `data.py`：订单库、互斥数据划分、标签与去重验证。
- `tools.py`：工具 schema、本地执行与基于观察结果的安全回复。
- `agent.py`：模型输出 JSON 解析、校验和工具路由。
- `rules.py`：不读取标签的简单规则基线。
- `train_sft.py`：复用上级 `lora.py`，BF16 LoRA SFT、验证集选模和独立 checkpoint。
- `model_io.py`：训练和恢复花括号对应的两个嵌入行。通过词元 ID 确认保存与恢复位置。
- `evaluate.py`：三方案统一推理、工具执行、逐样本记录。
- `report.py`：从落盘预测生成指标表、30 例和人工评测空表。

## 复现命令

在仓库根目录执行。若尚未生成全量数据，先运行 `python -m v2.data --out v2/data_v2`。单元测试为 `python -m unittest discover -s v2/tests -v`。

在 Windows 使用已有的 CPU 环境和本地 T5-base 权重运行完整的三组对照。训练和验证分别取 120 条和 54 条，测试和挑战保留原始 400 条和 200 条。

```powershell
python -m v2.run_cpu_fallback --model 'D:\LISRec_seed42\data\models\google-t5-t5-base' --output 'D:\PostTrainingWorkspace\cpu_sft_new_run'
```

H200 训练参数可从 2026-12-08 的日志配置核对。重新评测已落盘的完整训练 checkpoint 时，在 Linux 运行 `bash v2/run_eval_jsonrows_20261208.sh`。脚本检查重载前后验证预测，再依次评测 test 和 challenge。节点状态和具体产物位置见 `TASK_STATE.md`。
