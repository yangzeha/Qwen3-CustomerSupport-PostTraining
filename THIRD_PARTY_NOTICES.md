# 第三方来源、许可与数据

| 项目 | 用途和来源 | 许可与交付范围 |
|---|---|---|
| Qwen3-1.7B | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)，revision 见 [基座来源](configs/base_model_provenance.json)。利用本地官方 tokenizer 与 chat template | Apache-2.0。保留 [模型许可证原文](licenses/Qwen3-APACHE-2.0.txt) 与分片哈希。本仓库不分发权重、tokenizer 或缓存。 |
| Transformers、PEFT、TRL、Accelerate、Datasets | PyPI 发行包。实际版本见 [环境记录](reports/environment.md)；PyTorch 提供张量与优化器，Safetensors 管理权重文件 | 上述 Hugging Face 依赖为 Apache-2.0，随本地已使用 wheel 提取的许可文本见 [licenses](licenses/)。这些框架仅作为外部依赖，未把其实现或 wheel 复制到仓库。 |
| NumPy、scikit-learn | 字符 TF-IDF、余弦相似度及配对统计 | 外部依赖，分别使用各自的 BSD 系许可。 |
| 项目源码 | 本项目的训练循环、LoRA、判分、数据处理和工具模拟。历史 T5 目录为同一项目的早期实现 | 保留源文件头。LoRA 文件注明算法来源 [Hu 等](https://arxiv.org/abs/2106.09685)，没有复制 loralib/PEFT 的 LoRA 实现。未发现历史项目单独的源码许可证，本私有副本不添加额外许可声明。 |
| 数据与预测 | 规则和模板生成的合成客服请求、订单与结果。训练数据溯源见 [架构](docs/PROJECT_ARCHITECTURE_CN.md)，生成程序随包提供 | 未发现接入真实客服订单库或引入公开第三方客户数据集的代码路径。合成 ID、模拟追踪号及模型输出作为实验记录在私有仓库内保存。 |

SFT 和 DPO 的训练循环由项目调用 PyTorch；GRPO 目标由固定版本 TRL 提供，项目自写奖励、旧 adapter 冻结与嵌套加载和日志扩展。项目保持私有。
