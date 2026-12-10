# 环境记录

## 当前续跑节点（新 SSH 端口）

- 连接到 <GPU_HOST> 的新端口后，发现该容器没有原 `/path/to/experiments/...` 工作树和 Qwen 权重；没有继续重试旧端口。通过本机现有资源把结果工程、wheelhouse 和基座模型复制到新节点自有项目目录。
- 新远端工程路径：`/path/to/Qwen3-CustomerSupport-PostTraining/`；新模型路径：`models/Qwen3-1.7B/`。模型来自本机已有权重，不从外网下载。
- 新节点 Python：3.10.21；PyTorch 2.7.1+cu128，CUDA 可用，NVIDIA H200 143,771 MiB。离线新建项目 `.grpo-venv`，以管理员环境 `graphcl` 的 Python 创建 `venv --system-site-packages`，只在新 venv 安装固定 wheelhouse 中的依赖；没有改动 `graphcl` 或系统 Python。
- 新 venv 实际验证：Transformers 4.52.4、TRL 0.19.1、PEFT 0.15.2、Accelerate 1.4.0、Datasets 3.6.0、Tokenizers 0.21.2，Torch 2.7.1+cu128，`torch.cuda.is_available()==True`，设备 NVIDIA H200。
- 新节点模型文件仍以最终 SHA-256 对账作为传输完成条件；源模型 revision 为 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，来源是本机已缓存的 Qwen3-1.7B。

- 设备：NVIDIA H200；总显存 143,771 MiB。首次 SFT 前 nvidia-smi 显示 0 MiB 使用；单卡顺序运行。
- Driver：580.105.08；远端预装环境 PyTorch 2.7.1+cu128，CUDA 可用。第一组 BF16 SFT 已真实运行。
- Python：3.10.21。
- 旧续跑节点上曾使用项目 .grpo-venv，通过既有 Qwen 环境创建 venv --system-site-packages；依赖轮子装在新环境，不升级系统或旧 .qwen-venv。
- 验证导入版本：Transformers 4.52.4，Tokenizers 0.21.2，TRL 0.19.1，PEFT 0.15.2，Accelerate 1.4.0，Datasets 3.6.0，PyArrow 19.0.1；PyTorch 2.7.1+cu128。
- 官方 TRL 0.19.1 源码检查确认 GRPOTrainer 支持 num_generations、beta KL 和 PEFT adapter reference；GRPO 初始 reference 仍须由本项目运行时检查。
- SFT 参数为 FP32 权重 + CUDA BF16 autocast；并非 4-bit 量化或 QLoRA。
- Qwen3-1.7B 使用既有本地模型缓存，HF revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e；模型缓存不复制到新结果目录，哈希沿用历史资源清单。
- 依赖下载：本地已审核的 Linux wheelhouse；远端不访问外网。Wheel SHA 清单在最终 resource_manifest.json 中生成。

## 注意

当前远端训练脚本输出了 Transformers 关于 greedy decoding 忽略 temperature/top-p/top-k 的提示；评测调用明确 do_sample=False，这些采样参数不参与评测结果。
