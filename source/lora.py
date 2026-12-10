"""Independent minimal LoRA implementation for T5 q/v projections.

Method: Hu et al., arXiv:2106.09685. No source code copied from loralib/PEFT.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.base.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return self.base(x) + delta * self.scaling


def install_lora(model: nn.Module, rank: int = 8, alpha: float = 16, dropout: float = 0.05) -> list[str]:
    model.requires_grad_(False)
    # Include encoder/decoder self-attention and decoder cross-attention.
    targets = [name for name, module in model.named_modules()
               if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in ("q", "v")
               and (".SelfAttention." in name or ".EncDecAttention." in name)]
    if not targets:
        raise RuntimeError("No T5 q/v attention projections found")
    for name in targets:
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, child_name, LoRALinear(getattr(parent, child_name), rank, alpha, dropout))
    return targets


def trainable_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_adapter(model: nn.Module, out_dir: Path, config: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    params = {name: p.detach().cpu().contiguous() for name, p in model.named_parameters()
              if name.endswith((".lora_A", ".lora_B"))}
    if not params:
        raise RuntimeError("No LoRA parameters to save")
    save_file(params, str(out_dir / "adapter.safetensors"))
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def load_adapter(model: nn.Module, adapter_dir: Path) -> dict:
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    install_lora(model, config["rank"], config["alpha"], config["dropout"])
    saved = load_file(str(adapter_dir / "adapter.safetensors"))
    expected = {name: p for name, p in model.named_parameters()
                if name.endswith((".lora_A", ".lora_B"))}
    if set(saved) != set(expected):
        raise RuntimeError(f"Adapter key mismatch: missing={set(expected)-set(saved)}, extra={set(saved)-set(expected)}")
    with torch.no_grad():
        for name, param in expected.items():
            param.copy_(saved[name].to(param.device))
    return config
