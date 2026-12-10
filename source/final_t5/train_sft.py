"""Run a matched budget with a small learning-rate comparison on Validation."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer
from strict_t5.audit import save_json
from strict_t5.sft import schedule, sweep_sft
from strict_t5.sft_stage import verify_frozen
from v2.data import load_orders, load_rows, sha256

from .evaluate import evaluate_predictions


RATES = {"full": (1e-4, 1.5e-4), "lora": (5e-4, 1e-3)}
EPOCHS, BATCH, SEED = 4, 16, 42


def guard(data):
    manifest = verify_frozen(data)
    protocol = json.loads((data/"scoring_protocol.json").read_text(encoding="utf-8"))
    for path, expected in protocol["sha256"].items():
        if sha256(Path(path)) != expected:
            raise RuntimeError(f"Scoring protocol code changed: {path}")
    return manifest


def train(base, data, out, resume=False):
    manifest = guard(data)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 is required")
    out.mkdir(parents=True, exist_ok=resume)
    env = {"command": sys.argv, "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(), "gpu_mib": torch.cuda.get_device_properties(0).total_memory/2**20,
           "gpu_driver": subprocess.run(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                        check=True, capture_output=True, text=True).stdout.strip(),
           "base_files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in Path(base).iterdir()
                          if p.is_file() and p.suffix in {".json",".model",".bin",".safetensors"}}}
    save_json(out/"environment.json", env)
    train_rows, val_rows = load_rows(data,"train"), load_rows(data,"validation")
    orders = load_orders(data)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokenizer.add_tokens(["{", "}"])
    lengths = {}
    for label, rows in (("train", train_rows), ("validation", val_rows)):
        src = tokenizer([r["input"] for r in rows], truncation=False)["input_ids"]
        dst = tokenizer(text_target=[r["target"] for r in rows], truncation=False)["input_ids"]
        lengths[label] = {"rows": len(rows), "max_source":max(map(len, src)), "max_target":max(map(len,dst)),
                          "source_over_256":sum(len(x)>256 for x in src),"target_over_128":sum(len(x)>128 for x in dst)}
        if lengths[label]["source_over_256"] or lengths[label]["target_over_128"]:
            raise ValueError(f"Data exceed the frozen token budget: {lengths[label]}")
    save_json(out/"token_lengths.json", lengths)
    plan = schedule(train_rows, SEED, EPOCHS, BATCH)
    save_json(out/"training_order.json", [[[train_rows[i]["id"] for i in b] for b in e] for e in plan])
    for method, rates in RATES.items():
        if (out/method/"summary.json").exists():
            continue
        sweep_sft(method, base, train_rows, val_rows, orders, plan, out/method, SEED, BATCH, manifest,
                  lambda tag: print("START", tag, flush=True), rates=rates,
                  evaluator=evaluate_predictions, save_epoch_predictions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse complete candidates and prior best checkpoint")
    args = parser.parse_args()
    train(args.model, args.data, args.out, args.resume)
