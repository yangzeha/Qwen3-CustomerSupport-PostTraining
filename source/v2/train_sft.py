"""V2 LoRA SFT for JSON tool calls; selects checkpoint only on validation."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from torch.utils.data import DataLoader

from lora import install_lora, trainable_count
from .data import load_orders, load_rows, sha256
from .evaluate import (DEFAULT_MODEL, MAX_SOURCE_LEN, MAX_NEW_TOKENS, evaluate_predictions,
                       generate, load_model, write_records)
from .model_io import JSON_TOKENS, add_json_tokens, enable_json_token_rows, save_v2_adapter


MAX_TARGET_LEN = 128


def tokenize_batch(tokenizer, rows: list[dict], device: str) -> dict:
    source = tokenizer([row["input"] for row in rows], padding=True, truncation=True,
                       max_length=MAX_SOURCE_LEN, return_tensors="pt")
    target = tokenizer(text_target=[row["target"] for row in rows], padding=True,
                       truncation=True, max_length=MAX_TARGET_LEN, return_tensors="pt")["input_ids"]
    target[target == tokenizer.pad_token_id] = -100
    return {"input_ids": source["input_ids"].to(device),
            "attention_mask": source["attention_mask"].to(device),
            "labels": target.to(device)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if args.epochs > 3 or args.epochs < 1:
        parser.error("V2 experiment permits 1–3 epochs")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    for split in ("train", "validation", "test", "challenge"):
        path = args.data / f"{split}.jsonl"
        if sha256(path) != manifest["sha256"][path.name]:
            raise RuntimeError(f"Frozen dataset hash mismatch: {path}")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    tokenizer, model, device = load_model(args.model)
    base_vocab_size = add_json_tokens(tokenizer, model)
    targets = install_lora(model, args.rank, args.alpha, args.dropout)
    model.to(device)
    lora_trainable_parameters = trainable_count(model)
    embedding_weight = enable_json_token_rows(model, base_vocab_size)
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    lora_parameters = [p for name, p in model.named_parameters()
                       if p.requires_grad and name.endswith((".lora_A", ".lora_B"))]
    if sum(p.numel() for p in lora_parameters) != lora_trainable_parameters:
        raise RuntimeError("Unexpected trainable parameters before enabling JSON rows")
    parameters = lora_parameters + [embedding_weight]
    optimizer = torch.optim.AdamW([
        {"params": lora_parameters, "weight_decay": 0.01},
        {"params": [embedding_weight], "weight_decay": 0.0},
    ], lr=args.lr)
    train_rows = load_rows(args.data, "train")
    valid_rows = load_rows(args.data, "validation")
    orders = load_orders(args.data)
    loader = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed), collate_fn=lambda batch: batch)
    config = {"model": args.model, "seed": args.seed, "epochs": args.epochs,
              "batch_size": args.batch_size, "rank": args.rank, "alpha": args.alpha,
              "dropout": args.dropout, "lr": args.lr, "bf16_autocast": bf16,
              "trainable_parameters": trainable_count(model),
              "lora_trainable_parameters": lora_trainable_parameters,
              "effective_updated_parameters": lora_trainable_parameters +
              len(JSON_TOKENS) * embedding_weight.shape[1],
              "json_embedding_base_rows_gradient_masked": True,
              "total_parameters": sum(p.numel() for p in model.parameters()),
              "lora_targets": targets, "torch": torch.__version__,
              "base_vocab_size": base_vocab_size, "added_json_tokens": ["{", "}"],
              "dataset_hashes": manifest["sha256"],
              "max_source_len": MAX_SOURCE_LEN, "max_target_len": MAX_TARGET_LEN,
              "max_new_tokens": MAX_NEW_TOKENS}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print("CONFIG", json.dumps({k: v for k, v in config.items() if k != "lora_targets"}), flush=True)
    best = -1.0
    stale = 0
    step = 0
    started = time.perf_counter()
    with (args.output / "train_log.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            epoch_start = time.perf_counter()
            for batch in loader:
                tensors = tokenize_batch(tokenizer, batch, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if bf16 else nullcontext():
                    loss = model(**tensors).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                step += 1
                losses.append(loss.item())
                if step % 25 == 0:
                    print("STEP", json.dumps({"step": step, "loss": loss.item()}), flush=True)
            model.eval()
            predictions, gen_s = generate(model, tokenizer, device,
                                          [row["input"] for row in valid_rows], args.eval_batch_size)
            metrics, records = evaluate_predictions(valid_rows, predictions, orders, gen_s)
            entry = {"epoch": epoch, "step": step, "mean_train_loss": sum(losses) / len(losses),
                     "validation_task_success_rate": metrics["task_success_rate"],
                     "validation_tool_correct_rate": metrics["tool_correct_rate"],
                     "validation_json_valid_rate": metrics["json_valid_rate"],
                     "epoch_wall_s": round(time.perf_counter() - epoch_start, 3),
                     "gpu_peak_torch_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == "cuda" else 0.0}
            log.write(json.dumps(entry) + "\n")
            print("EPOCH", json.dumps(entry), flush=True)
            if metrics["task_success_rate"] > best:
                best = metrics["task_success_rate"]
                stale = 0
                save_v2_adapter(model, tokenizer, args.output / "best", config, base_vocab_size)
                write_records(args.output / "best_validation", metrics, records)
            else:
                stale += 1
            if stale >= args.patience:
                print("EARLY_STOP", json.dumps({"epoch": epoch, "patience": args.patience}), flush=True)
                break
    summary = {"best_validation_task_success_rate": best, "steps": step,
               "training_wall_s": round(time.perf_counter() - started, 3),
               "gpu_peak_torch_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == "cuda" else 0.0}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
