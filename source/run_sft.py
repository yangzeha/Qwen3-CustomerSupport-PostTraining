"""Train one matched SFT trial or evaluate an already locked checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from safetensors.torch import load_file, save_file

from comparison_model import configure, encode, generate, model_load
from final_t5.evaluate import evaluate_predictions
from v2.model_io import load_v2_adapter, save_v2_adapter

SEED = 42


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stream_rows(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def stamp(folder):
    sums = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            with path.open("rb") as file:
                digest = hashlib.sha256()
                for chunk in iter(lambda: file.read(1024**2), b""):
                    digest.update(chunk)
            sums.append(f"{digest.hexdigest()}  {path.relative_to(folder).as_posix()}")
    (folder / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")


def checked_data(path, name):
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    item = path / name
    if hashlib.sha256(item.read_bytes()).hexdigest() != manifest["sha256"][name]:
        raise ValueError(f"Frozen data changed: {item}")
    return item


def metrics_with_counts(metrics, examples):
    measures = ("task_success", "json_valid", "intent_correct", "tool_correct",
                "argument_exact", "argument_f1", "hallucination")
    return {
        **{m: {"numerator": sum(r[m] for r in examples), "denominator": len(examples),
               "rate": metrics[m + "_rate"]} for m in measures},
        **{m: {"numerator": metrics[f"{m}_correct"], "denominator": metrics[f"{m}_n"],
               "rate": metrics[f"{m}_accuracy"]} for m in ("refusal", "clarification")},
    }


def completion_loss(model, encoded, arch):
    if arch == "t5":
        return model(**encoded, use_cache=False).loss
    labels = encoded["labels"][:, 1:]
    active = labels.ne(-100)
    hidden = model.model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
                         use_cache=False).last_hidden_state[:, :-1]
    # The causal shift selects preceding positions only. This avoids projecting
    # every prompt token onto Qwen's vocabulary before discarding its loss.
    logits = model.lm_head(hidden[active]).float()
    return torch.nn.functional.cross_entropy(logits, labels[active])

def evaluate(model, tok, arch, rows, orders, batch, path, loss=True):
    path.mkdir(parents=True, exist_ok=False)
    model.eval()
    raw, parsed = [], []
    word_count = 0
    total_loss = 0.
    generated_s = 0.
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for offset in range(0, len(rows), batch):
            examples = rows[offset:offset+batch]
            torch.cuda.synchronize()
            start = time.perf_counter()
            a, b = generate(model, tok, examples, arch)
            torch.cuda.synchronize()
            generated_s += time.perf_counter() - start
            raw.extend(a)
            parsed.extend(b)
            if loss:
                encoded = encode(tok, examples, arch)
                tokens = int(encoded["labels"].ne(-100).sum())
                total_loss += float(completion_loss(model, encoded, arch)) * tokens
                word_count += tokens
    metrics, scored = evaluate_predictions(rows, parsed, orders, generated_s)
    metrics["completion_token_loss"] = total_loss / word_count if word_count else None
    metrics["counts"] = metrics_with_counts(metrics, scored)
    dump(path / "metrics.json", metrics)
    stream_rows(path / "predictions.jsonl", [{**row, "raw_prediction": p} for row, p in zip(scored, raw)])
    return metrics


def load_checkpoint(base, arch, path):
    config = json.loads((path / "selection.json").read_text(encoding="utf-8"))
    if config["method"] == "full":
        return model_load(path, arch)
    tok, model = model_load(base, arch)
    if arch == "t5":
        # The existing loader installs only q/v; wider adapters restore by dynamic module name.
        if config["scope"] == "qv":
            load_v2_adapter(model, tok, path)
            return tok, model.to("cuda")
    old, _, names = configure(model, tok, arch, "lora", config["rank"], config["scope"])
    state = load_file(str(path / "adapter.safetensors"))
    active = {n:p for n,p in model.named_parameters() if n.endswith((".lora_A", ".lora_B"))}
    if set(state) != set(active) or names != config["targets"]:
        raise ValueError("Checkpoint targets changed")
    with torch.no_grad():
        for name, param in active.items():
            param.copy_(state[name])
        if arch == "t5":
            rows = load_file(str(path / "added_embedding_rows.safetensors"))["added_embedding_rows"]
            model.get_input_embeddings().weight[old:old+rows.shape[0]].copy_(rows)
    return tok, model


def save_checkpoint(model, tok, path, cfg):
    path.mkdir(parents=True)
    if cfg["method"] == "full":
        model.save_pretrained(path, safe_serialization=True, max_shard_size="4GB")
        tok.save_pretrained(path)
    elif cfg["arch"] == "t5":
        save_v2_adapter(model, tok, path, cfg, cfg["base_vocab_size"])
    else:
        active = {n:p.detach().cpu().contiguous() for n,p in model.named_parameters()
                  if n.endswith((".lora_A", ".lora_B"))}
        save_file(active, str(path / "adapter.safetensors"))
        tok.save_pretrained(path / "tokenizer")
    dump(path / "selection.json", cfg)
    stamp(path)


def train(args, tok, model, rows, valid, orders):
    rng = random.Random(SEED)
    old, emb, targets = configure(model, tok, args.arch, args.method, args.rank, args.scope)
    active = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in active if p is not emb], "weight_decay": .01}]
    if emb is not None:
        groups.append({"params": [emb], "weight_decay": 0.})
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    actual = sum(p.numel() for p in active)
    updated = actual - (emb.numel() - 2*emb.shape[1] if emb is not None and args.method == "lora" else 0)
    cfg = {"method": args.method, "arch": args.arch, "scope": args.scope, "targets": targets,
           "rank": args.rank, "alpha": 2*args.rank, "dropout": .05, "lr": args.lr,
           "batch": args.batch, "eval_batch": args.eval_batch, "epochs": args.epochs, "seed": SEED,
           "rows": len(rows), "train_file": args.train, "optimizer": "AdamW", "warmup_steps": 0,
           "gradient_accumulation_steps": 1, "precision": "BF16 autocast + FP32 parameters",
           "total_parameters": sum(p.numel() for p in model.parameters()), "effective_trainable_parameters": updated,
           "requires_grad_parameters": actual, "base_vocab_size": old, "base_model_path": args.base}
    dump(args.out / "config.json", cfg)
    best = None
    step = 0
    train_seconds = 0.
    allocation = reservation = 0
    with (args.out / "steps.jsonl").open("x", buffering=1, encoding="utf-8") as logfile:
        for epoch in range(1, args.epochs+1):
            model.train()
            order = list(range(len(rows)))
            rng.shuffle(order)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for offset in range(0, len(order), args.batch):
                examples = [rows[i] for i in order[offset:offset+args.batch]]
                tokens = encode(tok, examples, args.arch)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = completion_loss(model, tokens, args.arch)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                logfile.write(json.dumps({"step": step, "epoch": epoch, "loss": float(loss.detach()),
                                          "gradient_norm": float(norm), "batch_size": len(examples)}) + "\n")
            torch.cuda.synchronize()
            train_seconds += time.perf_counter() - start
            allocation = max(allocation, torch.cuda.max_memory_allocated())
            reservation = max(reservation, torch.cuda.max_memory_reserved())
            score = evaluate(model, tok, args.arch, valid, orders, args.eval_batch,
                             args.out / f"validation_epoch_{epoch:02d}")
            quality = (score["task_success_rate"], -score["completion_token_loss"])
            if best is None or quality > best[0]:
                selection = {**cfg, "epoch": epoch, "step": step, "validation_success": quality[0],
                             "validation_loss": -quality[1]}
                dest = args.out / f"checkpoint_epoch_{epoch:02d}"
                save_checkpoint(model, tok, dest, selection)
                best = quality, selection, dest
            print("VALIDATION", epoch, step, score["task_success_rate"], score["completion_token_loss"], flush=True)
    summary = {**best[1], "checkpoint": str(best[2]), "optimizer_steps_total": step,
               "train_s": train_seconds, "peak_allocated_mib": allocation/2**20,
               "peak_reserved_mib": reservation/2**20,
               "checkpoint_bytes": sum(p.stat().st_size for p in best[2].rglob("*") if p.is_file())}
    dump(args.out / "summary.json", summary)
    stamp(args.out)
    print("FINISHED", json.dumps(summary), flush=True)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--arch", choices=("t5", "qwen"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", default="train")
    p.add_argument("--method", choices=("full", "lora", "eval"), required=True)
    p.add_argument("--scope", choices=("qv", "attention", "attention_ffn"), default="qv")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=.0005)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--eval-split", choices=("development", "confirmation", "final_blind"), default="development")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--lock", type=Path)
    args = p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    if args.method == "eval" and args.eval_split == "final_blind":
        locked = json.loads(args.lock.read_text(encoding="utf-8")) if args.lock else {}
        label = str(args.checkpoint) if args.checkpoint else f"{args.arch}:{args.base}:base"
        if label not in locked.get("models", []):
            raise ValueError("Final test requires a frozen model-selection lock")
    orders = json.loads(checked_data(args.data, "orders.json").read_text(encoding="utf-8"))
    tokenizer, model = (load_checkpoint(args.base, args.arch, args.checkpoint) if args.checkpoint
                        else model_load(args.base, args.arch))
    if args.method == "eval":
        rows = read_rows(checked_data(args.data, args.eval_split + ".jsonl"))
        evaluate(model, tokenizer, args.arch, rows, orders, args.eval_batch, args.out, loss=False)
        stamp(args.out)
    else:
        if args.train not in {"train_1800", "train_3600", "train"}:
            raise ValueError("Training accepts only the frozen Train subsets")
        # The new V2 protocol calls the model-selection split Development.
        # This path is deliberately unrelated to the historical Validation.
        valid = read_rows(checked_data(args.data, "development.jsonl"))
        rows = read_rows(checked_data(args.data, args.train + ".jsonl"))
        args.out.mkdir(parents=True, exist_ok=False)
        train(args, tokenizer, model, rows, valid, orders)


if __name__ == "__main__":
    cli()


