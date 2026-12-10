"""Run controlled T5 experiments with a validation-only selection gate."""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import torch

from .data import load_orders, load_rows, sha256
from .dpo_pairs import ERRORS, SEED, corrupt, freeze_holdout, template_sample, write_jsonl
from .evaluate import evaluate_predictions, generate, load_model, write_records
from .model_io import save_v2_adapter
from .repair_audit import audit_mismatches, audit_pairs, dump, jsonl, numeric_audit
from .repair_data import FRESH_TEMPLATES, balanced_pairs, mine_hard, pair
from .report import read_csv, write_csv
from .train_dpo import conditional_logps, dpo_loss, encode_preferences


OLD_SPLITS = ("test", "challenge", "holdout")
FIELDS = ("task_success", "json_valid", "schema_valid", "tool_correct", "params_correct")


def fingerprint(model) -> str:
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        digest.update(name.encode())
        digest.update(memoryview(param.detach().cpu().contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def predictions(model, tok, device: str, rows: list[dict], orders: dict, path: Path, evaluator=evaluate_predictions):
    text, secs = generate(model, tok, device, [r["input"] for r in rows], 16)
    stats, records = evaluator(rows, text, orders, secs)
    write_records(path, stats, records)
    return stats, records


@torch.no_grad()
def score_panel(model, tok, device: str, pairs: list[dict]) -> list[tuple[float, float]]:
    result = []
    for start in range(0, len(pairs), 8):
        source, target = encode_preferences(tok, pairs[start:start + 8], device)
        better, worse = conditional_logps(model, source, target, False).chunk(2)
        result.extend(zip(better.tolist(), worse.tolist(), strict=True))
    return result


def snapshot(policy, state: dict, step: int, model_dir: Path) -> dict:
    cfg = {**state["config"], "repair_arm": state["arm"], "repair_step": step}
    tok, device = state["tokenizer"], state["device"]
    save_v2_adapter(policy, tok, model_dir / "adapter", cfg, cfg["base_vocab_size"])
    metrics, records = predictions(policy, tok, device, state["validation"], state["orders"], model_dir / "validation",
                                   state.get("evaluator", evaluate_predictions))
    correct, total = Counter(), Counter()
    for row, predicted in zip(state["validation"], records, strict=True):
        total[row["tool"]] += 1
        correct[row["tool"]] += predicted["task_success"]
    tools = {tool: {"correct": correct[tool], "n": total[tool]} for tool in sorted(total)}
    panel_rows = []
    beta = state["arm"]["beta"]
    for p, (a, b), (c, d) in zip(state["panel"], score_panel(policy, tok, device, state["panel"]), state["reference_panel"], strict=True):
        margin = beta * ((a - b) - (c - d))
        panel_rows.append({"id": p["id"], "error": p["error"], "policy_chosen": a, "policy_rejected": b,
                           "ref_chosen": c, "ref_rejected": d, "margin": margin,
                           "both_down_margin_up": int(a < c and b < d and margin > 0)})
    write_csv(model_dir / "probability_panel.csv", panel_rows)
    row = {"arm": state["arm"]["name"], "step": step, "validation_n": len(records),
           "validation_success": metrics["task_success_rate"], "validation_json": metrics["json_valid_rate"],
           "validation_schema": metrics["schema_valid_rate"], "validation_tools": tools,
           "panel_both_down_margin_up": sum(p["both_down_margin_up"] for p in panel_rows),
           "panel_preference_accuracy": sum(p["margin"] > 0 for p in panel_rows) / len(panel_rows),
           "panel_n": len(panel_rows), "checkpoint": str(model_dir.relative_to(state["output"]))}
    for field in ("policy_chosen", "policy_rejected", "ref_chosen", "ref_rejected", "margin"):
        row["panel_" + field] = sum(p[field] for p in panel_rows) / len(panel_rows)
    dump(model_dir / "diagnostic.json", row)
    return row


def train_arm(reference, state: dict, data: list[dict], name: str, lr: float, beta: float, steps: list[int],
              kind: str = "dpo", source_name: str = "A") -> list[dict]:
    out = state["output"] / "arms" / name
    out.mkdir(parents=True)
    tok, device = state["tokenizer"], state["device"]
    batch_size = state["batch_size"]
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    seed = state.get("seed", SEED)
    arm = {"name": name, "dataset": source_name, "objective": kind, "lr": lr, "beta": beta,
           "steps": steps, "batch_size": batch_size, "seed": seed, "dropout_active": False, "bf16": bf16}
    state["arm"] = arm
    dump(out / "config.json", arm)
    dump(state["output"] / "status.json", {"status": "running", "stage": name})
    print("ARM", json.dumps(arm), flush=True)
    policy = copy.deepcopy(reference).eval()
    active = []
    for key, param in policy.named_parameters():
        if key.endswith((".lora_A", ".lora_B")):
            param.requires_grad_(True)
            active.append(param)
    ref_params = dict(reference.named_parameters())
    if reference.training or any(p.requires_grad for p in ref_params.values()):
        raise RuntimeError("Reference is not frozen in eval mode")
    dump(out / "parameters.json", {"trainable": sum(p.numel() for p in active),
                                  "names": [n for n, p in policy.named_parameters() if p.requires_grad]})
    optimizer = torch.optim.AdamW(active, lr=lr, weight_decay=0.)
    order = list(range(len(data)))
    random.Random(seed).shuffle(order)
    ids = itertools.cycle(order)
    results = []
    start = time.perf_counter()
    optimizer_s = 0.
    peak_allocated = peak_reserved = 0
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with (out / "steps.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        segment_started = time.perf_counter()
        for step in range(1, max(steps) + 1):
            batch = [data[next(ids)] for _ in range(batch_size)]
            source, labels = encode_preferences(tok, batch, device)
            with torch.no_grad():
                r = conditional_logps(reference, source, labels, bf16)
            optimizer.zero_grad(set_to_none=True)
            p = conditional_logps(policy, source, labels, bf16)
            if kind == "sft":
                loss = -p[:batch_size].sum() / labels[:batch_size].ne(-100).sum()
                _, margin = dpo_loss(p, r, beta)
            else:
                loss, margin = dpo_loss(p, r, beta)
            if step == 1:
                torch.testing.assert_close(p.detach(), r, atol=2e-4, rtol=2e-6)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True))
            optimizer.step()
            record = {"step": step, "ids": [x["id"] for x in batch], "loss": float(loss.detach()),
                      "policy_chosen": p[:batch_size].detach().tolist(), "policy_rejected": p[batch_size:].detach().tolist(),
                      "ref_chosen": r[:batch_size].tolist(), "ref_rejected": r[batch_size:].tolist(),
                      "margin": margin.tolist(), "preference_accuracy": float((margin > 0).float().mean()),
                      "gradient_norm_before_clip": gn}
            log.write(json.dumps(record) + "\n")
            if step in steps:
                if device == "cuda":
                    torch.cuda.synchronize()
                    peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated())
                    peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved())
                optimizer_s += time.perf_counter() - segment_started
                row = snapshot(policy, state, step, out / f"step_{step:03d}")
                row.update({"optimizer_s": optimizer_s, "train_peak_allocated_mib": peak_allocated / 2**20,
                            "train_peak_reserved_mib": peak_reserved / 2**20})
                dump(out / f"step_{step:03d}" / "diagnostic.json", row)
                results.append(row)
                print(name, step, row["validation_success"], row["panel_both_down_margin_up"], flush=True)
                if device == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                segment_started = time.perf_counter()
    for name, param in policy.named_parameters():
        if not param.requires_grad and not torch.equal(param, ref_params[name]):
            raise RuntimeError(f"Frozen policy weight changed: {name}")
        if ref_params[name].grad is not None:
            raise RuntimeError(f"Reference has a gradient: {name}")
    dump(out / "summary.json", {"wall_s_including_validation": time.perf_counter() - start,
                                "optimizer_s": optimizer_s, "train_peak_allocated_mib": peak_allocated/2**20,
                                "train_peak_reserved_mib": peak_reserved/2**20,
                                "pairs_in_pool": len(data), "pairs_seen_with_repeats": batch_size * max(steps),
                                "reference_gradients_absent": True, "all_frozen_policy_weights_unchanged": True})
    return results


def winner(rows: list[dict], configs: dict) -> dict:
    return min(rows, key=lambda r: (-r["validation_success"], r["step"], configs[r["arm"]]["lr"], r["arm"]))


def run(args) -> None:
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    audit = out / "audit"
    audit.mkdir()
    dump(out / "status.json", {"status": "running", "stage": "freeze_inputs"})
    dump(out / "invocation.json", {"argv": sys.argv, "torch": torch.__version__,
                                    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))["sha256"]
    for name, expected in manifest.items():
        if sha256(args.data / name) != expected:
            raise ValueError(f"Unexpected frozen file: {name}")
    datasets = {s: load_rows(args.data, s) for s in ("train", "validation", "test", "challenge")}
    orders = load_orders(args.data)
    old_holdout = jsonl(args.prior / "holdout/holdout.jsonl")
    holdout, new_orders = freeze_holdout(out / "fresh_holdout", sum(datasets.values(), []) + old_holdout,
        {**orders, **json.loads((args.prior / "holdout/orders.json").read_text(encoding="utf-8"))},
        templates_by_scenario=FRESH_TEMPLATES, start=480000, prefix="repairholdout", seed=SEED + 23)
    adapter = args.prior / "sft_adapter"
    tokenizer, reference, device = load_model(args.model, adapter)
    if device != "cuda" and not args.cpu_limited:
        raise RuntimeError("GPU was requested but CUDA is unavailable")
    reference.eval().requires_grad_(False)
    initial_hash = fingerprint(reference)
    sft_cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if sft_cfg["dataset_hashes"] != manifest:
        raise ValueError("SFT and data hashes do not match")
    pools = {"A": jsonl(args.prior / "broad_preferences.jsonl"), "B": jsonl(args.prior / "targeted_preferences.jsonl")}
    audit_pairs(args.prior, datasets["train"], orders, tokenizer, audit)
    audit_mismatches(args.prior, audit)
    numeric_audit(reference, tokenizer, device, args.model, args.prior, audit, pools["A"][:12])
    valid = (template_sample(datasets["validation"], 2, SEED + 9) if args.cpu_limited else datasets["validation"])
    tbl = {r["id"]: r["prediction"] for r in read_csv(args.prior / "validation_mining_source.csv")}
    _, sft_zero = predictions(reference, tokenizer, device, valid, orders, audit / "sft_step0_validation")
    _, clone_zero = predictions(copy.deepcopy(reference), tokenizer, device, valid, orders, audit / "policy_step0_validation")
    matched = sum(a == b for a, b in zip(sft_zero, clone_zero, strict=True))
    dump(audit / "step0_check.json", {"validation_n": len(valid), "sft_vs_policy_identical": matched,
        "historical_gpu_sft_text_matches": sum(r["prediction"] == tbl[r["id"]] for r in sft_zero),
        "success": sum(r["task_success"] for r in sft_zero), "reference_initial_sha256": initial_hash})
    if matched != len(valid):
        raise RuntimeError("Step 0 policy did not reproduce the SFT predictions")
    panel = []
    for i, r in enumerate(template_sample(valid, 2, SEED + 90)):
        error = ERRORS[i % len(ERRORS)]
        panel.append({"id": r["id"], "input": r["input"], "chosen": r["target"],
                      "rejected": corrupt(r, error, random.Random(SEED + i)), "error": error})
    write_jsonl(audit / "fixed_validation_panel.jsonl", panel)
    state = {"config": sft_cfg, "tokenizer": tokenizer, "device": device, "batch_size": (2 if args.cpu_limited else 4),
             "orders": orders, "validation": valid, "panel": panel,
             "reference_panel": score_panel(reference, tokenizer, device, panel), "output": out}
    pools["C"] = balanced_pairs(datasets["train"], tokenizer, 24 if args.cpu_limited else 96)
    pool_audit = {"pool_c_gold_tools": dict(Counter(r["gold_tool"] for r in pools["C"])),
                  "pool_c_errors": dict(Counter(r["error"] for r in pools["C"]))}
    dump(out / "data_design.json", pool_audit)
    for name, pairs in pools.items():
        write_jsonl(out / f"pairs_{name}.jsonl", pairs)
    configs, diagnostics = {}, []

    def trial(name, dataset, lr, beta, checkpoints, kind="dpo"):
        rows = train_arm(reference, state, pools[dataset], name, lr, beta, checkpoints, kind, dataset)
        diagnostics.extend(rows)
        configs[name] = state["arm"].copy()
        dump(out / "diagnostic_grid.json", diagnostics)
        return rows

    checkpoints = [10, 20] if args.cpu_limited else [10, 20, 40, 60]
    historical = checkpoints if args.cpu_limited else [*checkpoints, 120]
    trial("A_original", "A", 5e-5, .1, historical)
    if not args.cpu_limited:
        trial("B_original", "B", 5e-5, .1, historical)
    lr_rows = []
    for lr, tag in ([(5e-6, "5e6")] if args.cpu_limited else [(1e-6, "1e6"), (5e-6, "5e6"), (1e-5, "1e5")]):
        lr_rows.extend(trial(f"A_lr_{tag}", "A", lr, .1, checkpoints))
    selected_lr = configs[winner(lr_rows, configs)["arm"]]["lr"]
    beta_rows = [r for r in lr_rows if configs[r["arm"]]["lr"] == selected_lr]
    if not args.cpu_limited:
        for beta in (.3, .5):
            beta_rows.extend(trial(f"A_beta_{int(beta*10)}", "A", selected_lr, beta, checkpoints))
    selected_beta = configs[winner(beta_rows, configs)["arm"]]["beta"]
    if not args.cpu_limited:
        trial("B_matched", "B", selected_lr, selected_beta, checkpoints)
    trial("C_balanced", "C", selected_lr, selected_beta, checkpoints)
    hard_train = template_sample(datasets["train"], 3 if args.cpu_limited else 16, SEED + 14)
    hard, generated, details = mine_hard(reference, tokenizer, device, hard_train, max(checkpoints) * state["batch_size"])
    write_jsonl(out / "train_rollouts.jsonl", generated)
    dump(out / "hard_negative_audit.json", details)
    if hard:
        write_jsonl(out / "pairs_D.jsonl", hard)
        pools["D"] = hard
        trial("D_real_failures", "D", selected_lr, selected_beta, checkpoints)
    candidates = [r for r in diagnostics if r["arm"] not in ("A_original", "B_original")]
    best = winner(candidates, configs)
    best_cfg = configs[best["arm"]]
    # Same prompts, optimizer update count, batch size and learning rate as the selected DPO policy.
    continued = trial("SFT_matched", best_cfg["dataset"], best_cfg["lr"], best_cfg["beta"], [best["step"]], "sft")[0]
    final_hash = fingerprint(reference)
    if final_hash != initial_hash:
        raise RuntimeError("Reference parameters changed during the study")
    lock = {"selected_dpo": best, "dpo_config": best_cfg, "continued_sft": continued,
            "validation_only": True, "fresh_holdout_sha256": sha256(out / "fresh_holdout/holdout.jsonl"),
            "reference_initial_sha256": initial_hash, "reference_final_sha256": final_hash}
    dump(out / "locked_selection.json", lock)
    print("LOCKED", json.dumps(lock), flush=True)
    dump(out / "status.json", {"status": "running", "stage": "final_evaluation"})
    eval_dir = out / "results"
    eval_dir.mkdir()
    result_rows, all_cases = [], []
    for name, ckpt in (("SFT", adapter), ("Broad_original", args.prior / "broad/adapter"),
                       ("Targeted_original", args.prior / "targeted/adapter"),
                       ("DPO_selected", out / best["checkpoint"] / "adapter"),
                       ("SFT_continued", out / continued["checkpoint"] / "adapter")):
        tok, model, _ = load_model(args.model, ckpt)
        for split in (*OLD_SPLITS, "fresh_holdout"):
            folder = eval_dir / f"{name}_{split}"
            mapping = {"SFT": "sft", "Broad_original": "broad", "Targeted_original": "targeted"}
            if name in mapping and split in OLD_SPLITS:
                shutil.copytree(args.prior / "results" / f"{mapping[name]}_{split}", folder)
                cases = read_csv(folder / "request_level_results.csv")
            else:
                rows = (holdout if split == "fresh_holdout" else old_holdout if split == "holdout" else datasets[split])
                db = new_orders if split == "fresh_holdout" else (json.loads((args.prior / "holdout/orders.json").read_text(encoding="utf-8"))
                                                                  if split == "holdout" else orders)
                _, cases = predictions(model, tok, device, rows, db, folder)
            result_rows.append({"split": split, "model": name, "n": len(cases),
                                **{k: sum(int(r[k]) for r in cases) for k in FIELDS}})
            all_cases.extend({"split": split, "model": name, **r} for r in cases)
        del model
    write_csv(out / "metrics.csv", result_rows)
    write_csv(out / "request_level_results.csv", all_cases)
    dump(out / "status.json", {"status": "complete"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cpu-limited", action="store_true", help="Small matrix for an unavailable GPU")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
