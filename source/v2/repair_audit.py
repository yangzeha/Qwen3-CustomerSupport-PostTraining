"""Independent arithmetic checks and replay of the frozen preference labels."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from .agent import parse_call
from .data import load_orders, load_rows, sha256
from .evaluate import evaluate_predictions, generate, load_model
from .report import read_csv, write_csv
from .train_dpo import conditional_logps, dpo_loss, encode_preferences


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def summary(values: list[int]) -> dict:
    ordered = sorted(values)
    return {"min": ordered[0], "median": ordered[len(values) // 2], "max": ordered[-1],
            "mean": sum(values) / len(values)}


def audit_pairs(study: Path, training: list[dict], orders: dict, tokenizer, output: Path) -> dict:
    train = {r["id"]: r for r in training}
    full, detail, groups = {}, [], {}
    labels = defaultdict(set)
    for name in ("broad", "targeted"):
        pairs = jsonl(study / f"{name}_preferences.jsonl")
        gold_rows = [train[p["id"]] for p in pairs]
        if any(p["input"] != r["input"] or p["chosen"] != r["target"] for p, r in zip(pairs, gold_rows)):
            raise ValueError("Preference prompt or chosen differs from its Train label")
        score = {side: evaluate_predictions(gold_rows, [p[side] for p in pairs], orders)[1]
                 for side in ("chosen", "rejected")}
        lengths = {side: [len(x) for x in tokenizer(text_target=[p[side] for p in pairs]).input_ids]
                   for side in ("chosen", "rejected")}
        joint = Counter((r["tool"], p["error"]) for p, r in zip(pairs, gold_rows))
        invalid_fields, rejected_tools, rejected_args = Counter(), Counter(), Counter()
        for i, (p, r) in enumerate(zip(pairs, gold_rows)):
            labels[p["input"]].add(p["chosen"])
            bad, status = parse_call(p["rejected"])
            call = bad if isinstance(bad, dict) else {}
            diff = set(call) ^ set(json.loads(p["chosen"]))
            invalid_fields.update(diff)
            rejected_tools[str(call.get("tool"))] += 1
            args = call.get("arguments")
            rejected_args[str(sorted(args) if isinstance(args, dict) else type(args).__name__)] += 1
            detail.append({"variant": name, "id": p["id"], "gold_tool": r["tool"], "error": p["error"],
                           "chosen_ok": score["chosen"][i]["task_success"], "rejected_ok": score["rejected"][i]["task_success"],
                           "rejected_schema": status, "rejected_tool": call.get("tool"),
                           "rejected_arguments": json.dumps(args), "changed_field_names": ";".join(sorted(diff)),
                           "chosen_tokens": lengths["chosen"][i], "rejected_tokens": lengths["rejected"][i]})
        identities = {(p["input"], p["chosen"], p["rejected"]) for p in pairs}
        groups[name] = identities
        full[name] = {"n": len(pairs), "chosen_success": sum(r["task_success"] for r in score["chosen"]),
                      "rejected_success": sum(r["task_success"] for r in score["rejected"]),
                      "duplicates": len(pairs) - len(identities), "length": {k: summary(v) for k, v in lengths.items()},
                      "rejected_minus_chosen_tokens": summary([b - a for a, b in zip(lengths["chosen"], lengths["rejected"])]),
                      "shorter_rejected_count": sum(b < a for a, b in zip(lengths["chosen"], lengths["rejected"])),
                      "tool_by_error": {f"{tool}/{kind}": n for (tool, kind), n in sorted(joint.items())},
                      "rejected_tools": dict(rejected_tools), "rejected_arg_keys": dict(rejected_args),
                      "changed_fields": dict(invalid_fields)}
    full["shared_exact_pairs"] = len(groups["broad"] & groups["targeted"])
    full["conflicting_prompt_labels"] = sum(len(v) > 1 for v in labels.values())
    dump(output / "pair_quality.json", full)
    write_csv(output / "pair_quality_rows.csv", detail)
    return full


def audit_mismatches(study: Path, output: Path) -> dict:
    def records(mode: str) -> dict:
        return {r["id"]: r for r in read_csv(study / "results" / f"{mode}_holdout" / "request_level_results.csv")}
    sft, broad, target = [records(mode) for mode in ("sft", "broad", "targeted")]
    rows, transitions = [], Counter()
    for key, row in target.items():
        if row["parse_status"] != "intent_tool_mismatch":
            continue
        got, gold = json.loads(row["prediction"]), json.loads(row["target"])
        transitions[f"{gold['tool']} -> {got['intent']} + {got['tool']}"] += 1
        rows.append({"id": key,"scenario": row["scenario"], "request": row["request"], "target": row["target"],
                     "sft_prediction": sft[key]["prediction"], "sft_success": sft[key]["task_success"],
                     "broad_prediction": broad[key]["prediction"], "broad_success": broad[key]["task_success"],
                     "targeted_prediction": row["prediction"], "targeted_error": row["parse_status"]})
    write_csv(output / "targeted_44_mismatches.csv", rows)
    evidence = {"count": len(rows), "sft_success": sum(int(r["sft_success"]) for r in rows),
                "broad_success": sum(int(r["broad_success"]) for r in rows), "transitions": dict(transitions)}
    dump(output / "targeted_mismatches.json", evidence)
    return evidence


@torch.no_grad()
def explicit_logps(model, source: dict, labels: torch.Tensor) -> list[float]:
    """Manually shift right, then use float64 logsumexp on each active position."""
    decoder = torch.full_like(labels, model.config.pad_token_id)
    decoder[:, 0] = model.config.decoder_start_token_id
    prev = labels[:, :-1]
    decoder[:, 1:] = torch.where(prev == -100, model.config.pad_token_id, prev)
    logits = model(**source, decoder_input_ids=decoder, use_cache=False).logits
    result = []
    for i in range(labels.shape[0]):
        count = int(labels[i].ne(-100).sum())
        if int(labels[i, count - 1]) != model.config.eos_token_id:
            raise ValueError("EOS missing from active labels")
        tokens = labels[i, :count]
        active = logits[i, :count].double()
        chosen = active[torch.arange(count, device=tokens.device), tokens]
        result.append(float((chosen - torch.logsumexp(active, dim=-1)).sum()))
    return result


@torch.no_grad()
def numeric_audit(reference, tokenizer, device: str, model_path: str, study: Path, output: Path,
                  pairs: list[dict]) -> None:
    source, labels = encode_preferences(tokenizer, pairs, device)
    if not labels.eq(-100).any():
        raise ValueError("Numerical panel must contain mixed target lengths")
    ref = conditional_logps(reference, source, labels, False)
    independent = explicit_logps(reference, source, labels)
    rows = []
    for name, adapter in (("sft", study / "sft_adapter"), ("broad", study / "broad/adapter"),
                          ("targeted", study / "targeted/adapter")):
        _, model, _ = load_model(model_path, adapter)
        logps = conditional_logps(model, source, labels, False)
        actual = explicit_logps(model, source, labels)
        for i, pair in enumerate(pairs):
            j = len(pairs) + i
            expected_margin = .1 * ((actual[i] - actual[j]) - (independent[i] - independent[j]))
            expected_loss = math.log1p(math.exp(-abs(expected_margin))) + max(-expected_margin, 0)
            measured, margin = dpo_loss(logps[[i, j]], ref[[i, j]], .1)
            rows.append({"variant": name, "id": pair["id"], "policy_chosen": float(logps[i]),
                         "policy_rejected": float(logps[j]), "ref_chosen": float(ref[i]), "ref_rejected": float(ref[j]),
                         "explicit_chosen": actual[i], "explicit_rejected": actual[j],
                         "explicit_ref_chosen": independent[i], "explicit_ref_rejected": independent[j],
                         "margin": float(margin), "explicit_margin": expected_margin,
                         "loss": float(measured), "explicit_loss": expected_loss})
        del model
    write_csv(output / "numeric_audit.csv", rows)
    def error(left, right):
        return max(abs(r[left] - r[right]) for r in rows)
    sums = max(error("policy_chosen", "explicit_chosen"), error("policy_rejected", "explicit_rejected"),
               error("ref_chosen", "explicit_ref_chosen"), error("ref_rejected", "explicit_ref_rejected"))
    checks = {"rows": len(rows), "max_sequence_logp_error": sums, "max_margin_error": error("margin", "explicit_margin"),
              "max_per_pair_loss_error": error("loss", "explicit_loss"), "include_eos": True, "pad_mask_tested": True}
    dump(output / "numeric_check.json", checks)
    if sums > 5e-4 or checks["max_per_pair_loss_error"] > 5e-5:
        raise RuntimeError(f"Independent DPO numerical check failed: {checks}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tok, ref, device = load_model(args.model, args.prior / "sft_adapter")
    ref.eval().requires_grad_(False)
    args_dict = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))["sha256"]
    for name, expected in args_dict.items():
        if sha256(args.data / name) != expected:
            raise ValueError(f"Frozen data changed: {name}")
    train, orders = load_rows(args.data, "train"), load_orders(args.data)
    audit_pairs(args.prior, train, orders, tok, args.output)
    audit_mismatches(args.prior, args.output)
    pairs = jsonl(args.prior / "broad_preferences.jsonl")[:12]
    numeric_audit(ref, tok, device, args.model, args.prior, args.output, pairs)
    print((args.output / "numeric_check.json").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
