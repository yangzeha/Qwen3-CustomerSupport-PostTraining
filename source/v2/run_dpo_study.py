"""Train two DPO policies and compare against the restored SFT and fixed baselines."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

from .data import load_orders, load_rows, sha256
from .dpo_pairs import SEED, build_preferences, freeze_holdout, template_sample, write_jsonl
from .evaluate import evaluate_predictions, generate, load_model, write_records
from .report import read_csv, write_csv
from .rules import rule_output
from .train_dpo import train_policy


SPLITS = ("test", "challenge", "holdout")
MODES = ("rules", "base", "sft", "broad", "targeted")
FIELDS = ("task_success", "json_valid", "schema_valid", "tool_correct", "params_correct")


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def predict(model, tokenizer, device: str, rows: list[dict], orders: dict, destination: Path) -> list[dict]:
    raw, elapsed = generate(model, tokenizer, device, [r["input"] for r in rows], 16)
    metrics, records = evaluate_predictions(rows, raw, orders, elapsed)
    write_records(destination, metrics, records)
    print(destination.name, json.dumps(metrics), flush=True)
    return records


def verify_records(records: list[dict], rows: list[dict]) -> None:
    expected = {r["id"]: (r["request"], r["target"]) for r in rows}
    actual = {r["id"]: (r["request"], r["target"]) for r in records}
    if len(records) != len(rows) or actual != expected:
        raise ValueError("Evaluation sample IDs, requests or gold outputs differ")


def summarize(output: Path, cases: dict) -> None:
    results = output / "results"
    report = output / "reports"
    report.mkdir()
    metrics_rows, predictions, failure_rows, transitions = [], [], [], []
    for split in SPLITS:
        scoring = {}
        for mode in MODES:
            folder = results / f"{mode}_{split}"
            rows = read_csv(folder / "request_level_results.csv")
            verify_records(rows, cases[split])
            scoring[mode] = {r["id"]: r for r in rows}
            counts = {field: sum(int(r[field]) for r in rows) for field in FIELDS}
            metrics_rows.append({"split": split, "model": mode, "n": len(rows),
                                 **{field + "_count": n for field, n in counts.items()},
                                 **{field + "_rate": n / len(rows) for field, n in counts.items()}})
            predictions.extend({"split": split, "model": mode, **r} for r in rows)
        for mode in ("broad", "targeted"):
            for tag, sft_ok, dpo_ok in (("regression", "1", "0"), ("recovery", "0", "1"), ("shared_failure", "0", "0")):
                ids = [i for i, row in scoring["sft"].items() if row["task_success"] == sft_ok
                       and scoring[mode][i]["task_success"] == dpo_ok]
                transitions.append({"split": split, "model": mode, "change_vs_sft": tag, "count": len(ids)})
                for i in ids[:3]:
                    row = scoring[mode][i]
                    failure_rows.append({"split": split, "model": mode, "case_type": tag,
                                         "id": i, "request": row["request"], "target": row["target"],
                                         "sft_prediction": scoring["sft"][i]["prediction"],
                                         "dpo_prediction": row["prediction"], "dpo_parse_status": row["parse_status"],
                                         "dpo_observation": row["observation"]})
    write_csv(report / "metrics.csv", metrics_rows)
    write_csv(report / "predictions.csv", predictions)
    write_csv(report / "transitions.csv", transitions)
    if failure_rows:
        write_csv(report / "failure_cases.csv", failure_rows)
    stats = [{"variant": v, **json.loads((output / v / "summary.json").read_text(encoding="utf-8"))}
             for v in ("broad", "targeted")]
    write_csv(report / "training_summary.csv", stats)


def run(args) -> None:
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    results = out / "results"
    results.mkdir()
    state = out / "status.json"
    dump(state, {"status": "running", "stage": "freeze_data"})
    dump(out / "invocation.json", {"python": sys.executable, "argv": sys.argv, "torch": torch.__version__,
                                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        if sha256(args.data / name) != digest:
            raise ValueError(f"Frozen data hash mismatch: {name}")
    shutil.copy2(args.data / "manifest.json", out / "parent_data_manifest.json")
    rows = {split: load_rows(args.data, split) for split in ("train", "validation", "test", "challenge")}
    orders = load_orders(args.data)
    holdout, holdout_orders = freeze_holdout(out / "holdout", sum(rows.values(), []), orders)
    cases = {**rows, "holdout": holdout}
    shutil.copytree(args.sft_adapter, out / "sft_adapter")
    sft = out / "sft_adapter"
    config = json.loads((sft / "adapter_config.json").read_text(encoding="utf-8"))
    for name in ("train.jsonl", "validation.jsonl", "test.jsonl", "challenge.jsonl", "orders.json"):
        if config["dataset_hashes"][name] != manifest["sha256"][name]:
            raise ValueError(f"SFT checkpoint and experiment data differ: {name}")
    if not args.baselines.is_dir():
        raise FileNotFoundError(args.baselines)
    for split in ("test", "challenge"):
        for mode in ("rules", "base", "sft"):
            name = f"{mode}_{split}"
            src = args.baselines / name
            verify_records(read_csv(src / "request_level_results.csv"), rows[split])
            shutil.copytree(src, results / name)
    torch.manual_seed(SEED)
    tokenizer, reference, device = load_model(args.model, sft)
    reference.requires_grad_(False)
    dump(state, {"status": "running", "stage": "mine_train_validation"})
    train = template_sample(rows["train"], args.per_template)
    valid = rows["validation"]
    validation_records = read_csv(args.baselines / "sft_validation_reload" / "request_level_results.csv")
    verify_records(validation_records, valid)
    indexed = {r["id"]: r["prediction"] for r in validation_records}
    train_predictions, _ = generate(reference, tokenizer, device, [r["input"] for r in train], 16)
    pairs, audit = build_preferences(train, train_predictions, valid, [indexed[r["id"]] for r in valid], tokenizer)
    for variant, data in pairs.items():
        write_jsonl(out / f"{variant}_preferences.jsonl", data)
    shutil.copy2(args.baselines / "sft_validation_reload" / "request_level_results.csv", out / "validation_mining_source.csv")
    dump(out / "preferences_audit.json", audit)
    print("PREFERENCES", json.dumps(audit), flush=True)
    for variant, data in pairs.items():
        dump(state, {"status": "running", "stage": f"{variant}_train"})
        train_policy(reference, tokenizer, device, data, valid, orders, out / variant, config,
                     seed=SEED, batch_size=args.batch_size, beta=0.1, lr=5e-5)
    dump(state, {"status": "running", "stage": "evaluate_checkpoints"})
    predict(reference, tokenizer, device, holdout, holdout_orders, results / "sft_holdout")
    del reference
    for variant in ("broad", "targeted"):
        tok, model, device = load_model(args.model, out / variant / "adapter")
        predict(model, tok, device, valid, orders, out / variant / "validation_reloaded")
        before = read_csv(out / variant / "validation_in_memory" / "request_level_results.csv")
        after = read_csv(out / variant / "validation_reloaded" / "request_level_results.csv")
        equal = sum(a == b for a, b in zip(before, after, strict=True))
        dump(out / variant / "reload_check.json", {"n": len(before), "identical_rows": equal})
        if before != after:
            raise RuntimeError(f"Prediction mismatch after reloading {variant}")
        for split in SPLITS:
            predict(model, tok, device, cases[split], holdout_orders if split == "holdout" else orders,
                    results / f"{variant}_{split}")
        del model
    tok, model, device = load_model(args.model)
    predict(model, tok, device, holdout, holdout_orders, results / "base_holdout")
    metrics, rule_cases = evaluate_predictions(holdout, [rule_output(r["request"]) for r in holdout], holdout_orders)
    write_records(results / "rules_holdout", metrics, rule_cases)
    summarize(out, cases)
    dump(state, {"status": "complete"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-template", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.per_template < 1 or args.batch_size < 1:
        parser.error("Sampling quota and batch size must be positive")
    run(args)


if __name__ == "__main__":
    main()
