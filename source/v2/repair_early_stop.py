"""Check the best early checkpoint across both conservative and original learning rates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_orders, load_rows, sha256
from .evaluate import load_model
from .repair_audit import dump, jsonl
from .report import read_csv, write_csv
from .run_dpo_repair import FIELDS, OLD_SPLITS, fingerprint, predictions, score_panel, train_arm, winner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "prior", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.run
    original = json.loads((source / "locked_selection.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((source / "diagnostic_grid.json").read_text(encoding="utf-8"))
    configs = {path.parent.name: json.loads(path.read_text(encoding="utf-8"))
               for path in (source / "arms").glob("*/config.json")}
    eligible = [d for d in diagnostics if d["step"] <= 60 and configs[d["arm"]]["objective"] == "dpo"]
    best = winner(eligible, configs)
    cfg = configs[best["arm"]]
    wanted = best["checkpoint"] != original["selected_dpo"]["checkpoint"]
    lock = {"selected": best, "config": cfg, "validation_only": True, "evaluated_separately": wanted,
            "rule": "Max validation success across checkpoints at or before 60 steps, then fewer steps, then lower LR",
            "eligible_checkpoints": len(eligible), "validation_source_sha256": sha256(source / "diagnostic_grid.json"),
            "fresh_holdout_sha256": sha256(source / "fresh_holdout/holdout.jsonl")}
    dump(args.output / "early_stop_lock.json", lock)
    print("VALIDATION LOCK", json.dumps(lock), flush=True)
    if not wanted:
        return
    adapter = args.prior / "sft_adapter"
    tok, ref, device = load_model(args.model, adapter)
    ref.eval().requires_grad_(False)
    if fingerprint(ref) != original["reference_initial_sha256"]:
        raise ValueError("Incorrect SFT reference fingerprint")
    order_db = load_orders(args.data)
    old_db = json.loads((args.prior / "holdout/orders.json").read_text(encoding="utf-8"))
    new_db = json.loads((source / "fresh_holdout/orders.json").read_text(encoding="utf-8"))
    valid = load_rows(args.data, "validation")
    panel = jsonl(source / "audit/fixed_validation_panel.jsonl")
    state = {"config": json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8")),
             "tokenizer": tok, "device": device, "batch_size": cfg["batch_size"], "orders": order_db,
             "validation": valid, "panel": panel, "reference_panel": score_panel(ref, tok, device, panel),
             "output": args.output}
    pairs = jsonl(source / f"pairs_{cfg['dataset']}.jsonl")
    control = train_arm(ref, state, pairs, "SFT_early_matched", cfg["lr"], cfg["beta"], [best["step"]], "sft", cfg["dataset"])[0]
    del ref
    dump(args.output / "continued_sft_early.json", control)
    datasets = {s: load_rows(args.data, s) for s in ("test", "challenge")}
    datasets["holdout"] = jsonl(args.prior / "holdout/holdout.jsonl")
    datasets["fresh_holdout"] = jsonl(source / "fresh_holdout/holdout.jsonl")
    all_rows, metrics = [], []
    for name, checkpoint in (("DPO_early_stop", source / best["checkpoint"]),
                             ("SFT_early_matched", args.output / control["checkpoint"])):
        tok, model, device = load_model(args.model, checkpoint / "adapter")
        validation_dir = args.output / name / "reloaded_validation"
        predictions(model, tok, device, valid, order_db, validation_dir)
        before = read_csv(checkpoint / "validation/request_level_results.csv")
        after = read_csv(validation_dir / "request_level_results.csv")
        assert before == after, name
        dump(args.output / name / "reload.json", {"validation_rows": len(before), "identical_rows": len(after)})
        for split in (*OLD_SPLITS, "fresh_holdout"):
            _, cases = predictions(model, tok, device, datasets[split],
                                   new_db if split == "fresh_holdout" else old_db if split == "holdout" else order_db,
                                   args.output / name / split)
            metrics.append({"split": split, "model": name, "n": len(cases),
                            **{k: sum(int(r[k]) for r in cases) for k in FIELDS}})
            all_rows.extend({"split": split, "model": name, **r} for r in cases)
        del model
    write_csv(args.output / "metrics.csv", metrics)
    write_csv(args.output / "request_level_results.csv", all_rows)
    dump(args.output / "status.json", {"status": "complete"})


if __name__ == "__main__":
    main()
