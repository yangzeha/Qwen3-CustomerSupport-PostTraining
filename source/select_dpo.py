"""Select DPO checkpoints using Development metrics only; step 0 remains eligible."""
import argparse
import json
from pathlib import Path
import shutil


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def metric_key(metrics):
    # Task behavior is primary; completion loss is a late tie-breaker.
    return (metrics["task_success_rate"], metrics["tool_correct_rate"],
            metrics["argument_exact_rate"], metrics["json_valid_rate"],
            -metrics["completion_token_loss"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True,
                        help="Run directory names under runs/, e.g. dpo_standard dpo_aux_0p1")
    args = parser.parse_args()
    root = args.project.resolve()
    sft_selection = read_json(root / "reports" / "sft_final_selection.json")
    sft = root / "adapters" / "lora_sft_final"
    candidates = []
    sft_metrics = sft_selection["selected_metrics"]
    candidates.append({"run": "step0_sft", "step": 0, "checkpoint": str(sft),
                       "metrics": sft_metrics, "updated": False})

    for run_name in args.runs:
        run = root / "runs" / run_name
        summary = read_json(run / "summary.json")
        for snapshot in summary["checkpoints"]:
            step = int(snapshot["step"])
            checkpoint = Path(snapshot["path"])
            if not checkpoint.is_absolute():
                # run_dpo.py may record a path relative to the project cwd
                # (the standard CLI used here), not relative to runs/<name>.
                checkpoint = root / checkpoint
            if not checkpoint.exists():
                checkpoint = run / f"step_{step:03d}"
            metrics = read_json(run / f"validation_step_{step:03d}" / "metrics.json")
            candidates.append({"run": run_name, "step": step,
                               "checkpoint": str(checkpoint), "metrics": metrics,
                               "updated": True, "lr": summary["lr"],
                               "beta": summary["beta"],
                               "sft_alpha": summary["sft_auxiliary_alpha"]})

    primary = [x for x in candidates if x["run"] in ("step0_sft", "dpo_standard")]
    auxiliary = [x for x in candidates if x["run"] not in ("step0_sft", "dpo_standard")]
    best = max(primary, key=lambda item: metric_key(item["metrics"]))
    chosen = Path(best["checkpoint"])
    dest = root / "adapters" / "lora_dpo_best"
    if dest.exists():
        raise FileExistsError(dest)
    shutil.copytree(chosen, dest)
    aux_best = max(auxiliary, key=lambda item: metric_key(item["metrics"])) if auxiliary else None
    aux_dest = None
    if aux_best:
        aux_dest = root / "adapters" / "lora_dpo_sft_aux_best"
        if aux_dest.exists():
            raise FileExistsError(aux_dest)
        shutil.copytree(Path(aux_best["checkpoint"]), aux_dest)
    report = {"selection_split": "development", "final_blind_read": False,
              "confirmation_read": False,
              "selection_rule": ["task_success_rate", "tool_correct_rate",
                                 "argument_exact_rate", "json_valid_rate",
                                 "lower_completion_token_loss"],
              "selected_run": best["run"], "selected_step": best["step"],
              "selected_checkpoint": str(dest), "selected_updated_policy": best["updated"],
              "selected_metrics": best["metrics"], "candidates": candidates,
              "auxiliary_selected_run": aux_best["run"] if aux_best else None,
              "auxiliary_selected_step": aux_best["step"] if aux_best else None,
              "auxiliary_selected_checkpoint": str(aux_dest) if aux_dest else None,
              "auxiliary_selected_metrics": aux_best["metrics"] if aux_best else None,
              "auxiliary_updated_policy": aux_best["updated"] if aux_best else None}
    out = root / "reports" / "dpo_development_selection.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_run": best["run"], "selected_step": best["step"],
                      "updated": best["updated"], "metrics": best["metrics"],
                      "auxiliary_selected_run": report["auxiliary_selected_run"],
                      "auxiliary_selected_step": report["auxiliary_selected_step"],
                      "auxiliary_metrics": report["auxiliary_selected_metrics"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
