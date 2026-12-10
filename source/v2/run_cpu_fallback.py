"""Run the V2 comparison locally when the GPU node is unreachable."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from .data import load_rows, sha256
from .report import read_csv


SEED = 20261208
TRAIN_ROWS_PER_TEMPLATE = 4
VALIDATION_ROWS_PER_TEMPLATE = 3


def prepare_data(source: Path, output: Path) -> dict:
    parent = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    for name, expected_hash in parent["sha256"].items():
        if sha256(source / name) != expected_hash:
            raise ValueError(f"Frozen data has changed: {name}")
    output.mkdir()
    rng = random.Random(SEED)
    counts = dict(parent["counts"])
    for split, quota in (("train", TRAIN_ROWS_PER_TEMPLATE), ("validation", VALIDATION_ROWS_PER_TEMPLATE)):
        rows = load_rows(source, split)
        templates = defaultdict(list)
        for row in rows:
            templates[row["template_id"]].append(row["id"])
        chosen = {sample_id for key in sorted(templates) for sample_id in rng.sample(templates[key], quota)}
        counts[split] = len(chosen)
        with (output / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                if row["id"] in chosen:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    for name in ("test.jsonl", "challenge.jsonl", "orders.json"):
        shutil.copyfile(source / name, output / name)
    manifest = {"seed": SEED, "counts": counts, "train_rows_per_template": TRAIN_ROWS_PER_TEMPLATE,
                "validation_rows_per_template": VALIDATION_ROWS_PER_TEMPLATE, "parent_sha256": parent["sha256"],
                "sha256": {name: sha256(output / name) for name in parent["sha256"]}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("v2/data_v2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = output / "data"
    logs = output / "logs"
    logs.mkdir()
    run = output / "run"
    results = output / "results"
    reports = output / "reports"
    info = {"status": "running", "stage": "prepare_data"}
    status = output / "status.json"
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "CUDA_VISIBLE_DEVICES": ""}

    def write_status() -> None:
        pending = status.with_suffix(".tmp")
        pending.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        pending.replace(status)

    def step(name: str, module: str, options: list[str]) -> None:
        command = [sys.executable, "-u", "-m", module, *options]
        info.update(stage=name)
        write_status()
        print(name, flush=True)
        started = time.perf_counter()
        with (logs / f"{name}.log").open("wb") as log:
            proc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        elapsed = round(time.perf_counter() - started, 3)
        with (output / "commands.jsonl").open("a", encoding="utf-8") as history:
            history.write(json.dumps({"stage": name, "argv": command, "wall_s": elapsed,
                                      "return_code": proc.returncode}) + "\n")
        proc.check_returncode()

    try:
        write_status()
        manifest = prepare_data(args.data, data)
        print(json.dumps(manifest["counts"]), flush=True)
        shared = ["--data", str(data), "--model", str(args.model.resolve())]
        step("sft", "v2.train_sft", shared + [
            "--output", str(run), "--seed", str(SEED), "--epochs", "3", "--patience", "1",
            "--batch-size", "2", "--eval-batch-size", "16", "--rank", "16", "--alpha", "32",
            "--dropout", "0.05", "--lr", "0.001",
        ])
        adapter = ["--adapter", str(run / "best")]
        validation = results / "sft_validation_reload"
        step("sft_validation_reload", "v2.evaluate", shared + [
            "--split", "validation", "--mode", "lora", "--output", str(validation), *adapter,
        ])
        before = read_csv(run / "best_validation" / "request_level_results.csv")
        after = read_csv(validation / "request_level_results.csv")
        exact = sum(a == b for a, b in zip(before, after))
        reload_check = {"expected_rows": len(before), "reloaded_rows": len(after), "identical_rows": exact}
        (logs / "checkpoint_reload.json").write_text(json.dumps(reload_check, indent=2) + "\n", encoding="utf-8")
        if not before or before != after:
            raise ValueError(f"Saved checkpoint did not reproduce validation predictions: {reload_check}")
        for split in ("test", "challenge"):
            for label, mode in (("rules", "rules"), ("base", "base"), ("sft", "lora")):
                name = f"{label}_{split}"
                step(name, "v2.evaluate", shared + ["--split", split, "--mode", mode,
                    "--output", str(results / name), *(adapter if mode == "lora" else [])])
        step("report", "v2.report", ["--results", str(results), "--run", str(run), "--output", str(reports)])
        info.update(status="complete", stage="report")
    except Exception as error:
        info.update(status="failed", error=str(error))
        raise
    finally:
        write_status()


if __name__ == "__main__":
    main()
