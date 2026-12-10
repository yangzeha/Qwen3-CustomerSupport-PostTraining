"""Evaluate four locked models, preserving raw responses and denominator counts."""

import argparse
import csv
import gc
import json
from pathlib import Path

import torch
from strict_t5.audit import run_audit, save_json
from strict_t5.sft import load_full
from v2.data import load_orders, load_rows, sha256
from v2.evaluate import generate, load_model, write_records
from v2.model_io import add_json_tokens
from v2.report import write_csv

from .evaluate import evaluate_predictions, run_call, score_one, decode
from .train_sft import guard


def verify_preference_scope(data, root):
    splits = ("train","validation","test","challenge")
    files = {name:data/f"{name}.jsonl" for name in splits}
    directory = root/"preferences"
    files["dpo"] = directory/"preferences.jsonl"
    quality = json.loads((directory/"quality.json").read_text(encoding="utf-8"))
    if sha256(files["dpo"]) != quality["sha256"]:
        raise RuntimeError("Preferences changed after generation")
    available = {r["id"]:r for r in load_rows(data,"train")}
    orders = load_orders(data)
    for line in files["dpo"].read_text(encoding="utf-8").splitlines():
        pair = json.loads(line)
        row = available[pair["id"]]
        if pair["input"]!=row["input"] or pair["chosen"]!=row["target"] or score_one(row,pair["rejected"],orders)["task_success"]:
            raise RuntimeError(f"Invalid preference source or target: {pair['id']}")
    out = directory/"isolation_audit"
    info = run_audit(files,out)
    if info["conflicting_label_rows"]:
        raise RuntimeError("Label conflict in preference audit")
    for path in out.glob("matrix_*.csv"):
        with path.open(encoding="utf-8",newline="") as stream:
            dpo = next(r for r in csv.DictReader(stream) if r["dataset"]=="dpo")
        if any(int(dpo[split]) for split in splits[1:]):
            raise RuntimeError(f"Preference overlap: {path}")


def load_label(label, base, root, lock):
    model_dir = lock["models"].get(label) if label != "dpo_positive" else lock["positive_dpo"]
    if label == "full":
        return load_full(root/model_dir)
    if label == "base":
        tok, model, device = load_model(base)
        add_json_tokens(tok,model)
        return tok, model, device
    return load_model(base,root/model_dir)


def formal(base, data, root):
    manifest = guard(data)
    lock = json.loads((root/"selection_lock.json").read_text(encoding="utf-8"))
    if manifest["sha256"] != lock["data_sha256"]:
        raise RuntimeError("Frozen data differ from the model selection lock")
    verify_preference_scope(data,root)
    out = root/"formal"
    out.mkdir()
    orders = load_orders(data)
    subsets = {s:load_rows(data,s) for s in ("test","challenge")}
    metric_rows, paired = [], []
    models = (*lock["models"], "dpo_positive") if not lock["selected_dpo_step"] else tuple(lock["models"])
    for label in models:
        torch.cuda.empty_cache()
        tok, model, device = load_label(label,base,root,lock)
        # Warm up once on a training-independent constant, then synchronize inside generate.
        generate(model,tok,device,["Customer: I need help."],1)
        for split, rows in subsets.items():
            outputs, elapsed = generate(model,tok,device,[r["input"] for r in rows],16)
            metrics, clean = evaluate_predictions(rows,outputs,orders,elapsed)
            write_records(out/label/split,metrics,clean)
            metric_rows.append({"model":label,"split":split,"formal":label!="dpo_positive",
                                **{k:v for k,v in metrics.items() if not isinstance(v,dict)}})
            if label != "dpo_positive":
                paired.extend({"model":label,"split":split,**r} for r in clean)
            print("FINAL", label, split, metrics["task_success_rate"], flush=True)
        del model,tok
        gc.collect()
    write_csv(out/"split_metrics.csv",metric_rows)
    write_csv(out/"request_level_results.csv",paired)
    save_json(out/"completed.json",{"rows":len(paired),"data_sha256":manifest["sha256"],"formal_models":list(lock["models"])})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    formal(a.model,a.data,a.out)
