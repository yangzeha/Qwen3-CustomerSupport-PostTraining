"""Train a small DPO grid and freeze four model choices from Validation."""

import argparse
import csv
import gc
import json
from pathlib import Path

import torch
from strict_t5.audit import save_json
from strict_t5.sft import load_full
from v2.data import load_orders, load_rows
from v2.evaluate import load_model
from v2.model_io import add_json_tokens
from v2.run_dpo_repair import fingerprint, predictions, score_panel, train_arm, winner

from .evaluate import evaluate_predictions
from .preferences import construct
from .train_sft import guard


def reload_check(model,tok,device,valid,orders,out,expected):
    metrics, rows = predictions(model,tok,device,valid,orders,out,evaluate_predictions)
    with (expected/"request_level_results.csv").open(encoding="utf-8",newline="") as stream:
        old = [(r["id"],r["prediction"]) for r in csv.DictReader(stream)]
    if old != [(r["id"],r["prediction"]) for r in rows]:
        raise RuntimeError(f"Checkpoint round trip changed a prediction: {out}")
    return {"validation_n":len(rows),"success":metrics["task_success_rate"],"same_raw_predictions":True}


def train(base, data, root):
    manifest = guard(data)
    train_rows, valid = load_rows(data,"train"), load_rows(data,"validation")
    orders = load_orders(data)
    full, lora = root/"full/best", root/"lora/best"
    tok, model, device = load_full(full)
    reloads = {"full":reload_check(model,tok,device,valid,orders,root/"full_reload",full.parent/"best_validation")}
    del model,tok
    gc.collect()
    torch.cuda.empty_cache()
    tok, reference, device = load_model(base,lora)
    reference.eval().requires_grad_(False)
    reloads["lora"] = reload_check(reference,tok,device,valid,orders,root/"lora_reload",lora.parent/"best_validation")
    config = json.loads((lora/"adapter_config.json").read_text(encoding="utf-8"))
    print("MINE TRAIN", flush=True)
    pairs = construct(reference,tok,device,train_rows,orders,root/"preferences")
    out = root/"dpo"
    out.mkdir()
    state = {"output":out,"tokenizer":tok,"device":device,"config":config,"validation":valid,"orders":orders,
             "batch_size":8,"seed":42,"evaluator":evaluate_predictions,"panel":pairs[::9]}
    state["reference_panel"] = score_panel(reference,tok,device,state["panel"])
    initial = fingerprint(reference)
    baseline = {"arm":"step_zero","step":0,"validation_success":reloads["lora"]["success"]}
    settings = {"step_zero":{"lr":0}}
    checkpoints, trials = [], {}
    steps, rates, beta = [10,25,50,75], (2e-6,5e-6), .3
    for rate in rates:
        name = f"dpo_{rate:.0e}"
        settings[name] = {"lr":rate}
        trials[name] = train_arm(reference,state,pairs,name,rate,beta,steps,"dpo","train_business_negatives")
        checkpoints.extend(trials[name])
        if fingerprint(reference) != initial:
            raise RuntimeError("Reference tensors changed")
    best = winner([baseline,*checkpoints],settings)
    positive = winner(checkpoints,settings)
    positive_dir = out/positive["checkpoint"]
    tok, policy, device = load_model(base,positive_dir/"adapter")
    reloads["dpo_positive"] = reload_check(policy,tok,device,valid,orders,root/"dpo_reload",positive_dir/"validation")
    del policy,reference
    if best["step"] == 0:
        selected = lora
    else:
        selected = out/best["checkpoint"]/"adapter"
    save_json(out/"sweep.json", {"baseline":baseline,"chosen":best,"best_positive":positive,"trials":trials,
                                "rate_grid":rates,"steps":steps,"beta":beta,"settings":settings})
    tok, raw, device = load_model(base)
    add_json_tokens(tok,raw)
    _, base_records = predictions(raw,tok,device,valid,orders,root/"base_validation",evaluate_predictions)
    reloads["base"] = {"loaded":True,"validation_n":len(base_records)}
    save_json(root/"reload_checks.json", reloads)
    guard(data)
    save_json(root/"selection_lock.json", {
        "data_sha256":manifest["sha256"],"reference_frozen_sha256":initial,
        "selected_dpo_step":best["step"], "selected_dpo_validation":best["validation_success"],
        "models":{"base":None,"full":"full/best","lora":"lora/best","dpo":selected.relative_to(root).as_posix()},
        "positive_dpo":(positive_dir/"adapter").relative_to(root).as_posix()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    train(a.model,a.data,a.out)
