"""Uniform greedy evaluation and paired bootstrap for the five Qwen3 models."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_model import model_load
from run_sft import checked_data, evaluate, load_checkpoint, read_rows

PRIMARY_MODELS = ("base","full_sft","lora_sft","lora_dpo","lora_dpo_grpo")


def load_model(label,args):
    if label=="base":
        return model_load(args.base,"qwen")
    if label=="full_sft":
        return model_load(args.full,"qwen")
    if label=="lora_sft":
        return load_checkpoint(args.base,"qwen",args.lora)
    if label=="lora_dpo":
        return load_checkpoint(args.base,"qwen",args.dpo)
    if label=="lora_dpo_grpo":
        tok,model=load_checkpoint(args.base,"qwen",args.dpo)
        model=PeftModel.from_pretrained(model,args.grpo,is_trainable=False)
        return tok,model.to("cuda")
    if label=="lora_dpo_grpo_nonzero":
        tok,model=load_checkpoint(args.base,"qwen",args.dpo)
        model=PeftModel.from_pretrained(model,args.grpo_nonzero,is_trainable=False)
        return tok,model.to("cuda")
    if label=="lora_dpo_sft_aux":
        return load_checkpoint(args.base,"qwen",args.aux)
    if label=="lora_sft_grpo":
        tok,model=load_checkpoint(args.base,"qwen",args.lora)
        model=PeftModel.from_pretrained(model,args.sft_grpo,is_trainable=False)
        return tok,model.to("cuda")
    raise ValueError(label)


def requested_models(args):
    models=list(PRIMARY_MODELS)
    if not args.full: models.remove("full_sft")
    if args.grpo_nonzero: models.append("lora_dpo_grpo_nonzero")
    if args.aux: models.append("lora_dpo_sft_aux")
    if args.sft_grpo: models.append("lora_sft_grpo")
    return models

def bootstrap_diff(a,b,seed=42,repeats=10000):
    a=np.asarray(a,dtype=np.int8); b=np.asarray(b,dtype=np.int8)
    rng=np.random.default_rng(seed); n=len(a)
    delta=b-a
    samples=np.empty(repeats,dtype=np.float32)
    for i in range(repeats):
        samples[i]=delta[rng.integers(0,n,n)].mean()
    return {"difference_b_minus_a":float(delta.mean()),
        "ci95_low":float(np.quantile(samples,.025)),
        "ci95_high":float(np.quantile(samples,.975)),
        "bootstrap_repeats":repeats,"seed":seed}


def score_table(rows_by_model,metric_paths):
    records=[]
    for label, rows in rows_by_model.items():
        scored=[json.loads(line) for line in metric_paths[label].read_text(encoding="utf-8").splitlines() if line]
        n=len(scored)
        rates={key:sum(x[key] for x in scored)/n for key in
          ("task_success","tool_correct","argument_exact","argument_f1","json_valid","hallucination")}
        for name,tool in (("refusal","refuse_request"),("clarification","request_clarification")):
            group=[x for x in scored if x["gold_tool"]==tool]
            rates[name+"_accuracy"]=sum(x["task_success"] for x in group)/len(group) if group else None
        records.append({"model":label,"count":n,
          **{k+"_rate":v for k,v in rates.items()}})
    return records


def evaluate_split(args):
    data=args.data.resolve(); split=args.split
    rows=read_rows(checked_data(data,split+".jsonl"))
    orders=json.loads(checked_data(data,"orders.json").read_text(encoding="utf-8"))
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    metrics, predictions={},{}
    models=requested_models(args)
    for label in models:
        tok,model=load_model(label,args)
        folder=output/label
        result=evaluate(model,tok,"qwen",rows,orders,16,folder,loss=False)
        metrics[label]=result
        predictions[label]=folder/"predictions.jsonl"
        del model,tok
        torch.cuda.empty_cache()
        print(json.dumps({"split":split,"model":label,"task_success":result["task_success_rate"],
                          "tool_accuracy":result["tool_correct_rate"],"args_exact":result["argument_exact_rate"],
                          "json_valid":result["json_valid_rate"],"generation_s":result["generation_s"]}),flush=True)
    with (output/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["model","count","task_success_rate","tool_correct_rate","argument_exact_rate",
                "argument_f1_rate","json_valid_rate","refusal_accuracy","clarification_accuracy","hallucination_rate",
                "generation_s"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for label,result in metrics.items():
            w.writerow({"model":label,"count":result["count"],
              **{k:result.get(k) for k in fields if k not in ("model","count")}})
    scored={}
    for label,path in predictions.items():
        scored[label]=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]
    comparisons=[]
    comparisons_to_run=[("lora_sft","lora_dpo"),("lora_dpo","lora_dpo_grpo"),
                        ("lora_sft","lora_dpo_grpo")]
    if "lora_dpo_sft_aux" in scored: comparisons_to_run.append(("lora_sft","lora_dpo_sft_aux"))
    if "lora_sft_grpo" in scored: comparisons_to_run.append(("lora_sft","lora_sft_grpo"))
    if 'lora_dpo_grpo_nonzero' in scored: comparisons_to_run.append(('lora_dpo','lora_dpo_grpo_nonzero'))
    for a,b in comparisons_to_run:
        xa={r["id"]:r["task_success"] for r in scored[a]}
        xb={r["id"]:r["task_success"] for r in scored[b]}
        if set(xa)!=set(xb): raise RuntimeError("paired prediction IDs differ")
        ids=sorted(xa)
        conversions={"a_fail_b_success":sum(xa[i]==0 and xb[i]==1 for i in ids),
            "a_success_b_fail":sum(xa[i]==1 and xb[i]==0 for i in ids),
            "both_success":sum(xa[i]==xb[i]==1 for i in ids),
            "both_fail":sum(xa[i]==xb[i]==0 for i in ids)}
        comparisons.append({"a":a,"b":b,**conversions,**bootstrap_diff([xa[i] for i in ids],[xb[i] for i in ids])})
    (output/"paired_bootstrap.json").write_text(json.dumps(comparisons,indent=2)+"\n",encoding="utf-8")
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    return metrics,comparisons


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",required=True)
    p.add_argument("--full",type=Path)
    p.add_argument("--lora",type=Path,required=True)
    p.add_argument("--dpo",type=Path,required=True)
    p.add_argument("--grpo",type=Path,required=True)
    p.add_argument("--grpo-nonzero",type=Path)
    p.add_argument("--aux",type=Path)
    p.add_argument("--sft-grpo",type=Path)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--split",choices=("development","confirmation","final_blind"),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--lock",type=Path)
    args=p.parse_args()
    if args.split=="final_blind":
        lock=json.loads(args.lock.read_text(encoding="utf-8")) if args.lock else {}
        required=set(requested_models(args))
        if args.aux: required.add("lora_dpo_sft_aux")
        if args.sft_grpo: required.add("lora_sft_grpo")
        if lock.get("final_models_locked") is not True or set(lock.get("models",{}))!=required:
            raise RuntimeError("Final Blind requires the complete model-selection lock")
    evaluate_split(args)

if __name__=="__main__": main()






