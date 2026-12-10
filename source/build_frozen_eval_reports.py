from __future__ import annotations
import csv, json, random
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODELS={"base":"Base","lora_sft":"LoRA SFT","lora_dpo":"LoRA + DPO",
 "lora_dpo_grpo":"DPO + GRPO (Dev-selected step 0)",
 "lora_dpo_grpo_nonzero":"DPO + GRPO (best trained nonzero step)",
 "lora_dpo_sft_aux":"DPO + SFT auxiliary loss",
 "lora_sft_grpo":"SFT + GRPO (best trained nonzero step)"}
PAIRS=[("base","lora_sft"),("lora_sft","lora_dpo"),("lora_dpo","lora_dpo_grpo"),
 ("lora_dpo","lora_dpo_grpo_nonzero"),("lora_sft","lora_dpo_grpo_nonzero"),
 ("lora_sft","lora_dpo_sft_aux"),("lora_sft","lora_sft_grpo")]
SPLITS={"confirmation":"confirmation_locked_20261210","final_blind":"final_blind_locked_20261210"}
OUT=ROOT/"metrics"; OUT.mkdir(exist_ok=True)

def quantile(sorted_values,p):
    x=p*(len(sorted_values)-1); lo=int(x); hi=min(lo+1,len(sorted_values)-1); f=x-lo
    return sorted_values[lo]*(1-f)+sorted_values[hi]*f

def paired_bootstrap(a,b,seed=42,repeats=10000):
    aa={r["id"]:int(r["task_success"]) for r in a}; bb={r["id"]:int(r["task_success"]) for r in b}
    if aa.keys()!=bb.keys(): raise ValueError("Paired prediction IDs differ")
    ids=sorted(aa); delta=[bb[i]-aa[i] for i in ids]; n=len(ids)
    rng=random.Random(seed); samples=[]
    for _ in range(repeats): samples.append(sum(delta[rng.randrange(n)] for _ in range(n))/n)
    samples.sort()
    return {"difference_b_minus_a":sum(delta)/n,"ci95_low":quantile(samples,.025),"ci95_high":quantile(samples,.975),"bootstrap_repeats":repeats,"seed":seed}

def read_predictions(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]

metric_rows=[]; comparison_rows=[]
for split,folder in SPLITS.items():
    root=ROOT/"predictions"/folder
    if not (root/"metrics.json").exists(): continue
    metrics=json.loads((root/"metrics.json").read_text(encoding="utf-8"))
    preds={k:read_predictions(root/k/"predictions.jsonl") for k in metrics}
    for model,m in metrics.items():
        c=m["counts"]
        row={"split":split,"model":model,"status":"evaluated","n":m["count"]}
        mapping={"task_success":"task_success","intent_accuracy":"intent_correct","tool_accuracy":"tool_correct","argument_exact":"argument_exact","argument_f1":"argument_f1","json_valid":"json_valid","hallucination":"hallucination"}
        for outkey,inkey in mapping.items():
            d=c[inkey]; row[outkey+"_count"]=d["numerator"]; row[outkey+"_denominator"]=d["denominator"]; row[outkey+"_rate"]=d["rate"]
        row.update({"refusal_count":m["refusal_correct"],"refusal_denominator":m["refusal_n"],"refusal_accuracy":m["refusal_accuracy"],"clarification_count":m["clarification_correct"],"clarification_denominator":m["clarification_n"],"clarification_accuracy":m["clarification_accuracy"],"generation_seconds":m["generation_s"],"mean_generation_seconds_per_sample":m["generation_s"]/m["count"]})
        metric_rows.append(row)
    metric_rows.append({"split":split,"model":"full_sft","status":"not_available: checkpoint missing; not retrained","n":0})
    available=set(metrics)
    for ai,(a,b) in enumerate(PAIRS):
        if a not in available or b not in available: continue
        xa={r["id"]:r for r in preds[a]}; xb={r["id"]:r for r in preds[b]}; ids=sorted(xa)
        av=[int(xa[i]["task_success"]) for i in ids]; bv=[int(xb[i]["task_success"]) for i in ids]
        same_raw=sum(xa[i].get("raw_prediction")==xb[i].get("raw_prediction") for i in ids)
        same_task_diff_raw=sum(xa[i]["task_success"]==xb[i]["task_success"] and xa[i].get("raw_prediction")!=xb[i].get("raw_prediction") for i in ids)
        conv={"a_fail_b_success":sum(av[j]==0 and bv[j]==1 for j in range(len(ids))),"a_success_b_fail":sum(av[j]==1 and bv[j]==0 for j in range(len(ids))),"both_success":sum(av[j]==bv[j]==1 for j in range(len(ids))),"both_fail":sum(av[j]==bv[j]==0 for j in range(len(ids))),"same_raw_output":same_raw,"different_raw_same_task":same_task_diff_raw}
        comparison_rows.append({"split":split,"a":a,"b":b,"n":len(ids),**conv,**paired_bootstrap(xa.values(),xb.values(),seed=42+ai)})

if metric_rows:
    with (OUT/"frozen_split_model_metrics_20261210.csv").open("w",newline="",encoding="utf-8") as f:
        fields=list(dict.fromkeys(k for r in metric_rows for k in r)); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(metric_rows)
if comparison_rows:
    with (OUT/"frozen_split_paired_comparisons_20261210.csv").open("w",newline="",encoding="utf-8") as f:
        fields=list(dict.fromkeys(k for r in comparison_rows for k in r)); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(comparison_rows)

# Export only actual Final Blind rows; selection is deterministic and descriptive, never fed back to training.
blind=ROOT/"predictions"/SPLITS["final_blind"]
if (blind/"metrics.json").exists():
    labels=[x for x in MODELS if (blind/x/"predictions.jsonl").exists()]
    by={k:{r["id"]:r for r in read_predictions(blind/k/"predictions.jsonl")} for k in labels}
    ids=sorted(next(iter(by.values())).keys()); selected=[]
    def add(i,reason):
        if i not in selected: selected.append(i); reasons[i]=reason
    reasons={}
    # Fixed transition/error strata, with up to 3 examples per available category.
    predicates=[("base_fail_lora_sft_success",lambda i:by["base"][i]["task_success"]==0 and by["lora_sft"][i]["task_success"]==1),
      ("base_fail_dpo_success",lambda i:by["base"][i]["task_success"]==0 and by["lora_dpo"][i]["task_success"]==1),
      ("sft_success_dpo_fail",lambda i:by["lora_sft"][i]["task_success"]==1 and by["lora_dpo"][i]["task_success"]==0),
      ("sft_fail_dpo_success",lambda i:by["lora_sft"][i]["task_success"]==0 and by["lora_dpo"][i]["task_success"]==1),
      ("all_primary_fail",lambda i:all(by[k][i]["task_success"]==0 for k in ("base","lora_sft","lora_dpo","lora_dpo_grpo"))),
      ("wrong_tool_or_intent",lambda i:any(by[k][i].get("error") in ("wrong_tool","wrong_intent","unknown_intent") for k in by)),
      ("argument_error",lambda i:any(by[k][i].get("error")=="wrong_arguments" for k in by)),
      ("format_error",lambda i:any(not by[k][i].get("json_valid",0) for k in by)),
      ("clarification_case",lambda i:by["lora_sft"][i].get("gold_tool")=="request_clarification"),
      ("refusal_case",lambda i:by["lora_sft"][i].get("gold_tool")=="refuse_request")]
    for label,predicate in predicates:
        found=[i for i in ids if predicate(i) and i not in selected]
        for i in found[:3]: add(i,label)
    # Fill to at least 20 (or all available if fewer) with differing model outputs, then remaining failures.
    fill=[i for i in ids if any(by[k][i]["task_success"]==0 for k in by) and i not in selected]
    fill+= [i for i in ids if len({by[k][i].get("raw_prediction") for k in by})>1 and i not in selected and i not in fill]
    for i in fill:
        if len(selected)>=30: break
        add(i,"additional_actual_failure_or_disagreement")
    for i in ids:
        if len(selected)>=20: break
        if i not in selected: add(i,"additional_actual_case")
    case_rows=[]
    for i in selected[:30]:
        base=by[labels[0]][i]; row={"id":i,"selection_stratum":reasons[i],"scenario":base.get("scenario"),"request":base.get("request"),"gold_json":base.get("target")}
        for k in labels:
            r=by[k][i]
            for field in ("raw_prediction","prediction","task_success","intent_correct","tool_correct","argument_exact","json_valid","hallucination","error"):
                row[f"{k}_{field}"]=r.get(field)
        case_rows.append(row)
    with (ROOT/"reports"/"final_blind_casebook_20261210.csv").open("w",newline="",encoding="utf-8-sig") as f:
        fields=list(dict.fromkeys(k for r in case_rows for k in r)); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(case_rows)
    counts={name:sum(1 for i in ids if pred(i)) for name,pred in predicates}
    text=["# Final Blind 实际案例与失败类型统计","",f"导出 {len(case_rows)} 条真实预测案例；选择规则只用于报告展示，不用于模型选择。","", "## 可观测案例数量",""]
    text += [f"- {name}: {count}" for name,count in counts.items()]
    text += ["", "详细请求、gold JSON、各模型原始输出和评分列见 `reports/final_blind_casebook_20261210.csv`。若某类案例数为0，保留为0，不构造案例。"]
    (ROOT/"reports"/"final_blind_failure_cases_20261210.md").write_text("\n".join(text),encoding="utf-8")
print("generated frozen split comparison and available casebook")

