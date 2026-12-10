from __future__ import annotations
import csv, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNS=("grpo_dpo_smoke_nested_fix","grpo_dpo_lr3e7_t1p2_g8_30","grpo_sft_lr3e7_t1p2_g8_20")
OUT=ROOT/"metrics"; OUT.mkdir(exist_ok=True)
step_fields=("task_success","intent_correct","tool_correct","argument_exact","json_valid","hallucination","refusal","clarification")
step_rows=[]; summary_rows=[]; curve_rows=[]
for name in RUNS:
    p=ROOT/"runs"/name
    s=json.loads((p/"summary.json").read_text(encoding="utf-8"))
    for m in s["validation"]:
        c=m["counts"]
        row={"run":name,"step":m["step"],"n":m["count"]}
        for key in step_fields:
            d=c[key]
            row[key+"_correct_or_count"]=d["numerator"]
            row[key+"_denominator"]=d["denominator"]
            row[key+"_rate"]=d["rate"]
        row.update({"generation_seconds":m["generation_s"],"selected_by_development":m["step"]==s["selected_step"]})
        step_rows.append(row)
    init=json.loads((p/"initialization_check.json").read_text(encoding="utf-8"))
    h=json.loads((p/"trainer_log_history.json").read_text(encoding="utf-8"))
    train_runtime=next((x.get("train_runtime") for x in reversed(h) if "train_runtime" in x),None)
    for x in h:
        if "step" not in x or "loss" not in x: continue
        curve_rows.append({"run":name,"step":x.get("step"),"loss":x.get("loss"),"grad_norm":x.get("grad_norm"),"learning_rate":x.get("learning_rate"),"reward_mean":x.get("rewards/support_composite_reward/mean",x.get("reward")),"reward_std":x.get("rewards/support_composite_reward/std",x.get("reward_std")),"zero_variance_fraction":x.get("frac_reward_zero_std"),"kl":x.get("kl"),"policy_entropy":x.get("policy_entropy"),"mean_completion_length":x.get("completions/mean_length"),"clipped_ratio":x.get("completions/clipped_ratio")})
    nonzero=[x for x in s["validation"] if x["step"]>0]
    best_trained=max(nonzero,key=lambda x:(x["task_success_rate"],x["tool_correct_rate"],x["argument_exact_rate"],x["json_valid_rate"],-x["step"])) if nonzero else None
    summary_rows.append({"run":name,"source_checkpoint":s["source_checkpoint"],"selected_step_development":s["selected_step"],"best_nonzero_step_development":best_trained["step"] if best_trained else None,"selected_task_success":s["selected_validation"]["task_success_rate"],"train_wall_seconds_including_initial_eval":s["train_seconds"],"trainer_train_runtime_seconds":train_runtime,"peak_allocated_mib":s["peak_allocated_mib"],"peak_reserved_mib":s["peak_reserved_mib"],"trainable_parameter_elements":init.get("trainable_parameter_elements"),"frozen_dpo_lora_parameters":init.get("frozen_dpo_lora_parameters"),"reward_groups":s["reward_groups"]["groups"],"zero_variance_groups":s["reward_groups"]["zero_variance_groups"],"zero_variance_fraction":s["reward_groups"]["zero_variance_fraction"],"num_generations":s["num_generations"],"temperature":s["temperature"],"learning_rate":s["lr"],"beta":s["beta"]})
for filename,rows in (("grpo_development_steps_20261210.csv",step_rows),("grpo_run_summary_20261210.csv",summary_rows),("grpo_training_curves_20261210.csv",curve_rows)):
    with (OUT/filename).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote",OUT/"grpo_development_steps_20261210.csv",OUT/"grpo_run_summary_20261210.csv")


