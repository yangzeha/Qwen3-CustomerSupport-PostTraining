"""Select the LoRA SFT run using Development metrics only."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--project",type=Path,required=True)
    a=p.parse_args(); root=a.project.resolve()
    names=("qkvo_r32_lr1e4","qkvo_r64_lr1e4","qkvo_r128_lr1e4",
           "qkvo_r64_lr5e5","attention_ffn_r64_lr1e4","sft_qkvo_r32_3ep")
    candidates=[]
    for name in names:
        run=root/"runs"/name
        summary=json.loads((run/"summary.json").read_text(encoding="utf-8"))
        summary=json.loads((run/"summary.json").read_text(encoding="utf-8"))
        # Compare each run at the checkpoint actually selected by that run's
        # validation rule, rather than accidentally reading epoch 1 for all.
        epoch=int(summary.get("epoch", 1))
        metrics=json.loads((run/f"validation_epoch_{epoch:02d}"/"metrics.json").read_text(encoding="utf-8"))
        checkpoint=Path(summary["checkpoint"])
        if not checkpoint.is_absolute(): checkpoint=run/checkpoint
        candidates.append({"name":name,"checkpoint":str(checkpoint),
            "selection":json.loads((checkpoint/"selection.json").read_text(encoding="utf-8")),
            "development":metrics,"summary":summary})
    # Predeclared lexicographic order: task success, tool correctness, exact
    # arguments, JSON validity, then lower completion-token loss.
    def key(x):
        m=x["development"]
        return (m["task_success_rate"],m["tool_correct_rate"],m["argument_exact_rate"],
                m["json_valid_rate"],-m["completion_token_loss"])
    best=max(candidates,key=key)
    destination=root/"adapters"/"lora_sft_final"
    if destination.exists(): raise FileExistsError(destination)
    shutil.copytree(best["checkpoint"],destination)
    result={"selection_split":"development","selection_rule":[
        "task_success_rate","tool_correct_rate","argument_exact_rate",
        "json_valid_rate","lower_completion_token_loss"],
        "final_blind_read":False,"confirmation_read":False,
        "selected_name":best["name"],"selected_checkpoint":str(destination),
        "selected_config":best["selection"],"selected_metrics":best["development"],
        "adapter_sha256":sha(destination/"adapter.safetensors"),
        "candidates":[{"name":x["name"],"checkpoint":x["checkpoint"],
                       "metrics":x["development"],"selection":x["selection"]} for x in candidates]}
    (root/"reports"/"sft_final_selection.json").write_text(
        json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"selected":best["name"],"metrics":best["development"],
                      "adapter_sha256":result["adapter_sha256"]},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
