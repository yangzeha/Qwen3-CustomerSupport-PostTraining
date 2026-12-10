"""TRL GRPO fine-tuning for Qwen3 support tool-call generation.

The DPO adapter is merged into a frozen base before a fresh PEFT adapter is
attached. Disabling that fresh adapter therefore gives TRL an exact reference
policy equal to the selected DPO policy at step zero.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from trl.trainer.utils import selective_log_softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_model import FUNCTIONS, SYSTEM, qwen_prefix
from final_t5.evaluate import evaluate_predictions
from lora import LoRALinear
from run_sft import checked_data, dump, evaluate, load_checkpoint, read_rows
from reward_functions.support_rewards import SupportReward, group_diagnostics


def merge_custom_adapter(model):
    """Merge custom LoRA deltas into their frozen linear bases in place."""
    wrappers = [(name, module) for name, module in model.named_modules()
                if isinstance(module, LoRALinear)]
    if not wrappers:
        raise ValueError("No custom LoRA modules found in the selected adapter")
    with torch.no_grad():
        for name, module in wrappers:
            module.base.weight.add_(module.lora_B @ module.lora_A,
                                    alpha=float(module.scaling))
    for name, module in reversed(wrappers):
        parent_name, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), leaf, module.base)
    return [name for name, _ in wrappers]


def make_prompt(tokenizer, row):
    messages = [{"role":"system","content":SYSTEM},{"role":"user","content":row["request"]}]
    text = tokenizer.apply_chat_template(messages, tools=FUNCTIONS,
        add_generation_prompt=True, enable_thinking=False, tokenize=False)
    ids = tokenizer(text, add_special_tokens=False).input_ids
    expected = qwen_prefix(tokenizer, row)
    if list(ids) != list(expected):
        raise RuntimeError("TRL text prompt tokenization differs from the validated SFT prompt")
    return text


def trainer_dataset(tokenizer, rows):
    records = []
    for row in rows:
        records.append({
            "prompt": make_prompt(tokenizer, row),
            "row_id": str(row["id"]), "request": row["request"],
            "scenario": row["scenario"], "template_family": row["template_family"],
            "target": row["target"],
            "intent": row["intent"], "tool": row["tool"],
            "arguments_json": json.dumps(row["arguments"], sort_keys=True),
            "tool_result_json": json.dumps(row["tool_result"], sort_keys=True),
            "final_answer": row["final_answer"],
        })
    return Dataset.from_list(records)


class EntropyGRPOTrainer(GRPOTrainer):
    """Keep TRL's GRPO loss while recording exact temperature-scaled entropy."""
    def __init__(self, *args, **kwargs):
        self._entropy_values = []
        super().__init__(*args, **kwargs)

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
        batch_size = batch_size or input_ids.size(0)
        all_logps = []
        for i in range(0, input_ids.size(0), batch_size):
            ids = input_ids[i:i+batch_size]
            mask = attention_mask[i:i+batch_size]
            logits = model(input_ids=ids, attention_mask=mask,
                           logits_to_keep=logits_to_keep+1).logits[:, :-1, :]
            logits = logits / self.temperature
            token_ids = ids[:, -logits_to_keep:]
            all_logps.append(selective_log_softmax(logits, token_ids))
            if torch.is_grad_enabled() and model.training:
                with torch.no_grad():
                    z = logits.detach().float()
                    log_z = torch.logsumexp(z, dim=-1)
                    expected_z = (torch.softmax(z, dim=-1) * z).sum(dim=-1)
                    entropy = log_z - expected_z
                    completion_mask = mask[:, -logits_to_keep:].to(entropy.dtype)
                    denom = completion_mask.sum().clamp(min=1)
                    self._entropy_values.append(float(
                        ((entropy * completion_mask).sum() / denom).cpu()))
        return torch.cat(all_logps, dim=0)

    def log(self, logs, start_time=None):
        if self._entropy_values:
            logs["policy_entropy"] = sum(self._entropy_values) / len(self._entropy_values)
            self._entropy_values.clear()
        return super().log(logs, start_time)


class DevelopmentCallback(TrainerCallback):
    def __init__(self, tokenizer, rows, orders, output, eval_steps):
        self.tokenizer, self.rows, self.orders = tokenizer, rows, orders
        self.output, self.eval_steps = Path(output), set(eval_steps)
        self.history = []

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step not in self.eval_steps or model is None:
            return control
        was_training = model.training
        folder = self.output / f"step_{state.global_step:04d}"
        metrics = evaluate(model, self.tokenizer, "qwen", self.rows, self.orders,
                           batch=16, path=folder, loss=False)
        self.history.append({"step":state.global_step, **metrics})
        with (self.output / "development_metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step":state.global_step, **metrics})+"\n")
        model.train(was_training)
        return control


def assert_reference_initialization(trainer, merged_logits, test_ids, test_mask):
    model = trainer.model
    if hasattr(model, "module"):
        model = model.module
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        policy = model(input_ids=test_ids, attention_mask=test_mask).logits[:, -1, :]
        with model.disable_adapter():
            reference = model(input_ids=test_ids, attention_mask=test_mask).logits[:, -1, :]
    diff_policy = float((policy.float()-merged_logits.float()).abs().max())
    diff_reference = float((reference.float()-merged_logits.float()).abs().max())
    if diff_policy > 3e-3 or diff_reference > 3e-3:
        raise RuntimeError(f"Step-zero policy/reference mismatch: {diff_policy}, {diff_reference}")
    trainable = [(n,p.numel()) for n,p in model.named_parameters() if p.requires_grad]
    expected = [(n,k) for n,k in trainable if ".base.lora_A." in n or ".base.lora_B." in n]
    if not trainable or len(expected) != len(trainable):
        raise RuntimeError(f"Unexpected trainable parameters: {trainable[:10]}")
    old_custom_trainable = [n for n,p in model.named_parameters()
                            if p.requires_grad and (n.endswith(".lora_A") or n.endswith(".lora_B"))]
    if old_custom_trainable:
        raise RuntimeError(f"The frozen DPO adapter unexpectedly became trainable: {old_custom_trainable[:5]}")
    return {"policy_max_abs_logit_diff":diff_policy,
            "disabled_adapter_reference_max_abs_logit_diff":diff_reference,
            "trainable_parameter_names":len(trainable),
            "trainable_parameter_elements":sum(n for _,n in trainable),
            "trainable_only_new_lora":True,
            "frozen_dpo_custom_lora":True}


def build_group_advantages(reward_path, out_path, group_size):
    rows = [json.loads(s) for s in Path(reward_path).read_text(encoding="utf-8").splitlines() if s]
    if len(rows) % group_size:
        raise ValueError(f"{len(rows)} rewards not divisible by group size {group_size}")
    flat = []
    for i in range(0, len(rows), group_size):
        group = rows[i:i+group_size]
        values = torch.tensor([r["total"] for r in group], dtype=torch.float32)
        std = values.std(unbiased=True)
        denom = float(std) + 1e-4
        mean = float(values.mean())
        for r, reward in zip(group, values.tolist()):
            flat.append({"group":i//group_size,"id":r["id"],"reward":reward,
                         "group_mean":mean,"group_std_sample":float(std),
                         "advantage":(reward-mean)/denom,"zero_variance":bool(std < 1e-12)})
    Path(out_path).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in flat),encoding="utf-8")
    return {"completion_count":len(rows),"group_size":group_size,
            **group_diagnostics([r["total"] for r in rows],group_size)}


def run(args):
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    project, source = args.project.resolve(), args.source.resolve()
    sys.path.insert(0,str(source))
    data = args.data.resolve()
    rows = read_rows(checked_data(data,"train.jsonl"))
    development = read_rows(checked_data(data,"development.jsonl"))
    orders = json.loads(checked_data(data,"orders.json").read_text(encoding="utf-8"))
    tok, custom_model = load_checkpoint(args.base,"qwen",args.checkpoint)
    sel = json.loads((args.checkpoint/"selection.json").read_text(encoding="utf-8"))
    prompt_ids = torch.tensor([qwen_prefix(tok,rows[0])],device="cuda")
    prompt_mask = torch.ones_like(prompt_ids)
    custom_model.eval()
    # Keep the selected DPO custom-LoRA modules in place. The fresh trainable
    # PEFT LoRA will be attached to each wrapped linear's inner .base module,
    # avoiding even small output changes from materializing a merged weight.
    with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
        reference_start_logits = custom_model(input_ids=prompt_ids,attention_mask=prompt_mask).logits[:,-1,:].float()

    # Each listed path points to the frozen nn.Linear held inside a custom
    # DPO LoRALinear wrapper; the old adapter remains active as the base policy.
    target_modules = [name + ".base" for name in sel["targets"]]
    peft_config = LoraConfig(r=args.rank,lora_alpha=2*args.rank,lora_dropout=.05,
                             bias="none",task_type="CAUSAL_LM",target_modules=target_modules)
    prompt_source = trainer_dataset(tok,rows)
    reward_path = args.output/"rollout_rewards.jsonl"
    reward = SupportReward(orders,reward_path)
    development_callback = DevelopmentCallback(tok,development,orders,args.predictions,args.eval_steps)
    callbacks = [development_callback]
    run_config = GRPOConfig(
        output_dir=str(args.output/"trainer"),
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=.05,
        per_device_train_batch_size=4, gradient_accumulation_steps=1,
        generation_batch_size=args.num_generations*4, num_generations=args.num_generations,
        max_completion_length=128, temperature=args.temperature, top_p=.9,
        beta=args.beta, max_steps=args.steps, logging_steps=1,
        save_strategy="steps", save_steps=10, save_total_limit=None,
        eval_strategy="no", bf16=True, fp16=False, gradient_checkpointing=True,
        optim="adamw_torch", report_to="none", remove_unused_columns=False,
        seed=args.seed, data_seed=args.seed, use_vllm=False,
        scale_rewards=True, loss_type="grpo", log_completions=False,
    )
    torch.cuda.reset_peak_memory_stats()
    before_params = sum(p.numel() for p in custom_model.parameters())
    start = time.perf_counter()
    trainer = EntropyGRPOTrainer(model=custom_model,reward_funcs=reward,args=run_config,
        train_dataset=prompt_source,processing_class=tok,peft_config=peft_config,
        callbacks=callbacks)
    # PEFT marks parameters whose names contain "lora_" trainable. The retained
    # custom DPO adapter uses the same suffix, so explicitly freeze that prior
    # adapter before the Trainer builds its optimizer.
    frozen_dpo_parameters = 0
    for name, parameter in trainer.model.named_parameters():
        if name.endswith((".lora_A", ".lora_B")):
            parameter.requires_grad_(False)
            frozen_dpo_parameters += parameter.numel()
    check = assert_reference_initialization(trainer,reference_start_logits,prompt_ids,prompt_mask)
    check.update({"dpo_custom_adapter_preserved_unmerged":True,
                  "frozen_dpo_lora_parameters":frozen_dpo_parameters,
                  "dpo_selection_scope":sel["scope"],
                  "grpo_target_modules":target_modules,"reference":"selected DPO checkpoint with only the new PEFT adapter disabled",
                  "starting_policy_parameters":before_params})
    dump(args.output/"initialization_check.json",check)
    trainer.save_model(str(args.output/"step_000"))
    tok.save_pretrained(args.output/"step_000")
    initial = evaluate(trainer.model,tok,"qwen",development,orders,16,
                       args.predictions/"step_000",loss=False)
    development_callback.history.append({"step":0,**initial})
    trainer.model.train()
    trainer.train()
    train_s = time.perf_counter()-start
    trainer.save_model(str(args.output/"adapter"))
    tok.save_pretrained(args.output/"adapter")
    trainer.state.save_to_json(str(args.output/"trainer_state.json"))
    history = trainer.state.log_history
    (args.output/"trainer_log_history.json").write_text(json.dumps(history,indent=2)+"\n",encoding="utf-8")
    advantage_stats=build_group_advantages(reward_path,args.output/"group_advantages.jsonl",args.num_generations)
    summary={"source_checkpoint":str(args.checkpoint),"steps":args.steps,"seed":args.seed,
      "generation_batch_size":args.num_generations*4,
      "num_generations":args.num_generations,"temperature":args.temperature,"beta":args.beta,
      "lr":args.lr,"train_seconds":train_s,"peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
      "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,"validation":development_callback.history,
      "reward_groups":advantage_stats,"selected_step":None,
      "new_peft_target_modules":target_modules,
      "reference_recipe":"load base -> load source custom DPO LoRA -> attach new PEFT LoRA to inner .base linears; disable only new adapter for reference"}
    candidates=list(development_callback.history)
    best=max(candidates,key=lambda x:(x["task_success_rate"],x["json_valid_rate"],-x["step"]))
    selected_step=best["step"]
    source_dir=(args.output/"step_000" if selected_step==0 else
                args.output/"trainer"/f"checkpoint-{selected_step}")
    for filename in ("adapter_model.safetensors","adapter_model.bin"):
        source_file=source_dir/filename
        if source_file.exists():
            shutil.copy2(source_file,args.output/"adapter"/filename)
            break
    else:
        raise FileNotFoundError(f"No adapter weights in selected checkpoint {source_dir}")
    summary["selected_step"]=selected_step
    summary["selected_validation"]=best
    dump(args.output/"summary.json",summary)
    dump(args.output/"run_config.json",{"trl_version":"0.19.1","transformers_version":"4.52.4",
       "reward_weights":{**{"decision":.45,"tool":.25,"arguments":.25,"format":.05},"safety":.10},
       "non_applicable_components":"Tool and arguments are zero for clarify/refuse; decision/format weights renormalized .90/.10"})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--base",required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--steps",type=int,default=50)
    p.add_argument("--num-generations",type=int,default=4)
    p.add_argument("--temperature",type=float,default=.7)
    p.add_argument("--beta",type=float,default=.02)
    p.add_argument("--lr",type=float,default=1e-6)
    p.add_argument("--rank",type=int,default=32)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--eval-steps",type=int,nargs="+",default=[10,30,50])
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    args.predictions.mkdir(parents=True,exist_ok=False)
    run(args)

if __name__=="__main__": main()
