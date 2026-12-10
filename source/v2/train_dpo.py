"""Standard sigmoid DPO on T5 conditional sequence log probabilities."""

from __future__ import annotations

import copy
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F

from .evaluate import MAX_SOURCE_LEN, evaluate_predictions, generate, write_records
from .model_io import save_v2_adapter


def encode_preferences(tokenizer, batch: list[dict], device: str) -> tuple[dict, torch.Tensor]:
    prompts = [p["input"] for p in batch] * 2
    answers = [p["chosen"] for p in batch] + [p["rejected"] for p in batch]
    source = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    target = tokenizer(text_target=answers, padding=True, return_tensors="pt").to(device)
    if source.input_ids.shape[1] > MAX_SOURCE_LEN or target.input_ids.shape[1] > 128:
        raise ValueError("A preference exceeds the frozen source or target token budget")
    labels = target.input_ids.masked_fill(target.attention_mask == 0, -100)
    return dict(source), labels


def sum_target_logps(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Ignore target padding and sum log P(y_t | source, y_<t), including EOS."""
    mask = labels.ne(-100)
    target_ids = labels.masked_fill(~mask, 0)
    logps = F.log_softmax(logits.float(), dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return logps.masked_fill(~mask, 0).sum(dim=-1)


def conditional_logps(model, source: dict, labels: torch.Tensor, bf16: bool) -> torch.Tensor:
    # Passing labels makes T5 shift decoder inputs right. The logits already align with labels.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if bf16 else nullcontext():
        logits = model(**source, labels=labels, use_cache=False).logits
    return sum_target_logps(logits, labels)


def dpo_loss(policy: torch.Tensor, reference: torch.Tensor, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    better, worse = policy.chunk(2)
    ref_better, ref_worse = reference.detach().chunk(2)
    margin = beta * ((better - worse) - (ref_better - ref_worse))
    return -F.logsigmoid(margin).mean(), margin.detach()


def train_policy(reference, tokenizer, device: str, pairs: list[dict], validation: list[dict], orders: dict,
                 output: Path, sft_config: dict, *, seed: int, batch_size: int, beta: float, lr: float):
    output.mkdir()
    reference.requires_grad_(False).eval()
    policy = copy.deepcopy(reference).eval()
    active = {name: param for name, param in policy.named_parameters()
              if name.endswith((".lora_A", ".lora_B"))}
    if not active:
        raise ValueError("No LoRA parameters found in the policy")
    frozen = dict(reference.named_parameters())
    for name, param in active.items():
        if param.data_ptr() == frozen[name].data_ptr() or not torch.equal(param, frozen[name]):
            raise RuntimeError(f"Invalid initial policy/reference weights at {name}")
        param.requires_grad_(True)
    initial = {name: param.detach().clone() for name, param in active.items()}
    opt = torch.optim.AdamW(list(active.values()), lr=lr, weight_decay=0.0)
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    order = list(range(len(pairs)))
    random.Random(seed).shuffle(order)
    config = {**sft_config, "dpo": {"beta": beta, "lr": lr, "seed": seed, "epochs": 1,
        "batch_size": batch_size, "pairs": len(pairs), "bf16_autocast": bf16,
        "reference_frozen_sft": True, "dropout_active": False, "brace_embeddings_trained": False,
        "effective_updated_parameters": sum(p.numel() for p in active.values())}}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    started = time.perf_counter()
    loss_sum = preferred = ties = 0.0
    with (output / "train_log.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        for step, start in enumerate(range(0, len(order), batch_size), 1):
            batch = [pairs[i] for i in order[start:start + batch_size]]
            source, labels = encode_preferences(tokenizer, batch, device)
            with torch.no_grad():
                reference_scores = conditional_logps(reference, source, labels, bf16)
            opt.zero_grad(set_to_none=True)
            scores = conditional_logps(policy, source, labels, bf16)
            loss, margin = dpo_loss(scores, reference_scores, beta)
            if step == 1 and (not torch.equal(scores.detach(), reference_scores)
                              or not torch.isclose(loss.detach(), loss.new_tensor(0.6931471805599453))):
                raise RuntimeError("Initial policy and reference log probabilities differ")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(list(active.values()), 1.0, error_if_nonfinite=True)
            opt.step()
            wins = int((margin > 0).sum())
            equal = int((margin == 0).sum())
            loss_sum += loss.item() * len(batch)
            preferred += wins
            ties += equal
            entry = {"step": step, "pairs": len(batch), "loss": loss.item(), "preference_accuracy": wins / len(batch),
                     "ties": equal, "mean_margin": margin.mean().item(), "grad_norm": grad_norm.item()}
            log.write(json.dumps(entry) + "\n")
            if step == 1 or step % 20 == 0:
                print(output.name, json.dumps(entry), flush=True)
    changed = sum(not torch.equal(p, initial[name]) for name, p in active.items())
    if not changed or any(frozen[n].grad is not None or not torch.equal(frozen[n], b) for n, b in initial.items()):
        raise RuntimeError("DPO failed to update the policy or changed the reference")
    if not torch.equal(policy.get_input_embeddings().weight, reference.get_input_embeddings().weight):
        raise RuntimeError("The policy's frozen embeddings drifted")
    summary = {"steps": step, "training_s": round(time.perf_counter() - started, 3),
               "mean_loss": loss_sum / len(pairs), "preference_accuracy": preferred / len(pairs),
               "tie_rate": ties / len(pairs), "changed_lora_tensors": changed,
               "peak_torch_allocated_mib_policy_and_ref": (torch.cuda.max_memory_allocated() / 2**20
                                                            if device == "cuda" else None)}
    save_v2_adapter(policy, tokenizer, output / "adapter", config, sft_config["base_vocab_size"])
    texts, seconds = generate(policy, tokenizer, device, [r["input"] for r in validation], 16)
    metrics, records = evaluate_predictions(validation, texts, orders, seconds)
    write_records(output / "validation_in_memory", metrics, records)
    summary["validation_task_success_rate"] = metrics["task_success_rate"]
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(output.name, json.dumps(summary), flush=True)
