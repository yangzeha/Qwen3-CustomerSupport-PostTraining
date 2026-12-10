"""Train-only preference mining and standard DPO for either model architecture."""
import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import random
import re
import time

import torch
from torch.nn import functional as F

from comparison_model import encode, generate, qwen_answer
from final_t5.evaluate import TOOLS, score_one
from run_sft import checked_data, completion_loss, dump, evaluate, load_checkpoint, read_rows, save_checkpoint, stamp, stream_rows

SEED = 42


def arrays(model, enc, arch):
    """Target-token logps, including EOS, using each architecture's shift convention."""
    labels = enc["labels"]
    if arch == "t5":
        logits = model(**enc, use_cache=False).logits
        chosen = labels.ne(-100)
        batch = chosen.nonzero(as_tuple=True)[0]
        scores = logits[chosen].float()
        tokens = labels[chosen]
    else:
        trunk = model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        targets = labels[:, 1:]
        chosen = targets.ne(-100)
        batch = chosen.nonzero(as_tuple=True)[0]
        scores = model.lm_head(trunk.last_hidden_state[:, :-1][chosen]).float()
        tokens = targets[chosen]
    lp = -F.cross_entropy(scores, tokens, reduction="none")
    seq = lp.new_zeros(labels.shape[0]).scatter_add(0, batch, lp)
    lengths = seq.new_zeros(labels.shape[0]).scatter_add(0, batch, torch.ones_like(lp))
    return seq, lengths


def rule_negative(row, rng, variant):
    c = json.loads(row["target"])
    if variant == "tool":
        ordinary = ["order_query", "logistics_query", "refund_check", "cancel_request"]
        if row["intent"] in ordinary:
            other = rng.choice([k for k in ordinary if k != row["intent"]])
            args = c["arguments"]
        else:
            other = "refusal" if row["intent"] == "clarification" else "clarification"
            args = {"reason": "unsupported_operation" if other == "refusal" else "ambiguous_intent"}
        c = {"intent": other, "tool": TOOLS[other], "arguments": args}
    else:
        if "order_id" in c["arguments"]:
            old = c["arguments"]["order_id"]
            alternatives = [x for x in re.findall(r"ORD[1-4]\d{5}", row["request"]) if x != old]
            val = alternatives[0] if alternatives else old[:-1] + str((int(old[-1]) + 1) % 10)
            c["arguments"]["order_id"] = val
        elif c["intent"] == "refusal":
            c = {"intent": "clarification", "tool": "request_clarification", "arguments": {"reason": "missing_order_id"}}
        else:
            reason = c["arguments"]["reason"]
            c["arguments"]["reason"] = "ambiguous_intent" if reason == "missing_order_id" else "missing_order_id"
    return json.dumps(c, ensure_ascii=False, separators=(",", ":"))


def build_pairs(model, tokenizer, arch, train, orders, budget, out):
    assert all(row["split"] == "train" for row in train)
    rng = random.Random(SEED)
    rows = list(train)
    rng.shuffle(rows)
    rows.sort(key=lambda row: row["scenario"])
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scenario"]].append(row)
    mining_set = [row for group in grouped.values() for row in group[:200]]
    rng.shuffle(mining_set)
    records = []
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for offset in range(0, len(mining_set), 32):
            batch = mining_set[offset:offset+32]
            raw, parsed = generate(model, tokenizer, batch, arch)
            for row, raw_output, prediction in zip(batch, raw, parsed):
                result = score_one(row, prediction, orders)
                records.append({"id": row["id"], "prediction": prediction, "raw": raw_output,
                                "error": result["error"], "scenario": row["scenario"]})
    stream_rows(out / "train_rollouts.jsonl", records)
    real = {r["id"]: r for r in records if r["error"] != "ok"}
    row_map = {r["id"]:r for r in mining_set}
    by_error = defaultdict(list)
    for key, roll in real.items():
        by_error[(roll["scenario"], roll["error"])].append(key)
    ordered = []
    for layer in range(max(map(len, by_error.values()), default=0)):
        for key in sorted(by_error):
            if layer < len(by_error[key]):
                ordered.append(by_error[key][layer])
    chosen_real = set(ordered[:budget])
    work = [row_map[k] for k in ordered[:budget]]
    shuffled = train[:]
    rng.shuffle(shuffled)
    work.extend([r for r in shuffled if r["id"] not in chosen_real][:budget-len(work)])
    pairs = []
    for i, row in enumerate(work):
        negative = real[row["id"]]["prediction"] if row["id"] in chosen_real else rule_negative(row, rng, ("tool","entity")[i%2])
        assert score_one(row, row["target"], orders)["task_success"], row["id"]
        bad = score_one(row, negative, orders)
        assert not bad["task_success"], row["id"]
        chosen_tokens = len(tokenizer.encode(qwen_answer(row["target"]), add_special_tokens=False)) + 1
        rejected_tokens = len(tokenizer.encode(qwen_answer(negative), add_special_tokens=False)) + 1
        pairs.append({"id": row["id"], "scenario": row["scenario"], "input": row["input"], "request": row["request"],
                      "target": row["target"], "rejected": negative, "error": bad["error"],
                      "source": "model_train_prediction" if row["id"] in chosen_real else "verified_rule",
                      "chosen_tokens": chosen_tokens, "rejected_tokens": rejected_tokens})
    assert len({p["id"] for p in pairs}) == len({p["input"] for p in pairs}) == len(pairs)
    rng.shuffle(pairs)
    stream_rows(out / "preference_train.jsonl", pairs)
    c_lengths=[p["chosen_tokens"] for p in pairs]
    r_lengths=[p["rejected_tokens"] for p in pairs]
    dump(out / "preference_audit.json", {"mined": len(records), "rollout_errors": dict(Counter(r["error"] for r in records)),
         "sources": dict(Counter(p["source"] for p in pairs)), "errors": dict(Counter(p["error"] for p in pairs)),
         "scenario": dict(Counter(p["scenario"] for p in pairs)), "verified_chosen": len(pairs),
         "verified_rejected": len(pairs), "split": "train",
         "unique_requests":len({p["input"] for p in pairs}),
         "chosen_tokens":{"mean":sum(c_lengths)/len(c_lengths),"min":min(c_lengths),"max":max(c_lengths)},
         "rejected_tokens":{"mean":sum(r_lengths)/len(r_lengths),"min":min(r_lengths),"max":max(r_lengths)},
         "absolute_length_difference_mean":sum(abs(a-b) for a,b in zip(c_lengths,r_lengths))/len(pairs),
         "format_failures_used":sum(p["error"] in {"invalid_json","json_not_object","top_level_schema"} for p in pairs)})
    return pairs


def train(args, tokenizer, policy, pairs, validation, orders, cfg):
    reference = copy.deepcopy(policy).requires_grad_(False).eval()
    policy.requires_grad_(False).eval()
    active = {name: p for name,p in policy.named_parameters() if name.endswith((".lora_A", ".lora_B"))}
    ref_weights = dict(reference.named_parameters())
    for name, p in active.items():
        if not torch.equal(p, ref_weights[name]) or p.data_ptr() == ref_weights[name].data_ptr():
            raise RuntimeError("Reference policy initialization differs")
        p.requires_grad_(True)
    baseline = evaluate(policy, tokenizer, args.arch, validation, orders, args.eval_batch, args.out / "validation_step_000")
    optimizer = torch.optim.AdamW(active.values(), lr=args.lr, weight_decay=0.)
    snapshots = []
    torch.cuda.reset_peak_memory_stats()
    clock = time.perf_counter()
    with (args.out / "steps.jsonl").open("x", buffering=1, encoding="utf-8") as stream:
        for step in range(1, args.steps+1):
            batch = pairs[(step-1)*args.batch:step*args.batch]
            examples = batch + [{**p, "target": p["rejected"]} for p in batch]
            enc = encode(tokenizer, examples, args.arch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                with torch.no_grad():
                    ref, _ = arrays(reference, enc, args.arch)
                logits, _ = arrays(policy, enc, args.arch)
            c, r = logits.chunk(2)
            rc, rr = ref.chunk(2)
            margin = (c-r) - (rc-rr)
            dpo_loss = -F.logsigmoid(args.beta * margin).mean()
            sft_loss = dpo_loss.new_zeros(())
            if args.sft_alpha:
                chosen_enc = encode(tokenizer, batch, args.arch)
                sft_loss = completion_loss(policy, chosen_enc, args.arch)
            loss = dpo_loss + args.sft_alpha * sft_loss
            if step == 1 and not torch.allclose(logits.detach(), ref, atol=1e-5, rtol=0):
                raise RuntimeError("Policy and Reference log probabilities differ at initialization")
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(active.values(), 1., error_if_nonfinite=True)
            optimizer.step()
            stream.write(json.dumps({"step": step, "loss":float(loss.detach()),
                                     "dpo_loss":float(dpo_loss.detach()), "sft_loss":float(sft_loss.detach()),
                                     "sft_alpha":args.sft_alpha, "grad_norm":float(gradient),
                                     "chosen_logp": float(c.detach().mean()), "rejected_logp": float(r.detach().mean()),
                                     "reference_chosen_logp":float(rc.mean()),"reference_rejected_logp":float(rr.mean()),
                                     "mean_preference_margin": float((c-r).detach().mean()),
                                     "absolute_preference_accuracy":float((c>r).float().mean()),
                                     "relative_preference_accuracy":float((margin>0).float().mean())})+"\n")
            if step % 20 == 0 or step == args.steps:
                name = f"step_{step:03}"
                m = evaluate(policy, tokenizer, args.arch, validation, orders, args.eval_batch, args.out / f"validation_{name}")
                path = args.out / name
                selection = {**cfg, "dpo_step": step, "dpo_beta": args.beta, "dpo_lr": args.lr,
                         "sft_auxiliary_alpha": args.sft_alpha,
                             "validation_success": m["task_success_rate"], "validation_loss": m["completion_token_loss"]}
                save_checkpoint(policy, tokenizer, path, selection)
                snapshots.append({"path":str(path), "step":step, "validation_success":m["task_success_rate"], "validation_loss":m["completion_token_loss"]})
                print("DPO", snapshots[-1], flush=True)
    assert all(x.grad is None for x in reference.parameters())
    assert any(not torch.equal(p, ref_weights[n]) for n,p in active.items())
    best = max(snapshots, key=lambda x: (x["validation_success"], -x["validation_loss"], -x["step"]))
    summary = {"step0_validation_success":baseline["task_success_rate"], "best_nonzero":best,
               "sft_checkpoint":str(args.checkpoint), "validation_preferred_checkpoint":best["path"] if
               best["validation_success"] > baseline["task_success_rate"] else str(args.checkpoint),
               "steps":args.steps, "beta":args.beta, "lr":args.lr, "batch":args.batch,
               "sft_auxiliary_alpha":args.sft_alpha, "seed":SEED,
               "effective_trainable_parameters":sum(p.numel() for p in active.values()),
               "wall_seconds_with_validation":time.perf_counter()-clock,
               "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
               "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20, "checkpoints":snapshots}
    dump(args.out / "summary.json", summary)
    stamp(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=("t5","qwen"), required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--beta", type=float, default=.3)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--sft-alpha", type=float, default=0.)
    p.add_argument("--pairs", type=Path,
                   help="Reuse a frozen Train-only preference_train.jsonl instead of mining new rollouts")
    args = p.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rows = read_rows(checked_data(args.data,"train.jsonl"))
    val = read_rows(checked_data(args.data,"development.jsonl"))
    orders = json.loads(checked_data(args.data,"orders.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((args.checkpoint / "selection.json").read_text(encoding="utf-8"))
    assert cfg["method"] == "lora"
    tokenizer, policy = load_checkpoint(args.base, args.arch, args.checkpoint)
    pairs = read_rows(args.pairs) if args.pairs else build_pairs(
        policy, tokenizer, args.arch, rows, orders, args.steps*args.batch, args.out)
    if len(pairs) < args.steps*args.batch:
        raise ValueError(f"Need at least {args.steps*args.batch} preference pairs, got {len(pairs)}")
    train(args, tokenizer, policy, pairs, val, orders, cfg)


if __name__ == "__main__":
    main()

