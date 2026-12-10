"""Balanced synthetic negatives, train rollouts, and an unseen final split."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

import torch

from .dpo_pairs import ERRORS, SEED, corrupt, failure_kind
from .evaluate import MAX_NEW_TOKENS, MAX_SOURCE_LEN, generate


FRESH_TEMPLATES = {
    "order_query": ("For purchase {id}, read its current status from the order record.",
                    "Has the store marked {id} as processed yet? I only want the order state."),
    "logistics_query": ("Tell me the transit and tracking details attached to purchase {id}.",
                        "Has the courier collected the package connected with {id}?"),
    "refund_check": ("Check the return-window eligibility for {id} before I decide what to do.",
                     "Tell me if the policy permits money back for {id}. I am only asking for an assessment."),
    "cancel_request": ("Please go ahead and cancel the outstanding purchase {id}.",
                       "Stop the purchase under reference {id} instead of looking up the delivery."),
    "missing": ("I want to find out whether I can get my money back, but I do not know my purchase number.",
                "Would you check the state of my purchase? I cannot supply the order reference yet."),
    "ambiguous": ("For {id}, I mentioned both checking a refund and checking delivery. Ask me which I want you to do.",
                  "I am undecided between looking up the record for {id} and canceling it. Please clarify."),
}


def pair(row: dict, rejected: str, category: str, source: str) -> dict:
    if not row["id"].startswith("train-") or failure_kind(row, rejected) != category:
        raise ValueError(f"Invalid Train preference: {row['id']}")
    return {"id": row["id"], "input": row["input"], "chosen": row["target"], "rejected": rejected,
            "error": category, "source": source, "gold_tool": row["tool"], "scenario": row["scenario"]}


def balanced_pairs(train: list[dict], tokenizer, per_tool: int) -> list[dict]:
    by_tool = defaultdict(list)
    for row in train:
        by_tool[row["tool"]].append(row)
    rng = random.Random(SEED + 1)
    all_pairs = []
    for tool, rows in sorted(by_tool.items()):
        for i, row in enumerate(rng.sample(rows, per_tool)):
            kind = ERRORS[i % len(ERRORS)]
            options = [row["target"], *(corrupt(row, kind, rng) for _ in range(6))]
            length = [len(ids) for ids in tokenizer(text_target=options).input_ids]
            # Keep the nearest-length genuine error, with a deterministic tie break.
            best = min(range(1, len(length)), key=lambda j: (abs(length[j] - length[0]), j))
            all_pairs.append(pair(row, options[best], kind, "validated_length_matched_corruption"))
    rng.shuffle(all_pairs)
    return all_pairs


@torch.inference_mode()
def sample_train(model, tokenizer, device: str, rows: list[dict], seed: int) -> list[str]:
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    output = []
    for start in range(0, len(rows), 16):
        batch = tokenizer([x["input"] for x in rows[start:start + 16]], padding=True, truncation=True,
                          max_length=MAX_SOURCE_LEN, return_tensors="pt").to(device)
        tokens = model.generate(**batch, do_sample=True, temperature=.9, top_k=0, top_p=1.0,
                                max_new_tokens=MAX_NEW_TOKENS)
        output.extend(tokenizer.batch_decode(tokens, skip_special_tokens=True))
    return output


def mine_hard(reference, tokenizer, device: str, train: list[dict], need: int) -> tuple[list[dict], list[dict], dict]:
    greedy, _ = generate(reference, tokenizer, device, [r["input"] for r in train], 16)
    found, rollouts = {}, []
    details = defaultdict(Counter)
    for round_id in range(4 if device == "cuda" else 2):
        method = "greedy" if round_id == 0 else f"sample_{round_id}"
        todo = [r for r in train if r["id"] not in found]
        if not todo:
            break
        predictions = greedy if round_id == 0 else sample_train(reference, tokenizer, device, todo, SEED + 100 + round_id)
        for row, text in zip(todo, predictions, strict=True):
            text = text.strip()
            category = failure_kind(row, text)
            length = len(tokenizer(text_target=text).input_ids)
            details[method][category or "correct"] += 1
            rollouts.append({"id": row["id"], "method": method, "error": category, "tokens": length, "prediction": text})
            if category and text and length <= 128:
                found[row["id"]] = pair(row, text, category, "sft_train_" + method)
        if len(found) >= need:
            break
    selected = list(found.values())
    random.Random(SEED + 2).shuffle(selected)
    return selected, rollouts, {"n": len(selected), "by_pass": {k: dict(v) for k, v in details.items()},
                                "selected_sources": dict(Counter(r["source"] for r in selected)),
                                "selected_error_types": dict(Counter(r["error"] for r in selected))}
