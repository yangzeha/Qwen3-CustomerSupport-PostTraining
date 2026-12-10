"""Create matched synthetic preferences and a held-out evaluation split."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .agent import parse_call
from .data import PROMPT, canonical, make_order, sha256
from .tools import INTENT_TO_TOOL, execute, render_answer


ERRORS = ("tool", "field", "parameter")
SEED = 20261208
HOLDOUT = {
    "order_query": ("Show me how the purchase record for {id} is marked.",
                    "Leave {id} as it is and report its current purchase state."),
    "logistics_query": ("Which shipping stage is the box for {id} in?",
                        "For {id}, tell me where the carrier says the parcel is."),
    "refund_check": ("Without changing {id}, determine if it qualifies for money back.",
                     "Is reimbursement allowed for {id} under the current policy?"),
    "cancel_request": ("Please stop this purchase from going through, reference {id}.",
                       "I confirm I want {id} canceled. Please carry that out."),
    "missing": ("Can you tell me where my package is? I have misplaced the order reference.",
                "Please look up my purchase. I do not have the number for it."),
    "ambiguous": ("I am considering either reimbursement or voiding {id}; I have not chosen.",
                  "I might want the parcel location or to stop {id}. Ask me to pick first."),
}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def template_sample(rows: list[dict], per_template: int, seed: int = SEED) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["template_id"]].append(row)
    rng = random.Random(seed)
    selected = [row for template in sorted(grouped)
                for row in rng.sample(grouped[template], min(per_template, len(grouped[template])))]
    rng.shuffle(selected)
    return selected


def failure_kind(row: dict, completion: str) -> str | None:
    call, status = parse_call(completion)
    if status != "ok":
        return "field"
    if call["tool"] != row["tool"]:
        return "tool"
    if call["arguments"] != row["arguments"]:
        return "parameter"
    return None


def corrupt(row: dict, kind: str, rng: random.Random) -> str:
    call = json.loads(row["target"])
    if kind == "tool":
        other = rng.choice([i for i in INTENT_TO_TOOL if i != row["intent"]])
        arg = ({"reason": "ambiguous_intent"} if other == "clarification"
               else {"order_id": row["order_id"] or "ORD199999"})
        call = {"intent": other, "tool": INTENT_TO_TOOL[other], "arguments": arg}
    elif kind == "field":
        key = rng.choice(tuple(call))
        call[key + "_value"] = call.pop(key)
    elif "order_id" in call["arguments"]:
        original = call["arguments"]["order_id"]
        changed = original[:-1] + str((int(original[-1]) + rng.randint(1, 9)) % 10)
        call["arguments"]["order_id"] = changed
    else:
        reason = call["arguments"]["reason"]
        call["arguments"]["reason"] = "ambiguous_intent" if reason == "missing_order_id" else "missing_order_id"
    return canonical(call)


def build_preferences(train: list[dict], train_predictions: list[str], validation: list[dict],
                      valid_predictions: list[str], tokenizer) -> tuple[dict[str, list[dict]], dict]:
    if not all(row["id"].startswith("train-") for row in train):
        raise ValueError("Preference optimization accepts only training prompt IDs")
    if not all(row["id"].startswith("validation-") for row in validation):
        raise ValueError("Failure profiles accept only validation IDs")
    rng = random.Random(SEED)
    profile = defaultdict(Counter)
    for row, prediction in zip(validation, valid_predictions, strict=True):
        error = failure_kind(row, prediction)
        if error is not None:
            profile[row["scenario"]][error] += 1
    pairs = {"broad": [], "targeted": []}
    for i, (row, predicted) in enumerate(zip(train, train_predictions, strict=True)):
        if failure_kind(row, row["target"]) is not None:
            raise ValueError(f"Bad gold output for {row['id']}")
        broad_kind = ERRORS[i % len(ERRORS)]
        weights = [1 + profile[row["scenario"]][kind] for kind in ERRORS]
        targeted_kind = rng.choices(ERRORS, weights=weights, k=1)[0]
        predicted = predicted.strip()
        use_actual = (bool(predicted) and failure_kind(row, predicted) == targeted_kind
                      and len(tokenizer(text_target=predicted).input_ids) <= 128)
        for variant, kind in (("broad", broad_kind), ("targeted", targeted_kind)):
            actual = variant == "targeted" and use_actual
            rejected = predicted if actual else corrupt(row, kind, rng)
            if failure_kind(row, rejected) != kind:
                raise ValueError(f"Rejected label mismatch for {row['id']}")
            pairs[variant].append({"id": row["id"], "scenario": row["scenario"], "input": row["input"],
                                   "chosen": row["target"], "rejected": rejected, "error": kind,
                                   "source": "sft_train_prediction" if actual else "synthetic_corruption"})
    if len({row["input"] for row in train}) != len(train):
        raise ValueError("Repeated preference prompts")
    audit = {"validation_failure_counts": {k: dict(v) for k, v in profile.items()},
             "validation_prompt_ids_used_for_training": 0,
             "train_pairs": {k: {"n": len(v), "errors": dict(Counter(p["error"] for p in v)),
                                 "sources": dict(Counter(p["source"] for p in v))} for k, v in pairs.items()}}
    return pairs, audit


def freeze_holdout(folder: Path, existing: list[dict], existing_orders: dict, *, templates_by_scenario=None,
                   start: int = 490000, prefix: str = "holdout", seed: int = SEED) -> tuple[list[dict], dict]:
    folder.mkdir()
    rows, orders = [], {}
    rng = random.Random(seed)
    for scenario, templates in (HOLDOUT if templates_by_scenario is None else templates_by_scenario).items():
        for j, template in enumerate(templates):
            for _ in range(10):
                i = len(rows)
                order_id = f"ORD{start + i}"
                visible = None if scenario == "missing" else order_id
                if visible and i % 7:
                    orders[order_id] = make_order(order_id, rng.randrange(150))
                intent = "clarification" if scenario in {"missing", "ambiguous"} else scenario
                params = ({"reason": "missing_order_id" if scenario == "missing" else "ambiguous_intent"}
                          if intent == "clarification" else {"order_id": order_id})
                tool = INTENT_TO_TOOL[intent]
                call = {"intent": intent, "tool": tool, "arguments": params}
                request = template.format(id=order_id) + f" Support case CASE{start + i} (not an order ID)."
                result = execute(call, orders)
                if not result["ok"]:
                    raise ValueError(f"Invalid holdout label: {call}")
                rows.append({"id": f"{prefix}-{i:04d}", "input": PROMPT + request, "request": request,
                             "intent": intent, "tool": tool, "arguments": params, "target": canonical(call),
                             "tool_result": result, "final_answer": render_answer(result), "scenario": scenario,
                             "template_text": template, "template_id": f"{prefix}:{scenario}:{j}", "order_id": visible})
    for key in ("id", "request", "template_text", "order_id"):
        if {r[key] for r in rows if r[key] is not None} & {r[key] for r in existing if r[key] is not None}:
            raise ValueError(f"Holdout overlap in {key}")
    if set(orders) & set(existing_orders):
        raise ValueError("Holdout order database overlap")
    write_jsonl(folder / "holdout.jsonl", rows)
    (folder / "orders.json").write_text(json.dumps(orders, indent=2) + "\n", encoding="utf-8")
    manifest = {"seed": seed, "size": len(rows), "template_count": len({r["template_id"] for r in rows}),
                "sha256": {n: sha256(folder / n) for n in ("holdout.jsonl", "orders.json")}}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return rows, orders
