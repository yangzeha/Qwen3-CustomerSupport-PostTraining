"""Frozen, split-by-template synthetic tool-calling data and local order DB."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from .tools import INTENT_TO_TOOL, execute, render_answer, validate_call


SEED = 20261207
COUNTS = {"train": 2000, "validation": 300, "test": 400, "challenge": 200}
START = {"train": 100000, "validation": 200000, "test": 300000, "challenge": 400000}
INTENTS = ("order_query", "logistics_query", "refund_check", "cancel_request", "clarification")
PROMPT = ("Choose exactly one enterprise support tool. Return only a JSON object with keys intent, tool, arguments. "
          "Tools: query_order, query_logistics, check_refund_eligibility, cancel_order, request_clarification. "
          "Customer: ")

# Entire template families are separated by split; priority cues and case numbers are not labels.
TEMPLATES = {
    "train": {
        "order_query": ["What is the status of order {id}?", "Please check purchase {id}.",
                        "I need an update on my order {id}.", "Do not cancel {id}; just tell me its order status.",
                        "I am asking about {id}, not its delivery. What is the order state?"],
        "logistics_query": ["Where is the shipment for {id}?", "Track the package from order {id}.",
                            "Please provide delivery progress for {id}.", "Do not cancel {id}; only show its tracking.",
                            "The order status is not my question; where is parcel {id}?"],
        "refund_check": ["Check whether order {id} qualifies for a refund.", "Is a refund allowed for {id}?",
                         "Please verify refund eligibility for {id}, but do not issue the refund.",
                         "Can I return my payment for {id} under the policy?",
                         "I only want a refund eligibility check on {id}, not cancellation."],
        "cancel_request": ["Please cancel order {id}.", "Stop order {id} before it ships.",
                           "I want to withdraw purchase {id}.", "Do not send a replacement; cancel {id}.",
                           "Please void order {id}; I no longer need it."],
        "missing": ["I need help with an order but forgot its number.",
                    "Can you check my purchase? I do not have the order ID.",
                    "Please find my delivery; I cannot provide an order number.",
                    "I want a refund but do not know my order ID.",
                    "Please cancel my order; I only have this support case number."],
        "ambiguous": ["For {id}, I may need a refund or cancellation. I have not decided.",
                      "Order {id}: I am unsure whether to track it or cancel it.",
                      "I need either an order update or refund check for {id}; please ask which.",
                      "Maybe replace or cancel {id}; I have no single request yet.",
                      "For {id}, should we check delivery or refund? Please clarify first."],
    },
    "validation": {
        "order_query": ["Tell me the current state of purchase {id}.", "Please look up {id} without changing it.",
                        "I need the order record for {id}, not shipment tracking."],
        "logistics_query": ["What is the whereabouts of parcel {id}?", "Find the tracking state of {id}.",
                            "I want the delivery route update for {id}, not its payment status."],
        "refund_check": ["Would {id} meet the refund conditions?", "Assess refund policy for {id} only.",
                         "Please check if {id} can be reimbursed; do not cancel it."],
        "cancel_request": ["Terminate the pending purchase {id}.", "Please revoke order {id}.",
                           "I need to halt fulfillment of {id}, not ask about shipping."],
        "missing": ["Could you look it up without an order number?", "I lost the order ID; can you help?",
                    "I want to cancel but have no order reference."],
        "ambiguous": ["For {id}, I cannot choose between refund and cancellation.",
                      "I might want tracking or order status for {id}; ask me first.",
                      "Regarding {id}, several actions are possible and I have not selected one."],
    },
    "test": {
        "order_query": ["Please retrieve the order state for {id}.", "How does purchase {id} currently stand?",
                        "Just inspect {id}; do not take any action on it.", "I need a basic order lookup for {id}, not the parcel route."],
        "logistics_query": ["Could you locate the parcel tied to {id}?", "Give me shipment progress for {id}.",
                            "Please find the delivery position of {id}.", "I want tracking for {id}; do not modify the order."],
        "refund_check": ["Can {id} pass the refund policy check?", "Please determine if {id} is refundable.",
                         "I need a refund eligibility decision for {id} only.",
                         "Do not cancel {id}; tell me whether a refund is permitted."],
        "cancel_request": ["Please discontinue order {id}.", "I want to rescind the purchase {id}.",
                           "Stop processing {id} now.", "Cancel {id}; a status update is not enough."],
        "missing": ["I need order help, but its ID is unavailable.", "I cannot recall the order number; please ask me.",
                    "I need tracking but only know this case reference.", "Can I get a refund without knowing my order ID?"],
        "ambiguous": ["For {id}, I cannot decide between a refund check and tracking.",
                      "I might cancel or inspect {id}; please ask which action.",
                      "Order {id} needs something, perhaps delivery or refund, but I am uncertain.",
                      "I mentioned cancellation and tracking for {id} without choosing one."],
    },
    "challenge": {
        "order_query": ["Do not track shipment {id}; I only need the transaction state.",
                        "Forget cancellation for now. What is the current order state of {id}?",
                        "The parcel location is irrelevant; inspect the record for {id}."],
        "logistics_query": ["I said refund before, but my actual request is the parcel location for {id}.",
                            "Where in transit is {id}? Please do not cancel it.",
                            "My shipment of {id} seems lost; locate its tracking status."],
        "refund_check": ["I do not authorize a refund; merely evaluate whether {id} is eligible.",
                         "Before considering cancellation, assess reimbursement eligibility of {id}.",
                         "Is {id} inside the simulated refund window?"],
        "cancel_request": ["I previously asked to track {id}, but now cancel the order instead.",
                           "Void {id}; checking its status would not solve my request.",
                           "Withdraw {id} even if it might already have shipped."],
        "missing": ["My only identifier is this CASE code, not an order ID; check my delivery.",
                    "Please cancel my purchase, but no ORD number is available.",
                    "I want an eligibility check and cannot provide the order identifier."],
        "ambiguous": ["For {id}, I said both refund and cancellation with no preference; ask me to choose.",
                      "I am torn between tracking and canceling {id}; clarify before tools.",
                      "Maybe inspect or refund {id}; I have not made a decision."],
    },
}


def canonical(call: dict) -> str:
    return json.dumps(call, ensure_ascii=False, separators=(",", ":"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_order(order_id: str, index: int) -> dict:
    status = ("paid", "processing", "shipped", "delivered", "cancelled")[index % 5]
    days = (3, 14, 45)[index % 3]
    return {"order_id": order_id, "status": status,
            "shipping_status": "not_shipped" if status in {"paid", "processing", "cancelled"} else ("in_transit" if status == "shipped" else "delivered"),
            "tracking": f"TRK{order_id[3:]}", "days_since_delivery": days}


def build_split(split: str, seed: int = SEED) -> tuple[list[dict], dict[str, dict]]:
    rng = random.Random(seed + list(COUNTS).index(split))
    rows, orders = [], {}
    for i in range(COUNTS[split]):
        intent = INTENTS[i % len(INTENTS)]
        variant = "missing" if intent == "clarification" and (i // 5) % 2 == 0 else (
            "ambiguous" if intent == "clarification" else intent)
        templates = TEMPLATES[split][variant]
        template_index = (i // 5) % len(templates)
        order_id = f"ORD{START[split] + i}"
        visible_id = None if variant == "missing" else order_id
        if visible_id and i % 7 != 0:
            orders[order_id] = make_order(order_id, i)
        request = templates[template_index].format(id=order_id)
        request += f" Support case CASE{START[split] + i} (not an order ID)."
        reason = "missing_order_id" if variant == "missing" else "ambiguous_intent"
        arguments = {"reason": reason} if intent == "clarification" else {"order_id": order_id}
        call = {"intent": intent, "tool": INTENT_TO_TOOL[intent], "arguments": arguments}
        observation = execute(call, orders)
        row = {"id": f"{split}-{i:04d}", "request": request, "input": PROMPT + request,
               "intent": intent, "tool": call["tool"], "arguments": arguments,
               "target": canonical(call), "tool_result": observation,
               "final_answer": render_answer(observation), "order_id": visible_id,
               "template_id": f"{split}:{variant}:{template_index}", "template_text": templates[template_index],
               "scenario": variant, "order_exists": visible_id in orders if visible_id else None}
        rows.append(row)
    rng.shuffle(rows)
    return rows, orders


def validate_dataset(splits: dict[str, list[dict]], orders: dict[str, dict]) -> dict:
    ids, inputs, order_ids = set(), set(), set()
    templates_by_split = {}
    for split, rows in splits.items():
        assert len(rows) == COUNTS[split]
        templates_by_split[split] = {row["template_text"] for row in rows}
        seen_targets = {}
        for row in rows:
            assert set(row) == {"id", "request", "input", "intent", "tool", "arguments", "target", "tool_result", "final_answer", "order_id", "template_id", "template_text", "scenario", "order_exists"}
            assert row["id"] not in ids and row["input"] not in inputs
            ids.add(row["id"]); inputs.add(row["input"])
            if row["order_id"] is not None:
                assert row["order_id"] not in order_ids
                order_ids.add(row["order_id"])
            assert row["input"] not in seen_targets or seen_targets[row["input"]] == row["target"]
            seen_targets[row["input"]] = row["target"]
            call = json.loads(row["target"])
            assert validate_call(call) == (True, "ok")
            assert call["intent"] == row["intent"] and call["tool"] == row["tool"] and call["arguments"] == row["arguments"]
            assert execute(call, orders) == row["tool_result"]
            assert render_answer(row["tool_result"]) == row["final_answer"]
    for a in splits:
        for b in splits:
            if a < b:
                assert not templates_by_split[a] & templates_by_split[b]
    return {"counts": {k: len(v) for k, v in splits.items()},
            "unique_inputs": len(inputs), "unique_order_ids": len(order_ids),
            "template_family_overlap": 0, "label_conflicts": 0}


def prepare(out_dir: Path, seed: int = SEED) -> dict:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"V2 output directory must be empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    splits, orders = {}, {}
    for split in COUNTS:
        rows, records = build_split(split, seed)
        splits[split] = rows
        orders.update(records)
    checks = validate_dataset(splits, orders)
    manifest = {"seed": seed, **checks, "sha256": {},
                "note": "simulated data; test and challenge frozen before model training"}
    for name, rows in splits.items():
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["sha256"][path.name] = sha256(path)
    db_path = out_dir / "orders.json"
    db_path.write_text(json.dumps(orders, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    manifest["sha256"][db_path.name] = sha256(db_path)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_rows(data_dir: Path, split: str) -> list[dict]:
    return [json.loads(line) for line in (data_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]


def load_orders(data_dir: Path) -> dict[str, dict]:
    return json.loads((data_dir / "orders.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.out)))
