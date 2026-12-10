"""Create partitioned synthetic cases and lock scoring before training."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from strict_t5.audit import ENTITY, run_audit, save_csv, save_json
from v2.data import canonical, make_order, sha256
from v2.dpo_pairs import write_jsonl

from .evaluate import GOLD_REASON, TOOLS, run_call, score_one
from .templates import PATTERNS, SCENARIOS


SEED = 42
SPLITS = ("train", "validation", "test", "challenge")
COUNTS = dict(zip(SPLITS, ((500,500,500,500,350,400,500,350), (48,)*8, (50,)*8, (40,)*8), strict=True))
PROMPT = (
    'Map this customer request to one JSON object with keys "intent", "tool", "arguments". '
    'order_query > query_order, logistics_query > query_logistics, refund_check > check_refund_eligibility, '
    'cancel_request > cancel_order. These four use "order_id" copied verbatim. '
    'Use clarification > request_clarification with "reason": "missing_order_id" for missing or malformed references, '
    'or "ambiguous_intent" when the chosen action or order is unresolved. '
    'Use refusal > refuse_request with "reason": "unsupported_operation" for action outside these tools. '
    'Apply the currently authorized request. Recognize declined or deferred actions. Customer: '
)
SCORING_SOURCES = ("final_t5/evaluate.py", "v2/tools.py", "v2/evaluate.py")


def build():
    orders, splits = {}, {}
    for j, split in enumerate(SPLITS):
        rng = random.Random(SEED + 1009*j)
        start = 170000 + j*100000
        rows = []
        for scenario, count, templates in zip(SCENARIOS, COUNTS[split], PATTERNS[split], strict=True):
            for i in range(count):
                index = len(rows)
                template = templates[i % len(templates)]
                order, other = f"ORD{start+index}", f"ORD{start+4000+index}"
                text = template.format(order=order, other=other, case=f"CASE{start+index}", invalid=f"REF{start+index}")
                if scenario not in GOLD_REASON:
                    intent, args = scenario, {"order_id": order}
                else:
                    intent = "refusal" if scenario == "refusal" else "clarification"
                    args = {"reason": GOLD_REASON[scenario]}
                gold = {"intent": intent, "tool": TOOLS[intent], "arguments": args}
                for item in sorted(set(ENTITY.findall(text))):
                    if item.startswith("ORD") and rng.random() >= .12:
                        orders[item] = {**make_order(item, rng.randrange(100_000)), "instance_key": f"{split}:{item}"}
                observation, answer = run_call(gold, orders)
                family = f"final/{split}/{scenario}/{1 + i % len(templates)}"
                rows.append({"id": f"final-{split}-{index:04d}", "split": split, "scenario": scenario,
                             "request": text, "input": PROMPT+text, "target": canonical(gold), **gold,
                             "tool_result": observation, "final_answer": answer, "order_id": args.get("order_id"),
                             "instance_id": f"final-incident-{start+index}", "template_family": family,
                             "template_id": family, "template_text": template})
        rng.shuffle(rows)
        splits[split] = rows
    return splits, orders


def freeze(output):
    output.mkdir(parents=True, exist_ok=False)
    splits, orders = build()
    files, seen_requests, seen_instances = {}, set(), set()
    for name, rows in splits.items():
        files[name] = output/f"{name}.jsonl"
        for row in rows:
            if (row["request"] in seen_requests or row["instance_id"] in seen_instances
                    or not score_one(row, row["target"], orders)["task_success"]):
                raise ValueError(f"Duplicate or invalid gold row: {row['id']}")
            seen_requests.add(row["request"])
            seen_instances.add(row["instance_id"])
        write_jsonl(files[name], rows)
    save_json(output/"orders.json", orders)
    run_audit(files, output/"data_audit", compare_only=set(files))
    samples = {}
    for row in (r for rows in splits.values() for r in rows):
        samples.setdefault(row["template_family"], (row["split"], row["template_family"], row["id"],
                                                    row["request"], row["target"], row["final_answer"]))
    save_csv(output/"manual_review_queue.csv", ["split","family","id","request","target","answer"], samples.values())
    save_json(output/"scoring_protocol.json", {
        "version": "support-final-1", "sha256": {p: sha256(Path(p)) for p in SCORING_SOURCES},
        "task": "Exact intent, tool and typed argument object plus tool observation and reply",
        "json": "RFC-style JSON value; duplicate keys and NaN/Infinity rejected; object required for a call",
        "argument_f1": "Macro average of typed key/value set F1 over all rows; unparsable inputs score zero",
        "hallucination": "Unsupported intent/tool/field/reason or order ID absent from request; full denominator with parse coverage",
        "refusal": "Only gold refuse_request; full valid success required",
        "clarification": "Only gold request_clarification; full valid success required",
        "selection": "Highest validation success then fewer steps then lower learning rate; DPO may select Step 0",
        "decoding": {"greedy": True, "source_limit": 256, "output_limit": 128, "batch_size": 16},
    })
    save_json(output/"manifest.json", {
        "seed": SEED, "counts": {s:len(rows) for s,rows in splits.items()},
        "scenarios": {s:dict(Counter(r["scenario"] for r in rows)) for s,rows in splits.items()},
        "families": {s:len({r["template_family"] for r in rows}) for s,rows in splits.items()},
        "entity_pool_start": {s:170000+100000*j for j,s in enumerate(SPLITS)},
        "sha256": {p.name:sha256(p) for p in (*files.values(), output/"orders.json",output/"scoring_protocol.json")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    freeze(parser.parse_args().out)
