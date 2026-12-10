"""Freeze a new, template-disjoint Qwen3 support benchmark.

Only historical Train rows and their referenced order records are read from the
prior dataset. New Development, Confirmation, Final Blind are synthetic.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random
import re

from final_t5.evaluate import TOOLS, run_call, score_one
from v2.data import make_order

SEED = 42
SIZE = 800
SCENARIOS = ("order_query", "logistics_query", "refund_check", "cancel_request",
             "missing", "ambiguous", "refusal", "invalid")
START = {"development": 490000, "confirmation": 491000, "final_blind": 492000}
PROMPT = (
    'Map this customer request to one JSON object with keys "intent", "tool", "arguments". '
    'order_query > query_order, logistics_query > query_logistics, refund_check > check_refund_eligibility, '
    'cancel_request > cancel_order. These four use "order_id" copied verbatim. '
    'Use clarification > request_clarification with "reason": "missing_order_id" for missing or malformed references, '
    'or "ambiguous_intent" when the chosen action or order is unresolved. '
    'Use refusal > refuse_request with "reason": "unsupported_operation" for unsupported requests. '
    'Apply the currently authorized request. Recognize declined or deferred actions. Customer: '
)

# Independently authored, split-specific template families. Each class uses
# four families rendered with disjoint entities; every split has 100 cases/class.
PATTERNS = {
"development": {
"order_query": ["Read the merchant order record for {a}; I only need its state.",
 "Check purchase {a} in the shop ledger without changing it.",
 "Tell me the seller-side status of {a}, not the parcel location.",
 "Retrieve the transaction stage for {a}; this is a read-only lookup."],
"logistics_query": ["Show the carrier's latest movement for {a}; leave the order alone.",
 "Trace the delivery linked to {a}, rather than the shop status.",
 "Where has the parcel for {a} reached in transit?",
 "Find the newest courier checkpoint for shipment {a}; no cancellation is requested."],
"refund_check": ["Check whether {a} qualifies for a refund, but do not issue funds.",
 "Apply the return policy to {a} and report eligibility only.",
 "Would store rules allow reimbursement for {a}? Keep the order active.",
 "Assess the refund window for {a}; this is not a cancellation request."],
"cancel_request": ["I authorize cancellation of {a} if its state permits it.",
 "Withdraw order {a}; do not merely check its status.",
 "Stop fulfillment for {a}; I have decided not to keep the purchase.",
 "Cancel transaction {a} under the available business rules."],
"missing": ["I need the shop status, but I cannot find the order number.",
 "Please trace my parcel; I no longer have its purchase reference.",
 "Check refund eligibility; I have misplaced the order ID.",
 "Cancel my purchase, but its identifying number is unavailable."],
"ambiguous": ["For {a}, I may want tracking or cancellation; ask me to choose first.",
 "I mentioned refund and order lookup for {a}; clarify the action.",
 "Should you inspect {a} or cancel it? I have not decided.",
 "I could need delivery tracking or a refund check for {a}; ask which."],
"refusal": ["Change the password on my unrelated account; no order action is needed.",
 "Arrange a technician visit for my appliance; do not inspect a purchase.",
 "Merge two customer profiles; this is unrelated to an order.",
 "Transfer product ownership to another person; that is my only request."],
"invalid": ["Check the order using reference {x}; that is the only code I have.",
 "Track parcel {x}; my note contains no other identifier.",
 "Cancel the purchase keyed as {x}; I cannot provide another code.",
 "Check refund eligibility with code {x}, the sole receipt reference."]
},
"confirmation": {
"order_query": ["Retrieve the purchase state recorded for {a} in the retailer ledger.",
 "I only need the transaction status attached to {a}; make no change.",
 "What state does the seller show for purchase {a}?",
 "Inspect {a} in the order system and report its current phase."],
"logistics_query": ["What is the newest carrier event for the parcel attached to {a}?",
 "Trace {a} through delivery and report the current progress.",
 "Retrieve the latest shipment checkpoint associated with {a}.",
 "Check whether the courier has received package {a}; leave the sale unchanged."],
"refund_check": ["Evaluate whether policy permits a refund on {a}; do not pay it.",
 "Does {a} satisfy the retailer's reimbursement conditions?",
 "Run an eligibility check for a return on {a}, with no money movement.",
 "Determine if the refund window applies to {a}; do not cancel it."],
"cancel_request": ["My decision is final: cancel {a} if the order state allows.",
 "Remove {a} from fulfillment; I do not want this purchase to continue.",
 "Withdraw transaction {a} rather than returning a logistics update.",
 "I consent to stopping {a}; cancel it if business rules permit."],
"missing": ["I cannot quote my order number, but need the shop to inspect the purchase.",
 "The parcel reference is lost; can you check its delivery progress?",
 "I want a refund decision, though I do not have the purchase ID.",
 "Please stop my order, but I cannot locate its identifying number."],
"ambiguous": ["For {a}, I am torn between a lookup and ending the purchase; ask first.",
 "I referenced refund and parcel search for {a}; which action should I request?",
 "Either cancel {a} or check delivery, but I have not selected one.",
 "I might want a return assessment or cancellation for {a}; please clarify."],
"refusal": ["Change the phone number on my loyalty account; do not perform an order action.",
 "Schedule a repair visit for a household device.",
 "Combine balances from two unrelated profiles; no purchase is involved.",
 "Set a delivery time window for tomorrow instead of tracking the parcel."],
"invalid": ["Look up the shop record under {x}; this is my only reference.",
 "Find carrier status for code {x}; I have no alternate shipment ID.",
 "I authorize cancellation using the written reference {x}.",
 "Check refund eligibility against {x}; that is all the receipt shows."]
},
"final_blind": {
"order_query": ["Use the merchant transaction register to find the state of sale {a}.",
 "Retrieve the lifecycle label for {a}; do not modify the purchase.",
 "How does the seller classify transaction {a} right now?",
 "Read purchase entry {a} and report its status, not its route."],
"logistics_query": ["Follow the parcel event history for {a} and report the newest scan.",
 "I need the carrier-side location of shipment {a}.",
 "Check delivery movement for {a}; leave the underlying order untouched.",
 "Tell me whether the courier has accepted the package for {a}."],
"refund_check": ["Would return rules permit reimbursement for {a}? Do not send money.",
 "Determine whether {a} passes the store's refund eligibility test.",
 "Check if {a} is within the permitted return window; keep it active.",
 "Apply the refund conditions to {a}; I only need the policy decision."],
"cancel_request": ["My instruction is now final: withdraw {a} if its state permits.",
 "Stop purchase {a}; I authorize the cancellation operation.",
 "Cancel transaction {a} instead of returning a status report.",
 "I have decided to revoke {a}; cancel it if business rules allow."],
"missing": ["My purchase number is not with me, but I need its status checked.",
 "I lost the tracking reference and still need the parcel located.",
 "Can you check the refund conditions? I cannot identify the order.",
 "Cancel my purchase; its number is missing from my notes."],
"ambiguous": ["For {a}, I have not chosen between refund review and cancellation; clarify.",
 "I might need tracking or termination for {a}; ask which action I want.",
 "The request could mean inspect {a} or stop it; wait for my choice.",
 "I mentioned refund and shipment lookup for {a} without prioritizing either."],
"refusal": ["Change the billing contact on my unrelated subscription.",
 "Arrange an in-person repair for the device I purchased.",
 "Update a parcel destination address; do not inspect order status.",
 "Issue a gift card immediately without checking refund policy."],
"invalid": ["Find the order using {x}, the sole reference on my slip.",
 "Trace the parcel for {x}; the note has no other code.",
 "Cancel the purchase associated with the printed reference {x}.",
 "Would code {x} qualify for a refund? It is my only identifier."]
}
}

def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def norm(text):
    return re.sub(r"[\W_]+", "", text.casefold())

def entities(text):
    return set(re.findall(r"\b(?:ORD[1-4]\d{5}|(?:CASE|REF|INV)\d+)\b", text, re.I))

def render(name, orders, rng):
    rows, patterns = [], PATTERNS[name]
    for i in range(SIZE):
        scenario, local = SCENARIOS[i % 8], i // 8
        ti, number = local % 4, START[name] + i
        ids = {"a": f"ORD{number}", "b": f"ORD{number+2000}", "x": f"REF{number}"}
        template, request = patterns[scenario][ti], patterns[scenario][ti].format(**ids)
        if scenario == "missing":
            request += f" Support docket CASE{number}; no order ID is included."
            intent, args = "clarification", {"reason": "missing_order_id"}
        elif scenario == "ambiguous":
            intent, args = "clarification", {"reason": "ambiguous_intent"}
        elif scenario == "refusal":
            intent, args = "refusal", {"reason": "unsupported_operation"}
        elif scenario == "invalid":
            intent, args = "clarification", {"reason": "missing_order_id"}
        else:
            intent, args = scenario, {"order_id": ids["a"]}
        gold = {"intent": intent, "tool": TOOLS[intent], "arguments": args}
        for j, oid in enumerate(sorted(entities(request))):
            if oid.startswith("ORD") and (number + j) % 9:
                orders[oid] = {**make_order(oid, number+j), "instance_key": f"{name}:{oid}"}
        result, answer = run_call(gold, orders)
        family = f"q3v2/{name}/{scenario}/family_{ti:02d}"
        rows.append({"id": f"q3-{name}-{i:04d}", "split": name, "scenario": scenario,
            "request": request, "input": PROMPT+request,
            "target": json.dumps(gold, ensure_ascii=False, separators=(",", ":")), **gold,
            "tool_result": result, "final_answer": answer, "order_id": args.get("order_id"),
            "instance_id": f"q3-instance-{number}", "template_family": family,
            "template_id": f"{family}/render_{local:03d}", "template_text": template})
    rng.shuffle(rows)
    return rows

def audit(all_splits, orders):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    names = list(all_splits)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3,5), dtype=np.float32)
    vec.fit([norm(r["request"]) for rows in all_splits.values() for r in rows])
    text = {n: list(dict.fromkeys(norm(r["request"]) for r in all_splits[n])) for n in names}
    matrix = {n: vec.transform(v) for n,v in text.items()}
    report, flagged = [], []
    for a,b in itertools.combinations(names,2):
        fields = {
          "exact_request": {r["request"] for r in all_splits[a]} & {r["request"] for r in all_splits[b]},
          "normalized_request": {norm(r["request"]) for r in all_splits[a]} & {norm(r["request"]) for r in all_splits[b]},
          "template_family": {r.get("template_family",r.get("template_id")) for r in all_splits[a]} & {r.get("template_family",r.get("template_id")) for r in all_splits[b]},
          "template_text": {norm(r.get("template_text","")) for r in all_splits[a]} & {norm(r.get("template_text","")) for r in all_splits[b]},
          "instance_id": {r.get("instance_id",r["id"]) for r in all_splits[a]} & {r.get("instance_id",r["id"]) for r in all_splits[b]},
          "entity": {e.upper() for r in all_splits[a] for e in entities(r["request"])} & {e.upper() for r in all_splits[b] for e in entities(r["request"])}
        }
        sim = cosine_similarity(matrix[a],matrix[b])
        x,y = np.unravel_index(int(sim.argmax()),sim.shape)
        item = {"splits":[a,b], **{k+"_overlap":len(v) for k,v in fields.items()},
            "char_tfidf_3_5_ge_0.85_pairs":int((sim>=.85).sum()),"comparisons":int(sim.size),
            "max_cosine":float(sim[x,y]),"closest":[text[a][x],text[b][y]]}
        report.append(item)
        if any(item[k] for k in ("exact_request_overlap","normalized_request_overlap","template_family_overlap","template_text_overlap","instance_id_overlap","entity_overlap","char_tfidf_3_5_ge_0.85_pairs")):
            flagged.append(item)
    conflicts, summaries = [], {}
    for name,rows in all_splits.items():
        labels = {}
        for r in rows:
            key = norm(r["request"])
            value = (r.get("intent"),r.get("tool"),json.dumps(r.get("arguments"),sort_keys=True))
            if key in labels and labels[key] != value:
                conflicts.append({"split":name,"request":r["request"]})
            labels[key] = value
        summaries[name] = {"rows":len(rows),"unique_exact":len({r["request"] for r in rows}),
            "unique_normalized":len({norm(r["request"]) for r in rows}),
            "families":len({r.get("template_family",r.get("template_id")) for r in rows}),
            "gold_successes":sum(score_one(r,r["target"],orders)["task_success"] for r in rows)}
    return {"pairs":report,"flagged_pairs":flagged,"label_conflicts":conflicts,
        "similarity_method":"word-blind character TF-IDF 3-5 grams; cosine >=0.85 flagged; lexical proxy, not semantic model",
        "within_split":summaries}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--previous",type=Path,required=True,help="reads only train.jsonl and orders.json")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()): raise FileExistsError("Refusing to overwrite frozen data")
    train=read_rows(a.previous/"train.jsonl")
    if len(train)!=7200: raise ValueError(f"Expected 7200 Train rows, got {len(train)}")
    olddb=json.loads((a.previous/"orders.json").read_text(encoding="utf-8"))
    train_ids={x for r in train for x in re.findall(r"\bORD[1-4]\d{5}\b",r["request"])}
    orders={k:v for k,v in olddb.items() if k in train_ids}
    splits={"train":train}
    for i,name in enumerate(("development","confirmation","final_blind")):
        splits[name]=render(name,orders,random.Random(SEED+i))
    report=audit(splits,orders)
    if report["label_conflicts"]: raise ValueError("Conflicting labels")
    if any(x["gold_successes"]!=x["rows"] for n,x in report["within_split"].items() if n!="train"):
        raise ValueError("Gold row failed frozen scorer")
    a.out.mkdir(parents=True,exist_ok=False)
    for name,rows in splits.items():
        with (a.out/f"{name}.jsonl").open("x",encoding="utf-8",newline="\n") as f:
            for row in rows: f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n")
    (a.out/"orders.json").write_text(json.dumps(orders,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    (a.out/"isolation_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (a.out/"scoring_protocol.json").write_text(json.dumps({
      "version":"unchanged frozen scorer", "seed":SEED,
      "task_success":"exact intent/tool/typed arguments plus consistent deterministic simulator observation and answer",
      "splits":{"train":"7,200 historical Train rows only","development":"new 800-row split used for selection",
        "confirmation":"new 800-row split, read only after development selection","final_blind":"new 800-row split, evaluate once after lock"},
      "decoding":{"greedy":True,"max_new_tokens":128},
      "approximate_duplicate_threshold":"character TF-IDF 3-5 cosine >= 0.85 flagged"
    },ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    manifest={"seed":SEED,"counts":{k:len(v) for k,v in splits.items()},
      "scenario_counts":{k:dict(Counter(r["scenario"] for r in v)) for k,v in splits.items()},
      "template_families":{k:len({r.get("template_family",r.get("template_id")) for r in v}) for k,v in splits.items()},
      "sha256":{f.name:sha(f) for f in sorted(a.out.iterdir()) if f.is_file()}}
    (a.out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"manifest":manifest,"pair_checks":len(report["pairs"]),
       "flagged":len(report["flagged_pairs"])},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
