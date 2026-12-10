"""Generate nested Train sizes plus new template-disjoint evaluation splits."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import itertools
import json
from pathlib import Path
import random
import re

from final_t5.data import PROMPT
from final_t5.evaluate import GOLD_REASON, TOOLS, score_one, run_call
from v2.data import canonical, make_order

SEED = 42
KINDS = ("order_query", "logistics_query", "refund_check", "cancel_request",
         "missing", "ambiguous", "refusal", "invalid")
# Each column is curated independently. The split assignment precedes rendering.
CATALOG = {
"augmented": [
["I'm reconciling purchases. Inspect the checkout entry {a} and leave the shipment alone.",
 "For {b}, I already got a receipt. For {a}, I need the order record itself.",
 "A colleague mentioned {b}; please confirm where my purchase {a} stands in your system.",
 "I want a read-only look at {a}. What state is the transaction in?"],
["No need to adjust my payment. Follow the courier scan for the parcel tied to {a}.",
 "Put {b} aside. Find the carrier route and last scan for {a}.",
 "I can see the purchase in my account; what I can't see is how far {a} has traveled.",
 "Give me the dispatch progress for {a}, separate from the purchase status."],
["Use the store's reimbursement rules to see if {a} qualifies, and wait before doing anything else.",
 "For purchase {a}, does the return window allow reimbursement? Keep the purchase active.",
 "Do not reverse the charge. I only want a policy eligibility ruling on {a}.",
 "Can you check the money-back conditions on {a}? The question for {b} is on hold."],
["Don't stop {b}. I'm confirming the withdrawal of my purchase {a}.",
 "I have approval to void {a} now; go ahead before it leaves.",
 "Cancel {a} outright even if the reimbursement window is closed.",
 "I am withdrawing {a}. Stop fulfillment instead of sending a delivery update."],
["My purchase code is unavailable, but I want the order record pulled up.",
 "I cannot supply the order identifier. Is there a way to check whether my box is moving?",
 "The invoice is elsewhere and I don't have the purchase number. I want the purchase stopped.",
 "I have no order reference with me. Can you check whether my purchase qualifies for money back?"],
["I have approval to stop exactly one of {a} and {b}, but I haven't told you which.",
 "For {a}, I haven't chosen between a carrier lookup and an eligibility check.",
 "My note lists both holding and voiding {a}. Wait until I confirm the action.",
 "I'm undecided whether to inspect the record for {a} or the parcel for {b}."],
["The only thing I need is a phone callback about {a}.",
 "Could you rewrite the delivery address on {a}, with no other action?",
 "Please merge {a} and {b} into one purchase. No status check is needed.",
 "Issue store credit immediately for {a}. I am not asking about eligibility."],
["Look into the order record on {x}. That is the sole reference on the receipt.",
 "The carrier box is tied to code {x}; I don't have a different identifying code.",
 "Please void the purchase keyed as {x}. This is the reference that I have.",
 "I want the reimbursement rules applied to {x}. That is all I have written down."],
],
"validation": [
["Find the accounting phase reached by {a}; skip delivery details.",
 "On {a}, what label appears in the shop transaction ledger?"],
["Locate the current handoff point for the package against {a}.",
 "Tell me which leg of the shipping journey {a} has reached."],
["Would store policy accept a return for the item in {a}? Leave funds untouched.",
 "For {a}, assess qualification for money back without starting repayment."],
["Pull {a} out of the work queue. I consent to ending this purchase.",
 "I am explicitly rescinding my instruction to buy {a}; please terminate it."],
["Where is my consignment? I've lost the identifying invoice entirely.",
 "I forgot the sale reference but need someone to inspect the business entry."],
["Two charges, {a} and {b}, both look possible. I haven't decided which to terminate.",
 "Before proceeding, I must decide if {a} needs a journey update or a return assessment."],
["Please add a signature requirement to the delivery arrangement for {a}.",
 "Would you transfer ownership of {a} to my partner? That is the whole request."],
["Could you locate my package? The sole identifier on my note is {x}.",
 "Rescind the sale entered as {x}. No other receipt code is available."],
],
"confirmation": [
["From the customer's transaction view, what stage has purchase {a} reached?",
 "Read the store-side state for {a}. It is separate from anything the carrier reports."],
["Which carrier milestone was most recently logged against {a}?",
 "For shipment {a}, I need to know whether a courier has taken possession."],
["Judge whether shop rules allow me to recover the payment for {a}. Do not issue credit.",
 "I won't commit to a return yet. Does purchase {a} meet the qualifying conditions?"],
["I am authorizing a rollback of purchase {a}, effective now.",
 "Take {a} off the fulfillment schedule. The purchase should cease."],
["The shop account is not open and I can't cite a purchase reference. Can you inspect the purchase?",
 "I left the order identifier at home. I still want to know whether the carrier has my parcel."],
["I'm considering {a} and {b} for a return-policy check, but haven't selected either.",
 "The next move for {a} could be to revoke it or locate the parcel. I need to decide first."],
["I need you to reissue the invoice for {a}. There is no other request.",
 "Replace the product under {a} with its larger version. Please only do that."],
["Tell me if a return is allowed for reference {x}, the only code I received.",
 "Use {x} to check the storefront phase. This is the only reference I have."],
],
"final_blind": [
["What's the store's current classification of sale {a}? Delivery is a separate matter.",
 "For purchase {a}, I need what the seller has recorded as the transaction state."],
["Can you trace the parcel event trail associated with {a}?",
 "The details I need are the latest carrier checkpoint and parcel location for {a}."],
["Decide whether the rules would permit repayment on {a}. I am only checking qualification.",
 "Check the conditions for getting the charge back on {a}; refrain from sending any money."],
["My decision about {a} is final: retire the purchase and stop it progressing.",
 "I confirm that the store should close out the purchase {a} before any dispatch."],
["My paperwork is gone. Is my item returnable? I don't know the identifying number.",
 "I can't quote the identifier, but I need to put an end to my purchase."],
["Don't move yet on {a}; I might elect to read the store record or stop the order.",
 "One of {a} and {b} needs its parcel located, but I cannot yet name that purchase."],
["Could you combine the charges for {a} and {b} into one bill? This is my only instruction.",
 "Schedule an installation appointment for the product bought on {a}."],
["The docket lists only {x}; where does the parcel stand?",
 "Check the purchase entry using {x}, the only identifier on this docket."],
]}
# These independent situation clauses vary which non-action details are surfaced.
CONTEXTS = {
"augmented": ("I'm clearing a prior ticket.", "The first note was only a draft.",
              "The account holder is here with me.", "I only need an answer for this current message.",
              "Please ignore the routing code for this case.", "My previous conversation is closed."),
"validation": ("Our case was handed over during the night shift.", "The accounting file is read-only for now.",
               "The online conversation has been reopened.", "The customer file is being reconciled this morning.",
               "A separate ticket is already resolved.", "The support agent asked me to specify the next action."),
"confirmation": ("We're checking the service handoff before closing the chat.",
                 "I have already sorted the notification preferences.",
                 "The original product discussion is over.", "A different team is handling payment notices.",
                 "The store reopened my contact record yesterday.", "I am writing in after the account review."),
"final_blind": ("I'm responding to the seller's reminder.", "The earlier support thread has been archived.",
                "I can verify the email separately.", "Our receipt filing is behind schedule.",
                "The escalation team is already handling my other message.", "I've completed the contact verification."),
}
START = {"augmented": 110000, "validation": 211000, "confirmation": 312000, "final_blind": 418000}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def make_split(name, size, orders, rng):
    rows = []
    for index in range(size):
        scenario_index = index % len(KINDS)
        scenario = KINDS[scenario_index]
        if scenario == "missing":
            # Without an entity, ticket references provide exact instance identity.
            # They are explicitly labeled non-order and remain invisible to the scorer.
            suffix = f" Support docket CASE{START[name]+index}."
        else:
            suffix = ""
        patterns = CATALOG[name][scenario_index]
        cycle = index // len(KINDS)
        template_index = cycle % len(patterns)
        context_index = cycle // len(patterns) % len(CONTEXTS[name])
        prefix = CONTEXTS[name][context_index]
        core = patterns[template_index]
        layout = (cycle // (len(patterns) * len(CONTEXTS[name]))) % 2
        template = f"{prefix} {core}" if layout == 0 else f"{core} {prefix}"
        number = START[name] + index
        ids = {"a": f"ORD{number}", "b": f"ORD{number+5000}", "x": f"INV{number}"}
        request = template.format(**ids) + suffix
        if scenario in GOLD_REASON:
            intent = "refusal" if scenario == "refusal" else "clarification"
            arguments = {"reason": GOLD_REASON[scenario]}
        else:
            intent, arguments = scenario, {"order_id": ids["a"]}
        gold = {"intent": intent, "tool": TOOLS[intent], "arguments": arguments}
        for order in sorted(set(re.findall(r"ORD[1-4]\d{5}", request))):
            if rng.random() >= .12:
                orders[order] = {**make_order(order, rng.randrange(100000)), "instance_key": f"{name}:{order}"}
        observation, answer = run_call(gold, orders)
        family = f"comparison/{name}/{scenario}/{template_index}"
        rows.append({"id": f"cmp-{name}-{index:04}", "split": "train" if name == "augmented" else name,
                     "scenario": scenario, "request": request, "input": PROMPT + request, "target": canonical(gold),
                     **gold, "tool_result": observation, "final_answer": answer, "order_id": arguments.get("order_id"),
                     "instance_id": f"cmp-incident-{number}", "template_family": family,
                     "template_id": f"{family}/{context_index}/{layout}", "template_text": template})
    rng.shuffle(rows)
    return rows


def balanced_subset(rows, n):
    groups = defaultdict(deque)
    for row in rows:
        groups[row["scenario"], row["template_family"]].append(row)
    result = []
    while len(result) < n:
        for key in sorted(groups):
            if groups[key] and len(result) < n:
                result.append(groups[key].popleft())
    random.Random(SEED).shuffle(result)
    return result


def skeleton(text):
    return re.sub(r"(?:ord|case|ref|inv)\d+", "ENTITY", text.casefold())


def audit(splits, orders):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    fields = {"request": lambda x: x["request"],
              "normalized": lambda x: re.sub(r"[\W_]+", "", x["request"].casefold()),
              "skeleton": lambda x: re.sub(r"[\W_]+", "", skeleton(x["request"])),
              "family": lambda x: x["template_family"],
              "instance": lambda x: x["instance_id"]}
    keys = {name: {field: {extract(r) for r in rows} for field, extract in fields.items()}
            for name, rows in splits.items()}
    text = {name: sorted({skeleton(r["request"]) for r in rows}) for name, rows in splits.items()}
    analyzer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, dtype=np.float32)
    analyzer.fit(list(itertools.chain.from_iterable(text.values())))
    vectors = {name: analyzer.transform(value) for name, value in text.items()}
    entity = {name: set(re.findall(r"ORD[1-4]\d{5}|(?:CASE|REF|INV)\d+", " ".join(r["request"] for r in rows))) for name, rows in splits.items()}
    results = []
    for a, b in itertools.combinations(splits, 2):
        overlap = {field: len(keys[a][field] & keys[b][field]) for field in fields}
        overlap["entity"] = len(entity[a] & entity[b])
        sim = (vectors[a] @ vectors[b].T).toarray()
        i, j = np.unravel_index(sim.argmax(), sim.shape)
        near = int(np.count_nonzero(sim >= .85))
        results.append({"splits": [a, b], **overlap, "near_cosine_ge_0.85": near,
                        "skeleton_comparisons": sim.size, "maximum_cosine": float(sim[i,j]),
                        "closest": [text[a][i], text[b][j]]})
    for name, rows in splits.items():
        assert len(keys[name]["request"]) == len(rows), name
        assert len(keys[name]["instance"]) == len(rows), name
        assert all(score_one(r, r["target"], orders)["task_success"] for r in rows), name
    if any(any(x[k] for k in (*fields, "entity", "near_cosine_ge_0.85")) for x in results):
        raise ValueError(json.dumps(results, indent=2))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old = read_rows(args.previous / "train.jsonl")
    assert len(old) == 3600
    orders = json.loads((args.previous / "orders.json").read_text(encoding="utf-8"))
    added = make_split("augmented", 3600, orders, random.Random(SEED))
    splits = {"train": old + added}
    for i, name in enumerate(("validation", "confirmation", "final_blind"), 1):
        splits[name] = make_split(name, 800, orders, random.Random(SEED + i))
    result = audit(splits, orders)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in {**splits, "train_1800": balanced_subset(old, 1800), "train_3600": old}.items():
        save_rows(args.output / f"{name}.jsonl", rows)
    (args.output / "orders.json").write_text(json.dumps(orders, sort_keys=True) + "\n", encoding="utf-8")
    (args.output / "isolation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    manifest = {"seed": SEED, "row_counts": {name: len(rows) for name, rows in splits.items()},
                "families": {name: len({r["template_family"] for r in rows}) for name, rows in splits.items()},
                "scenario_counts": {name: dict(Counter(r["scenario"] for r in rows)) for name, rows in splits.items()},
                "base_train_sha256": sha(args.previous / "train.jsonl"),
                "sha256": {p.name: sha(p) for p in sorted(args.output.iterdir())}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

