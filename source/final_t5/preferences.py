"""Mine business mistakes from Train and fill missing cases with checked negatives."""

import json
import random
from collections import Counter, defaultdict
from statistics import mean

import torch
from strict_t5.audit import save_json
from v2.data import canonical, sha256
from v2.dpo_pairs import write_jsonl
from v2.evaluate import generate

from .evaluate import GOLD_REASON, ORDER, TOOLS, score_one


@torch.inference_mode()
def sample(model, tokenizer, device, rows):
    torch.manual_seed(42)
    outputs = []
    for start in range(0, len(rows), 32):
        prompts = [r["input"] for r in rows[start:start+32]]
        batch = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        tokens = model.generate(**batch, do_sample=True, temperature=.65, top_k=20, top_p=.90, max_new_tokens=128)
        outputs.extend(tokenizer.batch_decode(tokens, skip_special_tokens=True))
    return outputs


def corrupt(row, rng, kind):
    call = json.loads(row["target"])
    ids = ORDER.findall(row["request"])
    if kind == "tool":
        alternatives = [i for i in TOOLS if i != row["intent"]]
        intent = rng.choice(alternatives)
        args = {"reason": GOLD_REASON["refusal"] if intent == "refusal" else GOLD_REASON["ambiguous"]}
        if intent not in {"refusal","clarification"}:
            args = {"order_id": ids[0] if ids else "ORD179999"}
        return canonical({"intent": intent, "tool": TOOLS[intent], "arguments": args})
    if kind == "field":
        call["arguments"]["order_status"] = "shipped"
    elif "order_id" in call["arguments"]:
        order = call["arguments"]["order_id"]
        other = next((item for item in ids if item != order), None)
        call["arguments"]["order_id"] = other or order[:-1]+str((int(order[-1])+1)%10)
    else:
        reason = call["arguments"]["reason"]
        call["arguments"]["reason"] = GOLD_REASON["ambiguous"] if reason != GOLD_REASON["ambiguous"] else GOLD_REASON["missing"]
    return canonical(call)


def construct(model, tokenizer, device, train, orders, out):
    out.mkdir(exist_ok=False)
    if {r["split"] for r in train} != {"train"}:
        raise ValueError("Train is the only source for preferences")
    good = {"wrong_tool","wrong_arguments"}
    format_errors = {"invalid_json","json_not_object","top_level_schema"}
    rng = random.Random(42)
    groups, actual, rollouts = defaultdict(list), {}, []
    for row in train:
        groups[row["tool"]].append(row)
        if not score_one(row,row["target"],orders)["task_success"]:
            raise ValueError(f"Invalid gold label: {row['id']}")

    def length(text):
        return len(tokenizer(text_target=text).input_ids)

    def ingest(rows, texts, source):
        for row, text in zip(rows,texts,strict=True):
            score = score_one(row,text,orders)
            error = score["error"]
            rollouts.append({"id":row["id"],"completion":text,"source":source,"error":error})
            if not score["task_success"] and text.strip() and length(text) <= 128:
                priority = (error not in good, error in format_errors, source != "greedy")
                current = actual.get(row["id"])
                if current is None or priority < current[0]:
                    actual[row["id"]] = (priority,text,source,error)

    greedy, _ = generate(model,tokenizer,device,[r["input"] for r in train],32)
    ingest(train,greedy,"greedy")
    remaining = [r for r in train if r["id"] not in actual or actual[r["id"]][0][0]]
    if len(actual)<600 or sum(not entry[0][0] for entry in actual.values())<420:
        ingest(remaining,sample(model,tokenizer,device,remaining),"temperature_0.65")
    write_jsonl(out/"train_rollouts.jsonl", rollouts)
    pairs = []
    for tool, rows in sorted(groups.items()):
        rng.shuffle(rows)
        candidates = sorted((r for r in rows if r["id"] in actual),
                            key=lambda r:actual[r["id"]][0])
        mined = [r for r in candidates if actual[r["id"]][3] not in format_errors][:100]
        fmt = [r for r in candidates if actual[r["id"]][3] in format_errors]
        mined += fmt[:min(8,100-len(mined))]
        selected = {r["id"] for r in mined}
        fillers = [r for r in rows if r["id"] not in selected][:100-len(mined)]
        for index, row in enumerate(mined+fillers):
            if row["id"] in selected:
                _, rejected, source, _ = actual[row["id"]]
            else:
                kind = ("tool","parameter","tool","parameter","field")[index%5]
                rejected = corrupt(row,rng,kind)
                source = "rule_"+kind
            chosen = row["target"]
            scored = score_one(row,rejected,orders)
            if scored["task_success"] or max(length(chosen),length(rejected))>128:
                raise ValueError(f"Invalid preference {row['id']}")
            pairs.append({**{k:row[k] for k in ("id","request","input","split","scenario","template_id",
                                               "template_family","template_text","tool")},
                          "chosen":chosen,"rejected":rejected,"source":source,"error":scored["error"],
                          "chosen_tokens":length(chosen),"rejected_tokens":length(rejected)})
    if len(pairs)!=600 or len({x["input"] for x in pairs})!=600:
        raise ValueError("Incomplete or repeated preference prompts")
    rng.shuffle(pairs)
    path = out/"preferences.jsonl"
    write_jsonl(path,pairs)
    save_json(out/"quality.json", {"pairs":len(pairs),"sha256":sha256(path),"rollouts":len(rollouts),
             "eligible_actual_failures":len(actual),"sources":dict(Counter(p["source"] for p in pairs)),
             "gold_tools":dict(Counter(p["tool"] for p in pairs)),"errors":dict(Counter(p["error"] for p in pairs)),
             "by_source_and_error":dict(Counter(p["source"]+"/"+p["error"] for p in pairs)),
             "mean_chosen_tokens":mean(p["chosen_tokens"] for p in pairs),
             "mean_rejected_tokens":mean(p["rejected_tokens"] for p in pairs),
             "chosen_correct":len(pairs),"rejected_wrong":len(pairs),"duplicate_prompts":0})
    return pairs
