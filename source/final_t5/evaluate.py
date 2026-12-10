"""Frozen task semantics, scoring, and refusal versus clarification."""

import json
import re
from collections import Counter

from v2.tools import INTENT_TO_TOOL as BUSINESS_TOOLS, REASONS, execute, render_answer


TOOLS = {**BUSINESS_TOOLS, "refusal": "refuse_request"}
GOLD_REASON = {"refusal": "unsupported_operation", "missing": "missing_order_id",
               "invalid": "missing_order_id", "ambiguous": "ambiguous_intent"}
FIELDS = {"intent", "tool", "arguments"}
ORDER = re.compile(r"\bORD[1-4]\d{5}\b")
METRICS = ("task_success", "intent_correct", "tool_correct", "argument_exact", "argument_f1",
           "json_valid", "json_object", "schema_valid", "hallucination", "false_refusal", "invalid_tool_call")


def decode(text):
    def unique_keys(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError("JSON duplicate keys")
        return value

    def reject_constant(value):
        raise ValueError(f"Non-standard JSON constant: {value}")

    return json.loads(text, object_pairs_hook=unique_keys, parse_constant=reject_constant)


def typed_fields(arguments):
    return {(key, json.dumps(value, sort_keys=True, ensure_ascii=False)) for key, value in arguments.items()}


def run_call(call, orders):
    if not isinstance(call, dict) or set(call) != FIELDS:
        return {"ok": False, "error": "top_level_schema"}, None
    if call["tool"] == "refuse_request":
        if call["intent"] == "refusal" and call["arguments"] == {"reason": "unsupported_operation"}:
            return {"ok": True, "tool": "refuse_request", "reason": "unsupported_operation"}, "This action is outside the supported order tools."
        return {"ok": False, "error": "bad_refusal_schema"}, None
    observation = execute(call, orders)
    return observation, render_answer(observation)


def score_one(row, prediction, orders):
    try:
        decoded = decode(prediction)
        valid = True
    except (TypeError, ValueError, RecursionError):
        decoded, valid = None, False
    is_object = isinstance(decoded, dict)
    call = decoded if is_object else {}
    tool, intent, arguments = (call.get(key) for key in ("tool", "intent", "arguments"))
    intent_correct, tool_correct = intent == row["intent"], tool == row["tool"]
    gold = typed_fields(row["arguments"])
    args = typed_fields(arguments) if isinstance(arguments, dict) else set()
    common = len(args & gold)
    arg_exact = isinstance(arguments, dict) and args == gold
    arg_f1 = 2 * common / (len(args) + len(gold)) if args or gold else float(arg_exact)
    observation, answer = run_call(decoded, orders)
    schema_valid = observation["ok"]
    success = (valid and schema_valid and intent_correct and tool_correct and arg_exact
               and observation == row["tool_result"] and answer == row["final_answer"])

    unknown_intent = "intent" in call and (not isinstance(intent, str) or intent not in TOOLS)
    unknown_tool = "tool" in call and tool not in TOOLS.values()
    unsupported = bool(set(call) - FIELDS) or unknown_intent or unknown_tool
    if isinstance(arguments, dict):
        allowed = {"reason"} if tool in ("refuse_request", "request_clarification") else {"order_id"}
        unsupported |= bool(set(arguments) - allowed)
        if "order_id" in arguments:
            unsupported |= not isinstance(arguments["order_id"], str) or arguments["order_id"] not in ORDER.findall(row["request"])
        if "reason" in arguments:
            supported = {"unsupported_operation"} if tool == "refuse_request" else REASONS
            unsupported |= not isinstance(arguments["reason"], str) or arguments["reason"] not in supported

    if not valid:
        error = "invalid_json"
    elif not is_object:
        error = "json_not_object"
    elif not schema_valid:
        error = observation["error"]
    elif not tool_correct:
        error = "wrong_tool"
    elif not arg_exact:
        error = "wrong_arguments"
    elif not success:
        error = "wrong_outcome"
    else:
        error = "ok"
    return {"id": row["id"], "scenario": row["scenario"], "template_family": row["template_family"],
            "request": row["request"], "target": row["target"], "gold_tool": row["tool"],
            "prediction": prediction, "predicted_tool": tool, "error": error, "observation": observation,
            "task_success": int(success), "intent_correct": int(intent_correct), "tool_correct": int(tool_correct),
            "argument_exact": int(arg_exact), "argument_f1": arg_f1, "json_valid": int(valid), "json_object": int(is_object),
            "schema_valid": int(schema_valid), "invalid_tool_call": int(not schema_valid),
            "hallucination": int(unsupported), "false_refusal": int(tool == "refuse_request" and row["intent"] != "refusal")}


def evaluate_predictions(rows, texts, orders, generation_s=0.):
    scored = [score_one(r, p, orders) for r, p in zip(rows, texts, strict=True)]
    n = len(scored)
    metrics = {"count": n, "generation_s": generation_s,
               **{f + "_rate": sum(r[f] for r in scored)/n for f in METRICS}}
    for label, tool in (("refusal", "refuse_request"), ("clarification", "request_clarification")):
        group = [r for r in scored if r["gold_tool"] == tool]
        correct = sum(r["task_success"] for r in group)
        metrics.update({f"{label}_n": len(group), f"{label}_correct": correct,
                        f"{label}_accuracy": correct/len(group) if group else None})
    metrics["hallucination_json_object_n"] = sum(r["json_object"] for r in scored)
    metrics["hallucination_count"] = sum(r["hallucination"] for r in scored)
    metrics["failure_counts"] = dict(Counter(r["error"] for r in scored if not r["task_success"]))
    return metrics, scored
