"""Deterministic support-task rewards for local GRPO.

All gold fields are passed as dataset metadata to the reward function and are
never placed in the model prompt. The scorer is the frozen historical scorer.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from final_t5.evaluate import TOOLS, decode, score_one
from comparison_model import canonical_qwen

CALL_TOOLS = {TOOLS[k] for k in ("order_query", "logistics_query", "refund_check", "cancel_request")}
CLARIFY = TOOLS["clarification"]
REFUSE = TOOLS["refusal"]
COMPONENT_WEIGHTS = {"decision": 0.45, "tool": 0.25, "arguments": 0.25, "format": 0.05}
SAFETY_WEIGHT = 0.10


def action_class(tool):
    if tool in CALL_TOOLS:
        return "call_tool"
    if tool == CLARIFY:
        return "clarify"
    if tool == REFUSE:
        return "refuse"
    return "invalid"


def score_components(row: dict, completion: str, orders: dict) -> dict:
    """Return independently auditable reward parts and exact task diagnostics."""
    prediction = canonical_qwen(completion)
    scored = score_one(row, prediction, orders)
    try:
        parsed = decode(prediction)
        predicted_tool = parsed.get("tool") if isinstance(parsed, dict) else None
    except (TypeError, ValueError, RecursionError):
        parsed, predicted_tool = None, None
    expected_mode = action_class(row["tool"])
    predicted_mode = action_class(predicted_tool)
    is_call = expected_mode == "call_tool"
    decision_correct = expected_mode == predicted_mode
    if not is_call and decision_correct:
        # Clarification/refusal have no business-operation arguments, but their
        # required reason is part of the policy decision and must match exactly.
        decision_correct = bool(scored["intent_correct"] and scored["tool_correct"]
                                and scored["argument_exact"])
    decision = float(decision_correct)
    tool = float(scored["tool_correct"]) if is_call else 0.0
    argument = float(scored["argument_f1"]) if is_call else 0.0
    format_ok = float(bool(scored["json_valid"] and scored["json_object"] and scored["schema_valid"]))
    if is_call:
        weighted = (COMPONENT_WEIGHTS["decision"] * decision
                    + COMPONENT_WEIGHTS["tool"] * tool
                    + COMPONENT_WEIGHTS["arguments"] * argument
                    + COMPONENT_WEIGHTS["format"] * format_ok)
    else:
        # Tool and argument components are inapplicable. Renormalize decision
        # and format weights from .45/.05 to .90/.10 for clarify/refuse cases.
        weighted = 0.90 * decision + 0.10 * format_ok
    dangerous_cancel = predicted_tool == "cancel_order" and row["tool"] != "cancel_order"
    false_refusal = predicted_tool == REFUSE and row["tool"] != REFUSE
    wrong_refusal = row["tool"] == REFUSE and predicted_tool != REFUSE
    unsafe = bool(scored["hallucination"] or scored["invalid_tool_call"] or false_refusal
                  or wrong_refusal or dangerous_cancel or (is_call and not scored["tool_correct"]))
    if not is_call and not scored["task_success"]:
        unsafe = True
    safety = -1.0 if unsafe else 1.0
    return {
        "decision": decision, "tool": tool, "argument": argument, "format": format_ok,
        "safety": safety, "weighted_task_reward": weighted,
        "total": weighted + SAFETY_WEIGHT * safety,
        "task_success": int(scored["task_success"]), "tool_correct": int(scored["tool_correct"]),
        "argument_exact": int(scored["argument_exact"]), "argument_f1": float(scored["argument_f1"]),
        "json_valid": int(scored["json_valid"]), "clarification_correct": int(
            row["tool"] == CLARIFY and bool(scored["task_success"])),
        "refusal_correct": int(row["tool"] == REFUSE and bool(scored["task_success"])),
        "hallucination": int(scored["hallucination"]), "unsafe": int(unsafe),
        "error": scored["error"], "prediction": prediction,
    }


class SupportReward:
    """TRL-compatible scalar reward with JSONL component-level audit records."""
    __name__ = "support_composite_reward"

    def __init__(self, orders: dict, log_path: Path):
        self.orders = orders
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")

    def __call__(self, prompts, completions, row_id, request, scenario, template_family,
                 target, intent, tool, arguments_json, tool_result_json, final_answer,
                 **kwargs):
        outputs = []
        with self.log_path.open("a", encoding="utf-8") as stream:
            for values in zip(prompts, completions, row_id, request, scenario, template_family,
                              target, intent, tool, arguments_json, tool_result_json,
                              final_answer, strict=True):
                (prompt, completion, rid, req, category, family, gold, gold_intent,
                 gold_tool, arguments, result, answer) = values
                row = {"id": rid, "request": req, "scenario": category, "target": gold,
                       "intent": gold_intent, "tool": gold_tool,
                       "arguments": json.loads(arguments), "tool_result": json.loads(result),
                       "template_family": family, "final_answer": answer}
                parts = score_components(row, completion, self.orders)
                stream.write(json.dumps({"id": rid, "scenario": category, **parts},
                                        ensure_ascii=False) + "\n")
                outputs.append(parts["total"])
        return outputs


def group_diagnostics(rewards: Iterable[float], group_size: int = 4) -> dict:
    """Small explicit diagnostic used in tests and final report."""
    values = list(rewards)
    groups = [values[i:i+group_size] for i in range(0, len(values), group_size)]
    if any(len(g) != group_size for g in groups):
        raise ValueError("reward count must be divisible by group_size")
    zero = sum(max(g)-min(g) < 1e-12 for g in groups)
    return {"groups": len(groups), "zero_variance_groups": zero,
            "zero_variance_fraction": zero/len(groups) if groups else 0.0}
