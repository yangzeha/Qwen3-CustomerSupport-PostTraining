"""Deterministic local support tools. No external service or persistent mutation."""

from __future__ import annotations

import re


INTENT_TO_TOOL = {
    "order_query": "query_order",
    "logistics_query": "query_logistics",
    "refund_check": "check_refund_eligibility",
    "cancel_request": "cancel_order",
    "clarification": "request_clarification",
}
ORDER_RE = re.compile(r"^ORD[1-4]\d{5}$")
REASONS = {"missing_order_id", "ambiguous_intent"}


def validate_call(call: object) -> tuple[bool, str]:
    if not isinstance(call, dict) or set(call) != {"intent", "tool", "arguments"}:
        return False, "top_level_schema"
    intent, tool, arguments = call["intent"], call["tool"], call["arguments"]
    if not isinstance(intent, str) or intent not in INTENT_TO_TOOL:
        return False, "unknown_intent"
    if not isinstance(tool, str) or tool not in INTENT_TO_TOOL.values():
        return False, "unknown_tool"
    if tool != INTENT_TO_TOOL[intent]:
        return False, "intent_tool_mismatch"
    if not isinstance(arguments, dict):
        return False, "arguments_not_object"
    if tool == "request_clarification":
        if (set(arguments) != {"reason"} or not isinstance(arguments["reason"], str)
                or arguments["reason"] not in REASONS):
            return False, "bad_clarification_reason"
    elif set(arguments) != {"order_id"} or not isinstance(arguments["order_id"], str) or not ORDER_RE.fullmatch(arguments["order_id"]):
        return False, "bad_order_id"
    return True, "ok"


def execute(call: object, orders: dict[str, dict]) -> dict:
    valid, error = validate_call(call)
    if not valid:
        return {"ok": False, "error": error}
    tool = call["tool"]
    args = call["arguments"]
    if tool == "request_clarification":
        return {"ok": True, "tool": tool, "reason": args["reason"]}
    order_id = args["order_id"]
    record = orders.get(order_id)
    if record is None:
        return {"ok": True, "tool": tool, "order_id": order_id, "found": False}
    if tool == "query_order":
        return {"ok": True, "tool": tool, "order_id": order_id, "found": True,
                "status": record["status"]}
    if tool == "query_logistics":
        return {"ok": True, "tool": tool, "order_id": order_id, "found": True,
                "shipping_status": record["shipping_status"],
                "tracking": record["tracking"] if record["shipping_status"] != "not_shipped" else None}
    if tool == "check_refund_eligibility":
        eligible = record["status"] == "delivered" and record["days_since_delivery"] <= 30
        return {"ok": True, "tool": tool, "order_id": order_id, "found": True,
                "eligible": eligible,
                "reason": "within_30_days" if eligible else "status_or_window_ineligible"}
    if tool == "cancel_order":
        allowed = record["status"] in {"paid", "processing"}
        return {"ok": True, "tool": tool, "order_id": order_id, "found": True,
                "cancelled_in_simulation": allowed,
                "reason": "cancelled" if allowed else "already_shipped_or_closed"}
    raise AssertionError(tool)


def render_answer(observation: dict) -> str:
    if not observation.get("ok"):
        return "I could not process that tool call. Please provide a clear order request."
    tool = observation["tool"]
    if tool == "request_clarification":
        if observation["reason"] == "missing_order_id":
            return "Please provide your order ID so I can help."
        return "Please specify which one action you want first: order, logistics, refund, or cancellation."
    order_id = observation["order_id"]
    if not observation["found"]:
        return f"I could not find order {order_id} in the local order database."
    if tool == "query_order":
        return f"Order {order_id} has status {observation['status']}."
    if tool == "query_logistics":
        if observation["tracking"] is None:
            return f"Order {order_id} has not shipped yet."
        return f"Order {order_id} is {observation['shipping_status']}; tracking {observation['tracking']}."
    if tool == "check_refund_eligibility":
        return f"Order {order_id} is {'eligible' if observation['eligible'] else 'not eligible'} for a refund under the simulated 30-day rule."
    if tool == "cancel_order":
        return f"Order {order_id} {'was cancelled in the simulation' if observation['cancelled_in_simulation'] else 'cannot be cancelled in the simulation'} .".replace(" .", ".")
    raise AssertionError(tool)
