"""Small keyword baseline; does not inspect labels, template IDs or order DB."""

from __future__ import annotations

import re

from .data import canonical
from .tools import INTENT_TO_TOOL


ORDER_IN_TEXT = re.compile(r"\bORD[1-4]\d{5}\b")


def rule_call(request: str) -> dict:
    text = request.lower()
    match = ORDER_IN_TEXT.search(request)
    if not match:
        intent, arguments = "clarification", {"reason": "missing_order_id"}
    elif any(s in text for s in ("not decided", "have not decided", "cannot choose", "unsure whether",
                                  "torn between", "not selected one", "no single request", "i am uncertain",
                                  "several actions", "perhaps delivery or refund")):
        intent, arguments = "clarification", {"reason": "ambiguous_intent"}
    else:
        if re.search(r"refund|reimburs|eligib|refundable|return my payment", text):
            intent = "refund_check"
        elif re.search(r"cancel|withdraw|void|stop processing|discontinue|rescind|revoke|halt fulfillment", text):
            intent = "cancel_request"
        elif re.search(r"track|ship|deliver|parcel|package|transit|logistics|whereabouts", text):
            intent = "logistics_query"
        else:
            intent = "order_query"
        arguments = {"order_id": match.group(0)}
    return {"intent": intent, "tool": INTENT_TO_TOOL[intent], "arguments": arguments}


def rule_output(request: str) -> str:
    return canonical(rule_call(request))
