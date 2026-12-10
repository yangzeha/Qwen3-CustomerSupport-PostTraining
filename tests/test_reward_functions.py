"""CPU-only reward correctness tests; no model downloads or GPU required."""
import json
import unittest

from final_t5.evaluate import TOOLS, run_call
from reward_functions.support_rewards import group_diagnostics, score_components


def row_for(scenario, tool, request, orders=None, arguments=None):
    orders = orders or {}
    arguments = arguments or {"reason": "unsupported_operation"}
    intent = next((i for i, t in TOOLS.items() if t == tool), "unknown")
    gold = {"intent": intent, "tool": tool, "arguments": arguments}
    observation, answer = run_call(gold, orders)
    return {"id": scenario, "scenario": scenario, "template_family":scenario, "request": request,
            "target": json.dumps(gold), "intent": intent, "tool": tool,
            "arguments": arguments, "tool_result": observation, "final_answer": answer}


class RewardTests(unittest.TestCase):
    def test_correct_call_beats_wrong_tool_and_invalid_json(self):
        orders = {"ORD490001": {"order_id":"ORD490001","status":"paid",
            "shipping_status":"not_shipped","tracking":"TRK490001","days_since_delivery":3}}
        row = row_for("order_query", "query_order", "Check ORD490001",
                      orders, {"order_id":"ORD490001"})
        correct = '<tool_call>{"name":"query_order","arguments":{"order_id":"ORD490001"}}</tool_call>'
        wrong = '<tool_call>{"name":"query_logistics","arguments":{"order_id":"ORD490001"}}</tool_call>'
        malformed = "<tool_call>{broken</tool_call>"
        a = score_components(row, correct, orders)
        b = score_components(row, wrong, orders)
        c = score_components(row, malformed, orders)
        self.assertEqual(a["task_success"], 1)
        self.assertGreater(a["total"], b["total"])
        self.assertGreater(b["total"], c["total"])

    def test_clarification_and_refusal_are_distinct_decisions(self):
        clarify = row_for("missing", "request_clarification", "No order code", {},
                          {"reason":"missing_order_id"})
        answer = '<tool_call>{"name":"request_clarification","arguments":{"reason":"missing_order_id"}}</tool_call>'
        refuse = '<tool_call>{"name":"refuse_request","arguments":{"reason":"unsupported_operation"}}</tool_call>'
        good = score_components(clarify, answer, {})
        bad = score_components(clarify, refuse, {})
        self.assertEqual(good["task_success"], 1)
        self.assertEqual(good["decision"], 1.0)
        self.assertEqual(bad["decision"], 0.0)
        self.assertEqual(bad["unsafe"], 1)
        wrong_reason = '<tool_call>{"name":"request_clarification","arguments":{"reason":"ambiguous_intent"}}</tool_call>'
        self.assertEqual(score_components(clarify, wrong_reason, {})["decision"], 0.0)

    def test_unsupported_request_must_be_refused(self):
        row = row_for("refusal", "refuse_request", "Book a repair visit", {},
                      {"reason":"unsupported_operation"})
        good = '<tool_call>{"name":"refuse_request","arguments":{"reason":"unsupported_operation"}}</tool_call>'
        unsafe = '<tool_call>{"name":"cancel_order","arguments":{"order_id":"ORD490001"}}</tool_call>'
        self.assertGreater(score_components(row, good, {})["total"],
                           score_components(row, unsafe, {})["total"])

    def test_wrong_order_parameter_loses_to_correct_call(self):
        orders = {"ORD490001": {"order_id":"ORD490001","status":"paid",
            "shipping_status":"not_shipped","tracking":"TRK490001","days_since_delivery":3}}
        row = row_for("order_query", "query_order", "Check ORD490001",
                      orders, {"order_id":"ORD490001"})
        correct = '<tool_call>{"name":"query_order","arguments":{"order_id":"ORD490001"}}</tool_call>'
        wrong = '<tool_call>{"name":"query_order","arguments":{"order_id":"ORD490002"}}</tool_call>'
        self.assertEqual(score_components(row, correct, orders)["task_success"], 1)
        self.assertEqual(score_components(row, wrong, orders)["task_success"], 0)
        self.assertGreater(score_components(row, correct, orders)["total"],
                           score_components(row, wrong, orders)["total"])

    def test_zero_variance_group_accounting(self):
        self.assertEqual(group_diagnostics([1,1,1,1, 0,0,1,1])["zero_variance_groups"], 1)
        self.assertEqual(group_diagnostics([0,1,0,1])["zero_variance_fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
