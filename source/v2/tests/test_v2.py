import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from v2.agent import parse_call, run_agent
from v2.data import COUNTS, TEMPLATES, load_orders, load_rows, validate_dataset
from v2.tools import execute, render_answer, validate_call


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.orders = {"ORD100001": {"status": "delivered", "days_since_delivery": 3,
                                      "shipping_status": "delivered", "tracking": "TRK100001"}}

    def test_known_refund_and_missing_order(self):
        call = {"intent": "refund_check", "tool": "check_refund_eligibility",
                "arguments": {"order_id": "ORD100001"}}
        self.assertEqual(validate_call(call), (True, "ok"))
        self.assertTrue(execute(call, self.orders)["eligible"])
        call["arguments"]["order_id"] = "ORD100002"
        result = execute(call, self.orders)
        self.assertFalse(result["found"])
        self.assertIn("could not find", render_answer(result))

    def test_invalid_or_missing_information_cannot_execute(self):
        self.assertEqual(parse_call("not json")[1], "invalid_json")
        bad = {"intent": "order_query", "tool": "cancel_order", "arguments": {"order_id": "ORD100001"}}
        self.assertEqual(parse_call(json.dumps(bad))[1], "intent_tool_mismatch")
        result = run_agent("not json", self.orders)
        self.assertFalse(result["observation"]["ok"])
        self.assertNotIn("ORD100001", result["final_answer"])
        clarify = {"intent": "clarification", "tool": "request_clarification",
                   "arguments": {"reason": "missing_order_id"}}
        self.assertIn("provide your order ID", run_agent(json.dumps(clarify), self.orders)["final_answer"])

    def test_cancellation_is_simulated_without_mutation(self):
        before = json.dumps(self.orders, sort_keys=True)
        call = {"intent": "cancel_request", "tool": "cancel_order",
                "arguments": {"order_id": "ORD100001"}}
        self.assertFalse(execute(call, self.orders)["cancelled_in_simulation"])
        self.assertEqual(json.dumps(self.orders, sort_keys=True), before)


class DataTests(unittest.TestCase):
    def test_frozen_data_leakage_and_labels(self):
        root = Path(__file__).resolve().parents[1] / "data_v2"
        splits = {name: load_rows(root, name) for name in COUNTS}
        report = validate_dataset(splits, load_orders(root))
        self.assertEqual(report["counts"], COUNTS)
        self.assertEqual(report["template_family_overlap"], 0)
        self.assertEqual(report["label_conflicts"], 0)
        self.assertEqual(len({r["input"] for rows in splits.values() for r in rows}), sum(COUNTS.values()))

    def test_template_text_is_separate(self):
        sets = [{text for group in TEMPLATES[split].values() for text in group}
                for split in COUNTS]
        for i, left in enumerate(sets):
            for right in sets[i + 1:]:
                self.assertFalse(left & right)


class LoRATests(unittest.TestCase):
    def test_zero_initial_delta_and_frozen_base(self):
        import torch
        from lora import LoRALinear
        torch.manual_seed(7)
        base = torch.nn.Linear(4, 3, bias=False)
        x = torch.randn(2, 4)
        expected = base(x).detach().clone()
        layer = LoRALinear(base, rank=2, alpha=4, dropout=0)
        self.assertTrue(torch.allclose(layer(x), expected))
        self.assertFalse(layer.base.weight.requires_grad)
        optimizer = torch.optim.SGD([layer.lora_A, layer.lora_B], lr=0.1)
        layer(x).sum().backward()
        self.assertIsNone(layer.base.weight.grad)
        self.assertIsNotNone(layer.lora_B.grad)
        optimizer.step()
        self.assertFalse(torch.allclose(layer(x), expected))

    def test_new_json_embedding_rows_update_without_changing_base(self):
        import torch
        from v2.model_io import enable_json_token_rows

        class TinyTiedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = torch.nn.Embedding(8, 4)
                self.head = torch.nn.Linear(4, 8, bias=False)
                self.head.weight = self.shared.weight

            def get_input_embeddings(self):
                return self.shared

            def get_output_embeddings(self):
                return self.head

        model = TinyTiedModel()
        before = model.shared.weight.detach().clone()
        weight = enable_json_token_rows(model, old_size=4)
        optimizer = torch.optim.AdamW([{"params": [weight], "weight_decay": 0.0}], lr=0.1)
        model.head(torch.ones(1, 4)).sum().backward()
        self.assertTrue(torch.equal(weight.grad[:4], torch.zeros_like(weight.grad[:4])))
        self.assertTrue(torch.count_nonzero(weight.grad[4:6]) > 0)
        self.assertTrue(torch.equal(weight.grad[6:], torch.zeros_like(weight.grad[6:])))
        optimizer.step()
        self.assertTrue(torch.equal(weight.detach()[:4], before[:4]))
        self.assertFalse(torch.equal(weight.detach()[4:6], before[4:6]))
        self.assertTrue(torch.equal(weight.detach()[6:], before[6:]))

    def test_loading_checkpoint_restores_brace_rows_in_place(self):
        import torch
        from safetensors.torch import save_file
        from v2.model_io import load_v2_adapter

        weight = torch.nn.Embedding(8, 4)
        before = weight.weight.detach().clone()
        model = Mock()
        model.get_input_embeddings.return_value = weight
        expected = torch.arange(8, dtype=before.dtype).reshape(2, 4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "v2_token_config.json").write_text(json.dumps({
                "base_vocab_size": 4, "added_tokens": ["{", "}"], "token_ids": [4, 5],
            }), encoding="utf-8")
            save_file({"added_embedding_rows": expected}, str(root / "added_embedding_rows.safetensors"))
            with patch("v2.model_io.add_json_tokens", return_value=4), patch("v2.model_io.load_adapter"):
                load_v2_adapter(model, Mock(), root)
        self.assertTrue(torch.equal(weight.weight[4:6], expected))
        self.assertTrue(torch.equal(weight.weight[:4], before[:4]))
        self.assertTrue(torch.equal(weight.weight[6:], before[6:]))


if __name__ == "__main__":
    unittest.main()
