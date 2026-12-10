import math
import unittest

import torch

from v2.data import build_split
from v2.dpo_pairs import ERRORS, corrupt, failure_kind
from v2.train_dpo import dpo_loss, sum_target_logps


class DPOTests(unittest.TestCase):
    def test_target_logps_include_eos_and_exclude_padding(self):
        logits = torch.log(torch.tensor([[[.2, .3, .5], [.1, .6, .3], [.7, .2, .1]]]))
        labels = torch.tensor([[2, 1, -100]])
        torch.testing.assert_close(sum_target_logps(logits, labels), torch.tensor([math.log(.5 * .6)]))

    def test_equal_reference_and_policy_initial_loss_and_gradient(self):
        policy = torch.tensor([-4., -9.], requires_grad=True)
        reference = policy.detach().clone().requires_grad_(True)
        loss, margin = dpo_loss(policy, reference, .1)
        loss.backward()
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        self.assertEqual(margin.item(), 0.)
        self.assertLess(policy.grad[0].item(), 0.)
        self.assertGreater(policy.grad[1].item(), 0.)
        self.assertIsNone(reference.grad)

    def test_corruptions_create_real_labeled_errors_for_all_intents(self):
        import random
        rows, _ = build_split("train")
        samples = {r["scenario"]: r for r in rows}
        for row in samples.values():
            self.assertIsNone(failure_kind(row, row["target"]))
            for error in ERRORS:
                self.assertEqual(failure_kind(row, corrupt(row, error, random.Random(2))), error)


if __name__ == "__main__":
    unittest.main()
