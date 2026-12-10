# Train-only DPO preference audit

## Scope and provenance

The preference mining run used only `datasets/frozen_v2/train.jsonl` and the selected LoRA SFT adapter. It sampled 1,600 training requests (200 per scenario) for greedy rollouts. The held-out Development, Confirmation, and Final Blind prompts were not used to construct pairs. The model completed all 1,600 sampled training requests successfully under the frozen business scorer, so this run produced **zero actual model-error negatives**. This is an in-sample result and does not establish generalization.

## Frozen pair summary

The DPO run consumed 320 unique Train-only preference pairs. All 320 chosen targets passed the business scorer; all 320 rejected targets failed it. Every rejected answer was rule-generated and independently re-scored. No invalid-format negatives were selected.

| Item | Observed |
|---|---:|
| Rollout requests | 1,600 |
| Rollout task successes | 1,600 |
| Actual model-error negatives | 0 |
| Verified-rule negatives | 320 |
| Chosen scorer passes | 320/320 |
| Rejected scorer failures | 320/320 |
| Unique preference requests | 320 |
| Wrong-tool negatives | 182 |
| Wrong-argument negatives | 138 |
| Mean chosen length | 22.0875 tokens |
| Mean rejected length | 22.0000 tokens |
| Mean absolute length difference | 1.26875 tokens |
| Format negatives | 0 |

## Scenario coverage

| Scenario | Pairs |
|---|---:|
| Refusal | 42 |
| Cancel request | 41 |
| Refund check | 49 |
| Missing information | 28 |
| Logistics query | 47 |
| Ambiguous request | 34 |
| Order query | 44 |
| Invalid/unsupported | 35 |

## Interpretation

These pairs provide checked supervision for wrong-tool and wrong-argument decisions with closely matched target lengths. They do **not** satisfy a claim that the negatives came from the model's actual failures: the SFT model made no errors on the 1,600 sampled, in-sample Train rollouts. The 320 rule negatives are an explicit limitation of this DPO experiment. Pair generation and the scorer audit are in `source/run_dpo.py`; exact records and raw model rollouts are retained under `runs/dpo_standard/` on the H200 node.
