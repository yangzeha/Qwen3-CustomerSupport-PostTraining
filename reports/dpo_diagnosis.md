# Qwen3-1.7B DPO diagnostics (Development only)

## Initialization and objective

The policy was loaded from the selected Qwen3-1.7B LoRA SFT adapter (`adapters/lora_sft_final`). The reference is a deep-copied, frozen, eval-mode copy of that same adapter. Before step 1, `run_dpo.py` checks equality of policy/reference sequence log probabilities; at the end it checks that reference gradients remain absent and that LoRA policy parameters changed. Only the 12,845,056 Q/K/V/O LoRA parameters are optimized. Sequence log probabilities sum the target-token log probabilities, including EOS and excluding prompt/padding labels. For causal Qwen, hidden state at position t predicts label at t+1; the source applies this shift explicitly.

The objective is standard DPO for the primary candidate:

`-log sigmoid(beta * ((log pi(chosen)-log pi(rejected)) - (log ref(chosen)-log ref(rejected))))`

with `beta=0.1`, learning rate `1e-6`, batch size 8 and 40 steps. Development checks were saved at step 0, 20 and 40. The auxiliary candidates add `alpha * chosen_completion_CE` with alpha 0.1, 0.3 or 0.5. They are reported separately and are not labeled standard DPO.

## Preference data

See `preference_quality_audit.md` and `datasets/dpo_preference_audit.json`. The 320 chosen answers all pass the frozen scorer and 320 rejected answers all fail it. Mining used 1,600 Train-only examples; the selected SFT produced 1,600/1,600 correct in-sample rollouts, so no actual model-error negatives were available. All pairs therefore use explicitly labeled, independently checked rule negatives (182 wrong-tool and 138 wrong-argument). Mean chosen/rejected lengths were 22.09/22.00 tokens. No Dev, Confirmation or Final Blind request was used to construct a pair.

## Development comparison

| Candidate | Step selected within run | Success | Tool accuracy | Argument exact | JSON valid | Clarification | Refusal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Selected LoRA SFT | — | 779/800 (97.375%) | 782/800 (97.75%) | 779/800 (97.375%) | 800/800 (100%) | 279/300 (93.00%) | 100/100 (100%) |
| Standard DPO | 40 | 782/800 (97.75%) | 799/800 (99.875%) | 783/800 (97.875%) | 800/800 (100%) | 283/300 (94.33%) | 100/100 (100%) |
| DPO + SFT CE, alpha=0.1 | 40 | 782/800 (97.75%) | 797/800 (99.625%) | 785/800 (98.125%) | 800/800 (100%) | 285/300 (95.00%) | 100/100 (100%) |
| DPO + SFT CE, alpha=0.3 | 40 | 776/800 (97.00%) | 789/800 (98.625%) | 787/800 (98.375%) | 800/800 (100%) | 287/300 (95.67%) | 100/100 (100%) |
| DPO + SFT CE, alpha=0.5 | 20 | 792/800 (99.00%) | 795/800 (99.375%) | 792/800 (99.00%) | 800/800 (100%) | 292/300 (97.33%) | 100/100 (100%) |

Within the standard DPO run, the best nonzero checkpoint (step 40) was selected using Development, compared against the step-0 SFT baseline. The auxiliary alpha=0.5 run peaked at step 20 and was retained as a distinct internal candidate. These results are Development-based model-selection observations only; they are not Confirmation or Final Blind results and do not establish generalization.

| Run | Steps run | Wall time including validation | Peak allocated GPU memory | Peak reserved GPU memory | Effective trainable parameters |
|---|---:|---:|---:|---:|---:|
| Standard DPO | 40 | 88.54 s | 45,827.32 MiB | 47,252 MiB | 12,845,056 |
| Auxiliary alpha=0.1 | 40 | 124.41 s | 67,590.51 MiB | 69,428 MiB | 12,845,056 |
| Auxiliary alpha=0.3 | 40 | 123.76 s | 67,590.51 MiB | 69,428 MiB | 12,845,056 |
| Auxiliary alpha=0.5 | 40 | 123.37 s | 67,590.51 MiB | 69,428 MiB | 12,845,056 |

The selected standard DPO adapter was reloaded twice from disk and produced identical raw and parsed greedy outputs on the first 32 Development prompts (`reports/dpo_roundtrip.json`).

## Interpretation and caveats

Standard DPO improved Development task success by 3/800 cases over the SFT baseline, mainly reducing tool errors; it also introduced one unknown-intent/invalid-tool output and retained 17 argument errors. The auxiliary alpha=0.5 candidate reached 792/800 on Development, with 8 remaining failures (5 wrong tools and 3 wrong arguments), but its gain must be checked only once on the predeclared Confirmation and Final Blind splits after every model is locked. The synthetic tasks and in-sample preference mining limit claims about real customer-service generalization.

Raw step-level sequence log probabilities, DPO loss, preference margins and gradient norms are retained in `runs/dpo_standard/steps.jsonl` and each auxiliary run's `steps.jsonl`. The full per-checkpoint metrics and configs remain under `runs/` on the H200 node.
