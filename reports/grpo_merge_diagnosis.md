# GRPO smoke: LoRA merge parity check

## Merge diagnosis and smoke history

The first GRPO smoke stopped before `GRPOTrainer` construction or optimizer updates. The retained traceback in `logs/grpo_dpo_smoke.log` reports `LoRA merge changed reference logits by 0.3125` under BF16 autocast. No GRPO weights were trained in that attempt.

## Diagnosis

The custom LoRA forward computes the frozen base linear branch and low-rank branch separately, then adds them. `merge_custom_adapter()` adds the FP32 low-rank delta into the FP32 base weight before one linear operation. The independent parity probe on 16 Development prompts measured FP32 max absolute logit difference `0.0015907288`, BF16 max absolute difference `4.625`, BF16 next-token argmax agreement `81.25%`, and greedy raw/parsed output agreement `16/16` for the normal generation path. However, the full 800-row Development step-zero evaluation of the merged GRPO start differed from the direct DPO checkpoint on 11 predictions and fell from 782/800 to 771/800. Thus the small-prompt greedy probe was insufficient to certify full-split parity.

The BF16 logit check alone conflated arithmetic rounding with functional equivalence. The subsequent full Development comparison showed that merging can change edge-case tool names and clarification reasons, so the final GRPO path no longer merges the DPO adapter.

An intermediate smoke passed reference equality and LoRA-only checks and trained 10 steps, but its summary writer used a stale callback-list reference and failed at run finalization. Its raw rewards, Trainer state, checkpoints and step-zero/step-10 Development predictions are retained under `runs/grpo_dpo_smoke_fix2/`; it is diagnostic only. That merged-start run had 11/12 sampled reward groups with zero variance and near-zero gradients at late steps, so it is not used as the formal GRPO candidate.

The first nested-adapter attempt reached the trainability check and caught that PEFT's generic name-based rule also marked the old custom DPO parameters trainable. It stopped before optimizer creation/training; the traceback remains in `logs/grpo_dpo_smoke_nested.log`.

The final approach preserves the selected DPO adapter in its original custom wrappers and attaches the new PEFT LoRA to each wrapper's inner `.base` linear. After PEFT injection, the 12,845,056 old custom DPO parameters are explicitly frozen before the Trainer builds its optimizer. This keeps the original DPO policy intact and allows TRL to disable only the new GRPO adapter for the reference. The pre-PEFT DPO logits are compared against both step-zero policy and disabled-adapter reference logits. The assertion requires that only the new PEFT LoRA parameters train.

## Compatibility fix

The GRPO reward function, sampling objective and TRL trainer loss are unchanged. The new nested-adapter smoke uses a distinct run directory; earlier failures and diagnostic outputs remain untouched.
