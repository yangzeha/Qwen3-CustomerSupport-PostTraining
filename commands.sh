#!/usr/bin/env bash
set -euo pipefail
PROJECT=/path/to/Qwen3-CustomerSupport-PostTraining
BASE=/path/to/Qwen3-CustomerSupport-PostTraining/models/Qwen3-1.7B
PY=$PROJECT/.grpo-venv/bin/python
DATA=$PROJECT/datasets/frozen_v2
SRC=$PROJECT/source
cd "$SRC"
mkdir -p "$PROJECT/runs" "$PROJECT/logs"
run_sft() {
  local name=$1 scope=$2 rank=$3 lr=$4
  "$PY" run_sft.py --base "$BASE" --arch qwen --data "$DATA" \
    --out "$PROJECT/runs/$name" --train train --method lora \
    --scope "$scope" --rank "$rank" --lr "$lr" --batch 16 \
    --eval-batch 32 --epochs 1
}
run_sft qkvo_r32_lr1e4 attention 32 0.0001 >"$PROJECT/logs/qkvo_r32_lr1e4.log" 2>&1
run_sft qkvo_r64_lr1e4 attention 64 0.0001 >"$PROJECT/logs/qkvo_r64_lr1e4.log" 2>&1
run_sft qkvo_r128_lr1e4 attention 128 0.0001 >"$PROJECT/logs/qkvo_r128_lr1e4.log" 2>&1
run_sft qkvo_r64_lr5e5 attention 64 0.00005 >"$PROJECT/logs/qkvo_r64_lr5e5.log" 2>&1
run_sft attention_ffn_r64_lr1e4 attention_ffn 64 0.0001 >"$PROJECT/logs/attention_ffn_r64_lr1e4.log" 2>&1
"$PY" "$SRC/run_sft.py" --base "$BASE" --arch qwen --data "$DATA" \
  --out "$PROJECT/runs/sft_qkvo_r32_3ep" --train train --method lora \
  --scope attention --rank 32 --lr 0.0001 --batch 16 --eval-batch 32 \
  --epochs 3 >"$PROJECT/logs/sft_qkvo_r32_3ep.log" 2>&1
"$PY" "$SRC/select_sft.py" --project "$PROJECT"
"$PY" "$SRC/run_dpo.py" --arch qwen --base "$BASE" --data "$DATA" \
  --checkpoint "$PROJECT/adapters/lora_sft_final" --out "$PROJECT/runs/dpo_standard" \
  --lr 0.000001 --beta 0.1 --steps 40 --batch 8 --eval-batch 32 \
  >"$PROJECT/logs/dpo_standard.log" 2>&1
for ALPHA in 0.1 0.3 0.5; do
  TAG=${ALPHA/./p}
  "$PY" "$SRC/run_dpo.py" --arch qwen --base "$BASE" --data "$DATA" \
    --checkpoint "$PROJECT/adapters/lora_sft_final" --out "$PROJECT/runs/dpo_aux_${TAG}" \
    --lr 0.000001 --beta 0.1 --steps 40 --batch 8 --eval-batch 32 \
    --sft-alpha "$ALPHA" --pairs "$PROJECT/runs/dpo_standard/preference_train.jsonl" \
    >"$PROJECT/logs/dpo_aux_${TAG}.log" 2>&1
done
"$PY" "$SRC/select_dpo.py" --project "$PROJECT" --runs \
  dpo_standard dpo_aux_0p1 dpo_aux_0p3 dpo_aux_0p5
"$PY" "$SRC/grpo_train.py" --project "$PROJECT" --source "$SRC" \
  --data "$DATA" --base "$BASE" --checkpoint "$PROJECT/adapters/lora_dpo_best" \
  --output "$PROJECT/runs/grpo_dpo_smoke" --predictions "$PROJECT/predictions/grpo_dpo_smoke" \
  --steps 10 --num-generations 4 --temperature 0.7 --beta 0.02 --lr 1e-6 --rank 32 \
  --eval-steps 10 >"$PROJECT/logs/grpo_dpo_smoke.log" 2>&1
# The first smoke above stopped before training because a BF16-only merge check
# was too strict. The FP32 + greedy-parity-checked retry is isolated below.
"$PY" "$SRC/grpo_train.py" --project "$PROJECT" --source "$SRC" \
  --data "$DATA" --base "$BASE" --checkpoint "$PROJECT/adapters/lora_dpo_best" \
  --output "$PROJECT/runs/grpo_dpo_smoke_mergefix" --predictions "$PROJECT/predictions/grpo_dpo_smoke_mergefix" \
  --steps 10 --num-generations 4 --temperature 0.7 --beta 0.02 --lr 1e-6 --rank 32 \
  --eval-steps 10 >"$PROJECT/logs/grpo_dpo_smoke_mergefix.log" 2>&1
"$PY" "$SRC/grpo_train.py" --project "$PROJECT" --source "$SRC" \
  --data "$DATA" --base "$BASE" --checkpoint "$PROJECT/adapters/lora_dpo_best" \
  --output "$PROJECT/runs/grpo_dpo_smoke_fix2" --predictions "$PROJECT/predictions/grpo_dpo_smoke_fix2" \
  --steps 10 --num-generations 4 --temperature 0.7 --beta 0.02 --lr 1e-6 --rank 32 \
  --eval-steps 10 >"$PROJECT/logs/grpo_dpo_smoke_fix2.log" 2>&1
"$PY" "$SRC/grpo_train.py" --project "$PROJECT" --source "$SRC" \
  --data "$DATA" --base "$BASE" --checkpoint "$PROJECT/adapters/lora_dpo_best" \
  --output "$PROJECT/runs/grpo_dpo_smoke_fix3" --predictions "$PROJECT/predictions/grpo_dpo_smoke_fix3" \
  --steps 10 --num-generations 4 --temperature 0.7 --beta 0.02 --lr 1e-6 --rank 32 \
  --eval-steps 10 >"$PROJECT/logs/grpo_dpo_smoke_fix3.log" 2>&1
"$PY" "$SRC/grpo_train.py" --project "$PROJECT" --source "$SRC" \
  --data "$DATA" --base "$BASE" --checkpoint "$PROJECT/adapters/lora_dpo_best" \
  --output "$PROJECT/runs/grpo_dpo_smoke_nested" --predictions "$PROJECT/predictions/grpo_dpo_smoke_nested" \
  --steps 10 --num-generations 6 --temperature 1.0 --beta 0.02 --lr 1e-6 --rank 32 \
  --eval-steps 10 >"$PROJECT/logs/grpo_dpo_smoke_nested.log" 2>&1
"$PY" "$SRC/grpo_train.py" --project "$PROJECT" --source "$SRC" \
  --data "$DATA" --base "$BASE" --checkpoint "$PROJECT/adapters/lora_dpo_best" \
  --output "$PROJECT/runs/grpo_dpo_smoke_nested_fix" --predictions "$PROJECT/predictions/grpo_dpo_smoke_nested_fix" \
  --steps 10 --num-generations 6 --temperature 1.0 --beta 0.02 --lr 1e-6 --rank 32 \
  --eval-steps 10 >"$PROJECT/logs/grpo_dpo_smoke_nested_fix.log" 2>&1

# 2026-12-10 new H200 node continuation (no network required)
# Base model uploaded from the local verified directory; all listed SHA-256 checks passed.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$PROJECT"
PYTHONPATH=source "$PY" -m py_compile source/evaluate_models.py
PYTHONPATH=source "$PY" source/build_v2_data.py --previous "$PROJECT/datasets/frozen_v2" --out "$PROJECT/datasets/frozen_v2_complete"

# GRPO smoke: DPO init, isolated output directory.
PYTHONPATH=source nohup "$PY" source/grpo_train.py --project "$PROJECT" --source "$SRC" \
  --data "$PROJECT/datasets/frozen_v2" --base "$BASE" \
  --checkpoint "$PROJECT/adapters/lora_dpo_best" \
  --output "$PROJECT/runs/grpo_dpo_smoke_nested_fix" \
  --predictions "$PROJECT/predictions/grpo_dpo_smoke_nested_fix" \
  --steps 10 --num-generations 6 --temperature 1.0 --beta 0.02 --lr 1e-6 --rank 32 \
  --eval-steps 10 > "$PROJECT/logs/grpo_dpo_smoke_nested_fix.log" 2>&1

# DPO -> GRPO validation run (Development only; selected step was 0).
PYTHONPATH=source nohup "$PY" source/grpo_train.py --project "$PROJECT" --source "$SRC" \
  --data "$PROJECT/datasets/frozen_v2" --base "$BASE" \
  --checkpoint "$PROJECT/adapters/lora_dpo_best" \
  --output "$PROJECT/runs/grpo_dpo_lr3e7_t1p2_g8_30" \
  --predictions "$PROJECT/predictions/grpo_dpo_lr3e7_t1p2_g8_30" \
  --steps 30 --num-generations 8 --temperature 1.2 --beta 0.02 --lr 3e-7 --rank 32 \
  --eval-steps 10 20 30 > "$PROJECT/logs/grpo_dpo_lr3e7_t1p2_g8_30.log" 2>&1

# LoRA SFT -> GRPO control (Development only; selected step was 0).
PYTHONPATH=source nohup "$PY" source/grpo_train.py --project "$PROJECT" --source "$SRC" \
  --data "$PROJECT/datasets/frozen_v2" --base "$BASE" \
  --checkpoint "$PROJECT/adapters/lora_sft_final" \
  --output "$PROJECT/runs/grpo_sft_lr3e7_t1p2_g8_20" \
  --predictions "$PROJECT/predictions/grpo_sft_lr3e7_t1p2_g8_20" \
  --steps 20 --num-generations 8 --temperature 1.2 --beta 0.02 --lr 3e-7 --rank 32 \
  --eval-steps 10 20 > "$PROJECT/logs/grpo_sft_lr3e7_t1p2_g8_20.log" 2>&1

# Locked confirmation/final-blind evaluation command template.
# A complete --lock JSON is mandatory for --split final_blind. No model selection after lock.
EVAL_ARGS=(--base "$BASE" --lora "$PROJECT/adapters/lora_sft_final" \
  --dpo "$PROJECT/adapters/lora_dpo_best" \
  --grpo "$PROJECT/runs/grpo_dpo_lr3e7_t1p2_g8_30/adapter" \
  --grpo-nonzero "$PROJECT/runs/grpo_dpo_lr3e7_t1p2_g8_30/trainer/checkpoint-10" \
  --aux "$PROJECT/adapters/lora_dpo_sft_aux_best" \
  --sft-grpo "$PROJECT/runs/grpo_sft_lr3e7_t1p2_g8_20/trainer/checkpoint-20" \
  --data "$PROJECT/datasets/frozen_v2_complete")
PYTHONPATH=source "$PY" source/evaluate_models.py "${EVAL_ARGS[@]}" \
  --split confirmation --output "$PROJECT/predictions/confirmation_locked_20261210"
PYTHONPATH=source "$PY" source/evaluate_models.py "${EVAL_ARGS[@]}" \
  --split final_blind --lock "$PROJECT/reports/final_model_lock_20261210.json" \
  --output "$PROJECT/predictions/final_blind_locked_20261210"
