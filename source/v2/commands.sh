#!/usr/bin/env bash
# Reproduction commands for a fresh V2 run. Existing V1/V2 results must not be overwritten.
set -euo pipefail
cd /path/to/experiments/t5-ticket-lora-repro-20261204
PY=/opt/conda/private/envs/graphcl/bin/python
MODEL=/path/to/legacy-model-assets/models/google-t5-t5-base
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

# Dataset was generated locally before training, then uploaded with its SHA-256 manifest.
$PY -m unittest discover -s v2/tests -v > v2/logs/unittest.log 2>&1
$PY -u -m v2.train_sft --data v2/data_v2 --output v2/runs/sft_lora_r16_seed20261207 --model "$MODEL" --epochs 3 --patience 1 --batch-size 16 --eval-batch-size 16 --rank 16 --alpha 32 --dropout 0.05 --lr 0.001 --seed 20261207 > v2/logs/sft_lora_r16_seed20261207.log 2>&1

# Run these only after validation checkpoint selection; never tune from test/challenge.
for split in test challenge; do
  $PY -u -m v2.evaluate --data v2/data_v2 --split "$split" --mode rules --output "v2/results/rules_$split" > "v2/logs/rules_$split.log" 2>&1
  $PY -u -m v2.evaluate --data v2/data_v2 --split "$split" --mode base --model "$MODEL" --output "v2/results/base_$split" > "v2/logs/base_$split.log" 2>&1
  $PY -u -m v2.evaluate --data v2/data_v2 --split "$split" --mode lora --model "$MODEL" --adapter v2/runs/sft_lora_r16_seed20261207/best --output "v2/results/sft_$split" > "v2/logs/sft_$split.log" 2>&1
done
$PY -u -m v2.report --results v2/results --run v2/runs/sft_lora_r16_seed20261207 --output v2/reports > v2/logs/report.log 2>&1
