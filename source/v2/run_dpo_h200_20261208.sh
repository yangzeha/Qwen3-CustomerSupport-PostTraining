#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${T5_PYTHON:-/opt/conda/private/envs/graphcl/bin/python}
MODEL=${T5_BASE_MODEL:-/path/to/legacy-model-assets/models/google-t5-t5-base}
OUT=v2/dpo_study_20261208
SFT=v2/runs/sft_lora_r16_jsonrows_v2_seed20261208
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
test -f v2/logs/jsonrows_final_20261208/status
test ! -e "$OUT"
"$PY" -u -m v2.run_dpo_study --model "$MODEL" --data v2/data_v2 --sft-adapter "$SFT/best" \
  --baselines v2/results/jsonrows_final_20261208 --output "$OUT" --per-template 16 --batch-size 4
mkdir "$OUT/sft_training"
cp "$SFT/config.json" "$SFT/summary.json" "$SFT/train_log.jsonl" "$OUT/sft_training/"
cp v2/logs/sft_lora_r16_jsonrows_v2_seed20261208.log "$OUT/sft_training/"
cp v2/logs/jsonrows_final_20261208/checkpoint_reload.json "$OUT/sft_training/"
cp v2/logs/dpo_study_20261208.log "$OUT/supervisor.log"
tar -czf "$OUT.tar.gz.part" "$OUT"
mv "$OUT.tar.gz.part" "$OUT.tar.gz"
sha256sum "$OUT.tar.gz"
