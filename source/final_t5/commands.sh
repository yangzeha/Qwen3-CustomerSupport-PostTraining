#!/usr/bin/env bash
set -euo pipefail

# Run from source/ using the existing CUDA environment and local T5-base snapshot.
PYTHON=${PYTHON:-python}
BASE_MODEL=${BASE_MODEL:?Set BASE_MODEL to the local T5-base weight directory}
DATA=${DATA:-../frozen}
RUN=${RUN:-../reproduce}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4

# Generation used this entrypoint, then the score and data hashes were frozen.
# "$PYTHON" -m final_t5.data --out ../frozen_new

"$PYTHON" -m final_t5.train_sft --data "$DATA" --out "$RUN" --model "$BASE_MODEL"
"$PYTHON" -m final_t5.train_dpo --data "$DATA" --out "$RUN" --model "$BASE_MODEL"
"$PYTHON" -m final_t5.run_experiment --data "$DATA" --out "$RUN" --model "$BASE_MODEL"

# The original run used a detached SFT process, then finish.sh.
# Following an LR run-name collision, --resume reused the first completed candidate.
# "$PYTHON" -m final_t5.train_sft --data ../frozen --out ../run --model "$BASE_MODEL" --resume
# "$PYTHON" -m final_t5.inference --model full --root ../run --data ../frozen "Where is the parcel for ORD370050?"
