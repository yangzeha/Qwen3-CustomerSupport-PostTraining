#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-/opt/conda/private/envs/graphcl/bin/python}
BASE_MODEL=${BASE_MODEL:-/path/to/legacy-model-assets/models/google-t5-t5-base}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
while [ ! -s ../run/lora/summary.json ]; do
    if ! ps -p "$(cat ../sft.pid)" -o stat= | grep -Eq '^[^Z]'; then
        echo "SFT stopped before writing its summary." >&2
        exit 2
    fi
    sleep 10
done
"$PYTHON" -m final_t5.train_dpo --data ../frozen --out ../run --model "$BASE_MODEL" > ../dpo.log 2>&1
"$PYTHON" -m final_t5.run_experiment --data ../frozen --out ../run --model "$BASE_MODEL" > ../formal.log 2>&1
cd ..
sha256sum run/full/best/model.safetensors > full_weights.sha256
tar -czf evidence.tar.gz.part --exclude='model.safetensors' --exclude='__pycache__' frozen run source sft.log dpo.log formal.log full_weights.sha256
mv evidence.tar.gz.part evidence.tar.gz
sha256sum evidence.tar.gz > evidence.tar.gz.sha256
