#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${T5_PYTHON:-/opt/conda/private/envs/graphcl/bin/python}
MODEL=${T5_BASE_MODEL:-/path/to/legacy-model-assets/models/google-t5-t5-base}
OUT=${T5_REPAIR_RUN:-v2/dpo_repair_study_20261208_v2}
LOG=${T5_REPAIR_LOG:-v2/logs/dpo_repair_study_20261208_v2.log}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
test ! -e "$OUT"
"$PY" -u -m v2.run_dpo_repair --prior v2/dpo_study_20261208 --data v2/data_v2 --model "$MODEL" --output "$OUT"
cp "$LOG" "$OUT/supervisor.log"
tar -czf "$OUT.tar.gz.part" "$OUT"
mv "$OUT.tar.gz.part" "$OUT.tar.gz"
sha256sum "$OUT.tar.gz"
