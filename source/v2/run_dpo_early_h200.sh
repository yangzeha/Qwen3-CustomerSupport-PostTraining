#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${T5_PYTHON:-/opt/conda/private/envs/graphcl/bin/python}
MODEL=${T5_BASE_MODEL:-/path/to/legacy-model-assets/models/google-t5-t5-base}
RUN=v2/dpo_repair_study_20261208_v2
OUT=v2/dpo_repair_early_stop_20261208
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
timeout 1800 bash -c 'until test -f "$1.tar.gz"; do sleep 20; done' _ "$RUN"
"$PY" -u -m v2.repair_early_stop --run "$RUN" --prior v2/dpo_study_20261208 --data v2/data_v2 --model "$MODEL" --output "$OUT"
cp v2/logs/dpo_repair_early_stop_20261208.log "$OUT/supervisor.log"
tar -czf "$OUT.tar.gz.part" "$OUT"
mv "$OUT.tar.gz.part" "$OUT.tar.gz"
sha256sum "$OUT.tar.gz"
