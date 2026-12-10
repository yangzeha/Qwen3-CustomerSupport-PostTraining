#!/usr/bin/env bash
# Verify the saved SFT checkpoint and evaluate it on the frozen splits.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${T5_PYTHON:-/opt/conda/private/envs/graphcl/bin/python}
MODEL=${T5_BASE_MODEL:-/path/to/legacy-model-assets/models/google-t5-t5-base}
RUN=v2/runs/sft_lora_r16_jsonrows_v2_seed20261208
RESULTS=v2/results/jsonrows_final_20261208
REPORT=v2/reports/jsonrows_final_20261208
LOGS=v2/logs/jsonrows_final_20261208
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
test -f "$RUN/summary.json"
test -f "$RUN/best/added_embedding_rows.safetensors"
test ! -e "$RESULTS"
test ! -e "$REPORT"
mkdir -p "$RESULTS" "$LOGS"

"$PY" -u -m v2.evaluate --data v2/data_v2 --split validation --mode lora \
  --model "$MODEL" --adapter "$RUN/best" --output "$RESULTS/sft_validation_reload" \
  > "$LOGS/sft_validation_reload.log" 2>&1
"$PY" - "$RUN" "$RESULTS" "$LOGS" <<'PY'
import csv
import json
import sys
from pathlib import Path

run, results, logs = map(Path, sys.argv[1:])

def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate validation IDs in {path}")
    return indexed

in_memory = read_rows(run / "best_validation" / "request_level_results.csv")
reloaded = read_rows(results / "sft_validation_reload" / "request_level_results.csv")
if not in_memory or in_memory.keys() != reloaded.keys():
    raise ValueError("Validation IDs differ before and after checkpoint reload")
match_count = sum(in_memory[key] == reloaded[key] for key in in_memory)
audit = {"validation_rows": len(in_memory), "identical_rows_after_reload": match_count}
(logs / "checkpoint_reload.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
print(json.dumps(audit), flush=True)
if match_count != len(in_memory):
    raise ValueError("Saved checkpoint does not reproduce all in-memory validation predictions")
PY

for split in test challenge; do
  "$PY" -u -m v2.evaluate --data v2/data_v2 --split "$split" --mode rules \
    --output "$RESULTS/rules_$split" > "$LOGS/rules_$split.log" 2>&1
  "$PY" -u -m v2.evaluate --data v2/data_v2 --split "$split" --mode base \
    --model "$MODEL" --output "$RESULTS/base_$split" > "$LOGS/base_$split.log" 2>&1
  "$PY" -u -m v2.evaluate --data v2/data_v2 --split "$split" --mode lora \
    --model "$MODEL" --adapter "$RUN/best" --output "$RESULTS/sft_$split" \
    > "$LOGS/sft_$split.log" 2>&1
done
"$PY" -u -m v2.report --results "$RESULTS" --run "$RUN" --output "$REPORT" \
  > "$LOGS/report.log" 2>&1

BUNDLE=v2/jsonrows_final_20261208.tar.gz
tar -czf "$BUNDLE.part" "$RUN" "$RESULTS" "$REPORT" "$LOGS" \
  v2/logs/sft_lora_r16_jsonrows_v2_seed20261208.log v2/logs/unittest_json_fix.log \
  v2/data_v2/manifest.json v2/evaluate.py v2/model_io.py v2/train_sft.py \
  v2/report.py v2/run_eval_jsonrows_20261208.sh
mv -- "$BUNDLE.part" "$BUNDLE"
sha256sum "$BUNDLE" > "$BUNDLE.sha256"
printf 'complete\n' > "$LOGS/status"
