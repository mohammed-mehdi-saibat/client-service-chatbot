#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" HF_HOME="${HF_HOME:-/workspace/.hf_home}" PYTHONUNBUFFERED=1
python=${EVAL_PYTHON:-/venv/main/bin/python}
archives=${1:?Pass the verified full-training archive directory}
export EVAL_HOURLY_RATE_USD=${EVAL_HOURLY_RATE_USD:?Pass the instance hourly rental rate}
commit=$(cat EVALUATION_SOURCE_COMMIT)
[[ $commit =~ ^[a-f0-9]{40}$ ]]
run="runs/comparative-$commit"
mkdir -p "$run"
exec 9>runs/comparative-evaluation.lock
flock -n 9 || { echo 'An evaluation already holds the lock'; exit 1; }
if [[ -s "$run/exit-code" && $(cat "$run/exit-code") == 0 && -s "$run.tar" && -s "$run.json" ]]; then
    exit 0
fi
exec >>"$run/orchestration.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$run/exit-code"' EXIT
echo running > "$run/exit-code"
evaluate() { "$python" -m customer_support.evaluate "$@" --archives "$archives"; }
phase() { printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$1" | tee -a "$run/status.tsv"; }

if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
    echo 'The GPU already has a compute process'
    exit 1
fi
phase preflight
evaluate verify

if [[ ! -s "$run/benchmark.json" ]]; then
    phase benchmark
    smoke="$run/smoke"
    batch="$smoke/base/00000.json"
    if [[ ! -s "$batch" ]]; then
        evaluate generate --smoke-limit 32 --batch-budget 1 --output "$smoke" >> "$run/smoke.log" 2>&1
    fi
    sha256sum "$batch" > "$run/resume.sha256"
    before=$(stat -c %y "$batch")
    evaluate generate --smoke-limit 32 --output "$smoke" >> "$run/smoke.log" 2>&1
    sha256sum -c "$run/resume.sha256"
    [[ $(stat -c %y "$batch") == "$before" ]]
    evaluate score-smoke --output "$smoke" >> "$run/smoke.log" 2>&1
    "$python" - "$run" <<'PY'
import json
import os
import sys
from pathlib import Path
from customer_support.eval_data import write_json

root = Path(sys.argv[1])
scores = json.loads((root / "smoke/smoke-scores.json").read_text())
manifest = json.loads((root / "smoke/generation.json").read_text())
rate = float(os.environ["EVAL_HOURLY_RATE_USD"])
hours = {name: row["generation_seconds"] * manifest["test"]["examples"] / scores["examples"] / 3600
         for name, row in scores["models"].items()}
result = {"estimated_generation_hours": hours, "hourly_rate_usd": rate,
          "estimated_generation_compute_usd": sum(hours.values()) * rate,
          "smoke_examples_per_model": scores["examples"], "resume_saved_batch_verified": True}
write_json(root / "benchmark.json", result)
print(json.dumps(result, indent=2), flush=True)
PY
fi

phase full_generation
evaluate generate --output "$run/full" >> "$run/generate.log" 2>&1
phase scoring
if [[ ! -s "$run/full/scores.json" ]]; then
    evaluate score --output "$run/full" >> "$run/score.log" 2>&1
fi
phase blinded_review
if [[ ! -s "$run/full/review.csv" || ! -s "$run/full/review-key.json" ]]; then
    evaluate review --output "$run/full" >> "$run/review.log" 2>&1
fi
phase packaging
"$python" scripts/archive_evaluation.py "$run"
phase complete
