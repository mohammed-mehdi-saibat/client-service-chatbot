#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
commit=${1:?Pass the exact pre-training Git commit}
[[ $commit =~ ^[0-9a-f]{40}$ ]] || exit 2
if [[ -f SOURCE_COMMIT ]]; then
    [[ $(cat SOURCE_COMMIT) == "$commit" ]] || exit 2
else
    [[ $(git rev-parse HEAD) == "$commit" && -z $(git status --porcelain) ]] || exit 2
fi
python=${TRAINING_PYTHON:-/venv/main/bin/python}
export PYTHONPATH="$root/src" HF_HOME="${HF_HOME:-/workspace/.hf_home}" PYTHONUNBUFFERED=1
runs="$root/runs/full-$commit"
mkdir -p "$runs"
exec 9>"$root/runs/full-training.lock"
flock -n 9 || { echo 'Another full-training workflow already holds the lock'; exit 1; }
exec >>"$runs/orchestration.log" 2>&1

run() {
    local method=$1 dir="$runs/$1" code
    mkdir -p "$dir"
    if [[ -s "$dir/complete.json" ]]; then
        printf '%s\talready_complete\n' "$(date -u +%FT%TZ)" >> "$dir/status.tsv"
        echo 0 > "$dir/exit-code"
        return
    fi
    if [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; then
        echo "GPU already has a compute process. Aborting $method."
        return 1
    fi
    printf '%s\tstarted\n' "$(date -u +%FT%TZ)" >> "$dir/status.tsv"
    printf 'running\n' > "$dir/exit-code"
    if "$python" -m customer_support.train_full "$method" --output-dir "$dir" --source-commit "$commit" >> "$dir/train.log" 2>&1; then
        code=0
    else
        code=$?
    fi
    printf '%s\tended\t%s\n' "$(date -u +%FT%TZ)" "$code" >> "$dir/status.tsv"
    echo "$code" > "$dir/exit-code"
    [[ $code == 0 && -s "$dir/complete.json" ]]
}

backup() {
    local method=$1 archive="$runs/$1.tar"
    if [[ ! -s "$archive" || ! -s "$runs/$method.json" ]]; then
        "$python" scripts/plot_training.py "$runs/$method" || echo "Plot generation failed for $method"
        "$python" scripts/archive_training.py "$archive" --experiment "$runs/$method"
    fi
}

run lora
backup lora
run qlora
backup qlora
