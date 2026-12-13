#!/usr/bin/env bash
set -euo pipefail
cd /workspace/client-service-chatbot
export PYTHONPATH=src HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
python=/venv/main/bin/python
out=runs/adapter-benchmarks
mkdir -p "$out"
exec > >(tee -a "$out/session.log") 2>&1
trap 'echo $? > "$out/session.exit"' EXIT

run() {
    local name=$1
    shift
    if [[ -e "$out/$name/benchmark.json" ]]; then return 0; fi
    if "$python" -m customer_support.benchmark_adapters --output-dir "$out/$name" "$@" > "$out/$name.log" 2>&1; then
        cat "$out/$name/benchmark.json"
    elif grep -qi 'CUDA out of memory' "$out/$name.log"; then
        echo "$name: CUDA out of memory"
        return 2
    else
        tail -n 35 "$out/$name.log"
        return 1
    fi
}

has_headroom() {
    "$python" - "$out/$1/benchmark.json" "$out/$2/benchmark.json" "$3" <<'PY'
import json
import sys
from pathlib import Path

low, high = (json.loads(Path(path).read_text()) for path in sys.argv[1:3])
target = int(sys.argv[3])
slope = max(0, high["peak_reserved_mib"] - low["peak_reserved_mib"]) / (high["batch"] - low["batch"])
estimate = high["peak_reserved_mib"] + slope * (target - high["batch"])
print(f"Batch {target} projected reservation {estimate:.0f} MiB (guardrail 20 GiB)")
sys.exit(estimate > 20 * 1024)
PY
}

run lora-b2-on --batch 2
if run lora-b4-on --batch 4; then
    if run lora-b8-on --batch 8; then
        if has_headroom lora-b4-on lora-b8-on 16; then
            run lora-b16-on --batch 16 || test "$?" = 2
        else
            echo 'lora-b16-on: skipped for projected VRAM'
        fi
    else test "$?" = 2; fi
else test "$?" = 2; fi

if run lora-b2-off --batch 2 --no-checkpointing; then
    if run lora-b4-off --batch 4 --no-checkpointing; then
        if has_headroom lora-b2-off lora-b4-off 8; then
            run lora-b8-off --batch 8 --no-checkpointing || test "$?" = 2
        else
            echo 'lora-b8-off: skipped for projected VRAM'
        fi
    else test "$?" = 2; fi
else test "$?" = 2; fi

"$python" -c 'import torch; print(f"torch=={torch.__version__}")' > "$out/torch-constraint.txt"
"$python" -m pip install -c "$out/torch-constraint.txt" bitsandbytes==0.51.0
"$python" -m pip check
batch=$("$python" - "$out" <<'PY'
import json
import sys
from pathlib import Path

results = [json.loads(path.read_text()) for path in Path(sys.argv[1]).glob("lora-*-on/benchmark.json")]
safe = [item for item in results if item["peak_reserved_mib"] <= 20 * 1024]
print(max(safe, key=lambda item: item["examples_per_second"])["batch"] if safe else 2)
PY
)
if run "qlora-b$batch-on" --batch "$batch" --qlora; then
    :
else
    rc=$?
    if [[ $rc != 2 || $batch == 2 ]]; then exit "$rc"; fi
    run qlora-b2-on --batch 2 --qlora
fi
