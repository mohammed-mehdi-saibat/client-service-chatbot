#!/usr/bin/env bash
set -euo pipefail
cd /workspace/client-service-chatbot
out=runs/adapter-benchmarks
python=/venv/main/bin/python
export PYTHONPATH=src HF_HOME=/workspace/.hf_home PYTHONUNBUFFERED=1
exec > >(tee -a "$out/stress-session.log") 2>&1
trap 'echo $? > "$out/stress-session.exit"' EXIT

while tmux has-session -t '=chatbot-benchmarks' 2>/dev/null; do sleep 3; done
test "$(cat "$out/session.exit")" = 0
"$python" - "$out" <<'PY' > "$out/stress-candidates.txt"
import json
import sys
from pathlib import Path

results = [json.loads(p.read_text()) for p in Path(sys.argv[1]).glob("*/benchmark.json")]
for method, checkpointing in [("lora", True), ("lora", False), ("qlora", True)]:
    group = [r for r in results if r["method"] == method and
             r["gradient_checkpointing"] == checkpointing and r["peak_reserved_mib"] <= 20 * 1024]
    for record in sorted(group, key=lambda r: r["examples_per_second"], reverse=True):
        print(method, "on" if checkpointing else "off", record["batch"])
PY

while read -r method checkpointing batch; do
    if [[ -e "$out/stress-$method-$checkpointing-passed" ]]; then continue; fi
    name="stress-$method-b$batch-$checkpointing"
    flags=()
    if [[ $method == qlora ]]; then flags+=(--qlora); fi
    if [[ $checkpointing == off ]]; then flags+=(--no-checkpointing); fi
    if "$python" -m customer_support.benchmark_adapters --longest --steps 2 --batch "$batch" \
            "${flags[@]}" --output-dir "$out/$name" > "$out/$name.log" 2>&1; then
        cat "$out/$name/benchmark.json"
        if "$python" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["peak_reserved_mib"] > 20 * 1024)' "$out/$name/benchmark.json"; then
            touch "$out/stress-$method-$checkpointing-passed"
        else
            echo "$name: completed above the 20 GiB reservation guardrail"
        fi
    elif grep -qi 'CUDA out of memory' "$out/$name.log"; then
        echo "$name: CUDA out of memory"
    else
        tail -n 35 "$out/$name.log"
        exit 1
    fi
done < "$out/stress-candidates.txt"
