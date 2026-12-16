#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
out=${1:-runs/serving/grid}
port=${BENCHMARK_PORT:-8520}
mkdir -p "$out"
server=
stop_server() {
    if [[ -n $server ]]; then
        kill -- "-$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
        server=
    fi
}
trap stop_server EXIT
trap 'exit 130' INT TERM
complete_result() {
    python -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(bool(r["errors"]) or r["successful_requests"] != len(r["prompts"]) * r["repeats"])' "$1"
}
for backend in vllm transformers; do
    pending=()
    for level in 1 2 4; do
        result="$out/$backend-c$level.json"
        if [[ -f $result ]]; then
            if complete_result "$result"; then continue; fi
            mv -- "$result" "$result.failed.$(date +%s)"
        fi
        pending+=("$level")
    done
    if [[ ${#pending[@]} == 0 && -s $out/$backend-models.json && -s $out/$backend-response.json ]]; then
        continue
    fi
    if curl -s --connect-timeout 1 "http://127.0.0.1:$port/v1/models" >/dev/null; then
        echo "Benchmark port $port is occupied" >&2
        exit 1
    fi
    idle=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | xargs)
    setsid python -u -m customer_support.serve_support "$backend" --port "$port" > "$out/$backend.log" 2>&1 &
    server=$!
    for attempt in $(seq 1 90); do
        if curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" > "$out/$backend-models.json" 2>/dev/null; then break; fi
        if ! kill -0 "$server" 2>/dev/null; then tail -n 35 "$out/$backend.log"; exit 1; fi
        sleep 2
    done
    python -c 'import json,sys; assert any(x["id"] == "support-qlora" for x in json.load(open(sys.argv[1]))["data"])' "$out/$backend-models.json"
    curl -fsS --max-time 120 "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"support-qlora","messages":[{"role":"user","content":"How can I check my refund status?"}],"temperature":0,"max_tokens":256,"stop_token_ids":[151645,151643]}' > "$out/$backend-response.json"
    for level in "${pending[@]}"; do
        result="$out/$backend-c$level.json"
        echo "$backend concurrency $level"
        python scripts/benchmark_serving.py "$backend" "$result" --port "$port" --concurrency "$level" --repeats 1 --idle-mib "$idle"
    done
    stop_server
done
