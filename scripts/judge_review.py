"""Rate anonymous replies using an installed local Ollama model."""

import argparse
import csv
import hashlib
import json
import random
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from urllib.request import Request, build_opener, ProxyHandler

MODEL = "qwen3.5:4b"
ROOT = Path("artifacts/human-review")
PROMPT = Path("docs/judge-prompt.txt")
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 256}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "relevance": {"type": "integer", "enum": [0, 1, 2]},
        "correctness": {"type": "integer", "enum": [0, 1, 2]},
        "hallucination": {"type": "string", "enum": ["yes", "no", "unclear"]},
        **{key: {"type": "string", "minLength": 1} for key in
           ("relevance_reason", "correctness_reason", "hallucination_reason")},
    },
}
SCHEMA["required"] = list(SCHEMA["properties"])


def api(path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(f"http://127.0.0.1:11434/api/{path}", data, {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=120) as response:
        return json.load(response)


def rating(value):
    if not isinstance(value, dict) or set(value) != set(SCHEMA["required"]):
        raise ValueError("Unexpected rating schema")
    for key, spec in SCHEMA["properties"].items():
        item = value[key]
        if "enum" in spec:
            if item not in spec["enum"] or (spec["type"] == "integer" and type(item) is not int):
                raise ValueError(f"Invalid {key}")
        elif not isinstance(item, str) or not item.strip():
            raise ValueError(f"Missing {key}")
    return value


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def judge(rows, worksheet, output):
    model = next((entry for entry in api("tags")["models"] if entry["name"] == MODEL), None)
    if model is None:
        raise ValueError("The selected judge model is not installed locally")
    prompt = PROMPT.read_text(encoding="utf-8")
    manifest = {"model": MODEL, "model_digest": model["digest"], "details": model["details"],
                "ollama": api("version")["version"], "worksheet_sha256": hashlib.sha256(worksheet).hexdigest(),
                "prompt": prompt, "schema": SCHEMA, "options": OPTIONS, "think": False}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Judge configuration changed. Use a new output directory.")
    write(path, manifest)
    scored = {}
    for row in rows:
        identifier = row["review_id"]
        path = output / f"rating-{identifier}.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["review_id"] != identifier:
                raise ValueError("Mismatched stored response ID")
            rating(result["rating"])
        else:
            source = {key: row[key] for key in ("request", "reference", "candidate")}
            request = {"model": MODEL, "stream": False, "think": False, "options": OPTIONS, "format": SCHEMA,
                       "messages": [{"role": "system", "content": prompt},
                                    {"role": "user", "content": json.dumps(source, ensure_ascii=False)}]}
            start = time.monotonic()
            result = api("chat", request)
            if result.get("done_reason") == "length":
                print(f"Response {identifier} hit the output cap. Retrying with 512 tokens.", flush=True)
                request["options"] = {**OPTIONS, "num_predict": 512}
                result = api("chat", request)
            if result.get("done_reason") != "stop":
                raise ValueError(f"Judge output did not finish for response {identifier}: {result.get('done_reason')}")
            result = {"review_id": identifier, "rating": rating(json.loads(result["message"]["content"])),
                      "seconds": time.monotonic() - start, "output_token_cap": request["options"]["num_predict"]}
            write(path, result)
            print(f"{len(scored) + 1}/{len(rows)} · {result['seconds']:.2f}s", flush=True)
        scored[identifier] = result["rating"]
    if len(scored) == 180:
        write(output / "finalized.json", scored)


def summarize(rows, worksheet, output, archive):
    finalized = json.loads((output / "finalized.json").read_text(encoding="utf-8"))
    ids = {row["review_id"] for row in rows}
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if len(ids) != 180 or set(finalized) != ids or hashlib.sha256(worksheet).hexdigest() != manifest["worksheet_sha256"]:
        raise ValueError("Finalize all blinded ratings for the same worksheet first")
    for value in finalized.values():
        rating(value)
    with tarfile.open(archive) as bundle:
        if bundle.extractfile("full/review.csv").read() != worksheet:
            raise ValueError("Archive worksheet does not match")
        key = json.load(bundle.extractfile("full/review-key.json"))["entries"]
        automatic = json.load(bundle.extractfile("full/scores.json"))["models"]
    if {str(row["review_id"]) for row in key} != ids or len(key) != 180:
        raise ValueError("Answer key does not match finalized ratings")
    results = {}
    for model, metrics in automatic.items():
        assigned = [finalized[str(row["review_id"])] for row in key if row["model"] == model]
        if len(assigned) != 60:
            raise ValueError("Unexpected model denominator")
        counts = Counter(row["hallucination"] for row in assigned)
        results[model] = {"relevance": mean(row["relevance"] for row in assigned),
                          "correctness": mean(row["correctness"] for row in assigned),
                          "hallucination": {label: counts[label] for label in ("yes", "no", "unclear")},
                          "automatic": {name: metrics[name] for name in ("bleu", "rouge1", "rouge2", "rougeL", "bert_f1")}}
    write(output / "aggregates.json", {"method": "automated LLM judge", "responses_per_model": 60,
                                       "judge": manifest["model"], "judge_digest": manifest["model_digest"], "models": results})
    print(json.dumps(results, indent=2))


def manual_sample(rows, output):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"], row["request"]].append(row)
    categories = defaultdict(list)
    for (category, _), candidates in groups.items():
        categories[category].append(candidates)
    rng = random.Random(42)
    sampled = [row for category in sorted(categories) for row in rng.choice(categories[category])]
    rng.shuffle(sampled)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sampled)
    print(f"Saved {len(sampled)} blinded candidates for {len(categories)} requests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=range(1, 181), default=180)
    parser.add_argument("--aggregate", type=Path, metavar="VERIFIED_ARCHIVE")
    parser.add_argument("--manual-sample", action="store_true")
    args = parser.parse_args()
    worksheet = (ROOT / "worksheet.csv").read_bytes()
    rows = list(csv.DictReader(worksheet.decode("utf-8-sig").splitlines(keepends=True)))
    if len(rows) != 180 or len({row["request"] for row in rows}) != 60:
        raise ValueError("Expected the existing 60-request blinded worksheet")
    output = ROOT / "llm-judge"
    if args.manual_sample:
        manual_sample(rows, ROOT / "judge-verification.csv")
    elif args.aggregate:
        summarize(rows, worksheet, output, args.aggregate)
    else:
        judge(rows[:args.limit], worksheet, output)


if __name__ == "__main__":
    main()
