"""Read the held-out split and materialize verified adapter files."""

import hashlib
import json
import random
import tarfile
from collections import defaultdict

from customer_support.preprocessing import MODEL_ID, MODEL_REVISION, instruction_key

MODELS = ("base", "lora", "qlora")


def sample_unique_prompts(rows, count, seed):
    rng = random.Random(seed)
    order = list(rows)
    rng.shuffle(order)
    categories = defaultdict(list)
    seen = set()
    for row in order:
        key = instruction_key(row["prompt"])
        if key not in seen:
            seen.add(key)
            categories[row["category"]].append(row)
    names = sorted(categories)
    rng.shuffle(names)
    selected = []
    for index in range(max(map(len, categories.values()))):
        for name in names:
            if index < len(categories[name]):
                selected.append(categories[name][index])
                if len(selected) == count:
                    return selected
    raise ValueError("Not enough unique prompts for the requested sample")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_test(path, expected):
    digest = hashlib.sha256()
    rows = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        record = json.loads(line)
        messages = record["messages"]
        user, assistant = messages
        if (user["role"], assistant["role"]) != ("user", "assistant"):
            raise ValueError("Expected an ordered user and assistant turn")
        digest.update(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n")
        rows.append({"id": index, "prompt": user["content"], "reference": assistant["content"],
                     "category": record["category"], "intent": record["intent"]})
    if {"examples": len(rows), "messages_sha256": digest.hexdigest()} != expected:
        raise ValueError("Held-out test fingerprint mismatch")
    return rows


def prepare_adapter(archives, output, method, config):
    manifest = read_json(archives / f"{method}.json")
    if manifest["experiment"] != method or manifest["commit"] != config["training_commit"]:
        raise ValueError(f"Unexpected training identity for {method}")
    expected = {row["path"]: row for row in manifest["files"]}
    checkpoint = config["adapter"]
    if checkpoint not in ("adapter-best", "adapter-final"):
        raise ValueError("Unknown adapter selection")
    destination = output / method / checkpoint
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archives / f"{method}.tar") as archive:
        def verified(name):
            member = archive.getmember(name)
            entry = expected[name]
            if not member.isfile() or member.size != entry["size"]:
                raise ValueError(f"Unexpected archive entry: {name}")
            with archive.extractfile(member) as stream:
                payload = stream.read()
            if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise ValueError(f"Adapter archive checksum mismatch: {name}")
            return payload

        source = json.loads(verified("experiment.json"))
        if source["model"] != {"id": MODEL_ID, "revision": MODEL_REVISION}:
            raise ValueError("Adapter base revision mismatch")
        if source["method"] != method or source["git_commit"] != config["training_commit"]:
            raise ValueError("Adapter training configuration mismatch")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            payload = verified(f"{checkpoint}/{name}")
            path = destination / name
            temporary = path.with_suffix(".part")
            temporary.write_bytes(payload)
            temporary.replace(path)
        completion = json.loads(verified("complete.json"))
    selected = "best_checkpoint" if checkpoint == "adapter-best" else "latest_checkpoint"
    return destination, {"checkpoint": completion[selected], "adapter": checkpoint,
                         "config_sha256": expected[f"{checkpoint}/adapter_config.json"]["sha256"],
                         "weights_sha256": expected[f"{checkpoint}/adapter_model.safetensors"]["sha256"]}
