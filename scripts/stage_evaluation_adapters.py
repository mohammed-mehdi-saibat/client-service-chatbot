"""Package only verified best-validation adapter files for an evaluation host."""

import argparse
import json
import tarfile
from pathlib import Path

from archive_training import digest, verify


def stage(source, destination, method):
    metadata = json.loads((source / f"{method}.json").read_text(encoding="utf-8"))
    names = {"experiment.json", "complete.json", "adapter-best/adapter_config.json",
             "adapter-best/adapter_model.safetensors"}
    entries = [row for row in metadata["files"] if row["path"] in names]
    if len(entries) != len(names):
        raise ValueError(f"Missing best-validation files for {method}")
    output = destination / f"{method}.tar"
    with tarfile.open(source / f"{method}.tar") as original, tarfile.open(output, "w") as archive:
        for entry in entries:
            member = original.getmember(entry["path"])
            if not member.isfile() or member.size != entry["size"]:
                raise ValueError(f"Invalid archive entry: {entry['path']}")
            with original.extractfile(member) as stream:
                archive.addfile(member, stream)
    with output.open("rb") as stream:
        checksum = digest(stream)
    manifest = {"experiment": method, "commit": metadata["commit"], "archive_sha256": checksum,
                "source_archive_sha256": metadata["archive_sha256"], "files": entries}
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for method in ("lora", "qlora"):
        stage(args.source, args.destination, method)
