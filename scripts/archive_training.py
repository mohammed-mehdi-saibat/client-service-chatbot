"""Create or verify a completed experiment's portable backup."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath


def digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def archive(experiment, destination):
    config = json.loads((experiment / "experiment.json").read_text(encoding="utf-8"))
    metadata = json.loads((experiment / "complete.json").read_text(encoding="utf-8"))
    latest = metadata["latest_checkpoint"]
    keep = [path for path in experiment.iterdir() if path.is_file()]
    for directory in ("adapter-final", "adapter-best", latest):
        keep.extend(path for path in (experiment / directory).rglob("*") if path.is_file())
    entries = []
    temporary = destination.with_suffix(".part")
    with tarfile.open(temporary, "w") as bundle:
        for path in sorted(keep):
            name = path.relative_to(experiment).as_posix()
            with path.open("rb") as stream:
                entries.append({"path": name, "size": path.stat().st_size, "sha256": digest(stream)})
            bundle.add(path, arcname=name, recursive=False)
    manifest = {"experiment": config["method"], "commit": config["git_commit"], "files": entries}
    with temporary.open("rb") as stream:
        manifest["archive_sha256"] = digest(stream)
    temporary.replace(destination)
    destination.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def verify(destination):
    manifest = json.loads(destination.with_suffix(".json").read_text(encoding="utf-8"))
    with destination.open("rb") as stream:
        if digest(stream) != manifest["archive_sha256"]:
            raise ValueError("Archive SHA-256 mismatch")
    with tarfile.open(destination, "r") as bundle:
        if sorted(bundle.getnames()) != sorted(file["path"] for file in manifest["files"]):
            raise ValueError("Archive entries differ from manifest")
        for file in manifest["files"]:
            name = PurePosixPath(file["path"])
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unexpected archive path: {name}")
            member = bundle.getmember(name.as_posix())
            if not member.isfile() or member.size != file["size"]:
                raise ValueError(f"Unexpected archive member: {name}")
            with bundle.extractfile(member) as stream:
                if digest(stream) != file["sha256"]:
                    raise ValueError(f"File SHA-256 mismatch: {name}")
    print(f"Verified {manifest['experiment']} archive and all {len(manifest['files'])} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--experiment", type=Path, help="Create an archive from this completed experiment")
    args = parser.parse_args()
    if args.experiment:
        archive(args.experiment, args.archive)
    else:
        verify(args.archive)
