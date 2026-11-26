"""Export the frozen RoboMME annotations without changing JSONL byte offsets."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.source / "manifest.json").read_text())
    base = (args.source / manifest["base_dataset"]).resolve()
    for shard in manifest["shards"]:
        root = args.source if shard["changed"] else base
        relative = Path(shard["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Nonportable shard path: {relative}")
        raw = (root / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != shard["sha256"]:
            raise ValueError(f"Shard checksum mismatch: {relative}")
        target = args.output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        shard.pop("source", None)
        shard["changed"] = True
        metadata = Path("episodes") / relative.with_suffix(".json").name
        (args.output / metadata).parent.mkdir(exist_ok=True)
        shutil.copyfile(args.source / metadata, args.output / metadata)
    for path in args.source.glob("index_*.npy"):
        shutil.copyfile(path, args.output / path.name)
    manifest["base_dataset"] = "."
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
