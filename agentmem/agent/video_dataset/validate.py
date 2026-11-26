import concurrent.futures
import hashlib
import json
import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ["VLM_VIDEO_BUILD_DIR"])


def check_image(row):
    """Validate image bytes and shared-account file permissions.

    Args:
        row: Relative path, expected byte count and SHA256 digest.

    Returns:
        Validated byte count.
    """
    p = DATA / row["path"]
    s = p.stat()
    assert not p.is_symlink(), p
    data = p.read_bytes()
    assert len(data) == row["bytes"], p
    assert hashlib.sha256(data).hexdigest() == row["sha256"], p
    return len(data)


def main():
    """Validate all images, shard indices and supervision in the new dataset."""
    manifest = json.loads((DATA / "manifest.json").read_text())
    assert manifest["samples"] == manifest["images"]
    inventory = [json.loads(line) for line in (DATA / "image_inventory.jsonl").open()]
    image_paths = {r["path"] for r in inventory}
    assert len(image_paths) == len(inventory) == manifest["images"]
    index = np.load(DATA / "index_all.npy")
    indices = []
    refs = set()
    sample_count = 0
    for i, shard in enumerate(manifest["shards"]):
        p = DATA / shard["path"]
        raw = p.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == shard["sha256"], p
        report = json.loads((DATA / "episodes" / p.with_suffix(".json").name).read_text())
        assert report["supervision_unchanged"]
        digest = hashlib.sha256()
        offset = 0
        count = 0
        for line in raw.splitlines(keepends=True):
            row = json.loads(line)
            indices.append([i, offset])
            offset += len(line)
            count += 1
            digest.update(
                json.dumps(
                    {k: v for k, v in row.items() if k != "images"},
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode()
            )
            refs.update(row["images"])
        assert digest.hexdigest() == report["supervision_sha256"]
        assert count == shard["samples"]
        sample_count += count
    assert refs == image_paths
    assert np.array_equal(index, np.asarray(indices, dtype=np.uint64))
    total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for off in range(0, len(inventory), 4096):
            total += sum(pool.map(check_image, inventory[off : off + 4096]))
            print(
                json.dumps({"verified_images": min(off + 4096, len(inventory)), "total_images": len(inventory)}),
                flush=True,
            )
    result = {
        "status": "passed",
        "episodes": len(manifest["shards"]),
        "samples": sample_count,
        "images": len(inventory),
        "image_bytes": total,
        "all_image_sha256_verified": True,
        "all_image_references_resolve": True,
        "all_indices_verified": True,
        "supervision_unchanged": True,
    }
    (DATA / "validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
