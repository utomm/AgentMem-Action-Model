import concurrent.futures
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

from agentmem.data.robomme import RoboMMESource

ROOT = Path(os.environ["VLM_VIDEO_JOB_DIR"])
PATHS = json.loads((ROOT / "paths.json").read_text())
SOURCE = Path(PATHS["source"])
BASE = Path(PATHS["base"])
LAYOUT = PATHS.get("source_layout", "legacy")
MEDIA = RoboMMESource(
    PATHS["data_root"] if "data_root" in PATHS else Path(PATHS["videos"]).parent,
    layout=LAYOUT,
    video_root=PATHS.get("videos"),
)
METADATA = Path(PATHS.get("episode_metadata", BASE / "episodes"))
OUT = Path(os.environ["VLM_VIDEO_BUILD_DIR"])
TASKS = (
    "BinFill",
    "ButtonUnmaskSwap",
    "ButtonUnmask",
    "InsertPeg",
    "MoveCube",
    "PatternLock",
    "PickHighlight",
    "PickXtimes",
    "RouteStick",
    "StopCube",
    "SwingXtimes",
    "VideoPlaceButton",
    "VideoPlaceOrder",
    "VideoRepick",
    "VideoUnmaskSwap",
    "VideoUnmask",
)
FRAME = re.compile(r"(.+)_ep(\d+)_step(\d+)\.png$")


def content_bytes(row):
    return json.dumps(
        {k: v for k, v in row.items() if k != "images"}, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()


def build_episode(job):
    """Decode an episode while preserving all non-image supervision.

    Args:
        job: Shard ID and original manifest entry.

    Returns:
        Episode report with byte-offset indices and image checksums.
    """
    file_id, shard = job
    task, ep_text = Path(shard["path"]).stem.rsplit("_ep", 1)
    ep = int(ep_text)
    report_path = OUT / "episodes" / f"{task}_ep{ep:03d}.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        assert report["source_sha256"] == shard["sha256"]
        if report.get("source_identity") != MEDIA.identity:
            raise ValueError("Prepared cache belongs to a different source layout; use a new output directory")
        return report
    started = time.monotonic()
    raw = (SOURCE / shard["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == shard["sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    meta = json.loads((METADATA / f"{task}_ep{ep:03d}.json").read_text())
    source_id = meta["source_episode"]
    if LAYOUT == "upstream":
        MEDIA.read_numeric(source_id)
    folder = OUT / "images" / task / f"ep{ep:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    needed = set()
    original = hashlib.sha256()
    for row in rows:
        original.update(content_bytes(row))
        paths = []
        for name in row["images"]:
            match = FRAME.fullmatch(Path(name).name)
            assert match and match[1] == task and int(match[2]) == ep, name
            frame = int(match[3])
            needed.add(frame)
            paths.append(f"images/{task}/ep{ep:03d}/{frame:06d}.png")
        row["images"] = paths
    assert len(rows) == shard["samples"] == meta["samples"]
    assert needed == set(range(len(rows))), (task, ep, len(needed), len(rows))
    inventory = []
    samples = {}
    decoded = 0
    for frame_id, pixels in enumerate(MEDIA.iter_images(source_id)):
        assert pixels.shape == (256, 256, 3)
        decoded += 1
        if frame_id not in needed:
            continue
        target = folder / f"{frame_id:06d}.png"
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        data = buffer.getvalue()
        pending = target.with_suffix(".png.pending")
        pending.write_bytes(data)
        pending.replace(target)
        inventory.append(
            {"path": str(target.relative_to(OUT)), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
        if frame_id % 64 == 0 or frame_id == len(rows) - 1:
            samples[frame_id] = pixels
    assert decoded == len(rows), (task, ep, decoded, len(rows))
    assert len(list(folder.glob("*.png"))) == len(needed)
    for frame_id, pixels in samples.items():
        with Image.open(folder / f"{frame_id:06d}.png") as image:
            assert np.array_equal(np.asarray(image), pixels)
    target = OUT / shard["path"]
    indices = []
    updated = hashlib.sha256()
    digest = hashlib.sha256()
    with target.open("wb") as stream:
        for row in rows:
            indices.append([file_id, stream.tell()])
            data = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            stream.write(data)
            digest.update(data)
    for line in target.read_bytes().splitlines():
        updated.update(content_bytes(json.loads(line)))
    assert updated.digest() == original.digest()
    report = {
        "task": task,
        "episode": ep,
        "source_episode": source_id,
        "data_episode": MEDIA.source_episode(source_id),
        "source_identity": MEDIA.identity,
        "split": shard["split"],
        "path": shard["path"],
        "samples": len(rows),
        "images": len(inventory),
        "image_bytes": sum(r["bytes"] for r in inventory),
        "source_sha256": shard["sha256"],
        "sha256": digest.hexdigest(),
        "supervision_sha256": original.hexdigest(),
        "supervision_unchanged": True,
        "indices": indices,
        "image_inventory": inventory,
        "seconds": time.monotonic() - started,
    }
    pending = report_path.with_suffix(".json.pending")
    pending.write_text(json.dumps(report))
    pending.replace(report_path)
    return report


def main():
    """Build the declared task dataset from region-local videos."""
    os.umask(0o002)
    for name in ["images", "shards", "episodes", "video_cache"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)
    source = json.loads((SOURCE / "manifest.json").read_text())
    selected = [s for s in source["shards"] if Path(s["path"]).stem.rsplit("_ep", 1)[0] in TASKS]
    assert len(selected) == len(source["shards"])
    tasks = tuple(task for task in TASKS if task in source["task_samples"])
    assert set(tasks) == set(source["task_samples"])
    if os.environ.get("VLM_VIDEO_MOCK") == "1":
        selected = [s for s in selected if Path(s["path"]).stem.endswith("_ep000")]
    expected = sum(s["samples"] for s in selected)
    reports = {}
    start = time.time()
    failures = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(build_episode, (i, s)): i for i, s in enumerate(selected)}
        pending = set(futures)
        while pending:
            done, pending = concurrent.futures.wait(pending, timeout=30, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                i = futures[future]
                try:
                    reports[i] = future.result()
                except Exception as error:
                    failures.append({"shard": selected[i]["path"], "error": repr(error)})
                    print(json.dumps(failures[-1]), flush=True)
            progress = {
                "phase": "generating",
                "episodes": len(reports),
                "total_episodes": len(selected),
                "samples": sum(r["samples"] for r in reports.values()),
                "images": sum(r["images"] for r in reports.values()),
                "seconds": time.time() - start,
                "failures": failures,
            }
            (OUT / "progress.json").write_text(json.dumps(progress))
            print(json.dumps(progress), flush=True)
    assert not failures, failures
    reports = [reports[i] for i in range(len(selected))]
    indices = np.asarray([row for r in reports for row in r["indices"]], dtype=np.uint64)
    assert indices.shape == (expected, 2)
    np.save(OUT / "index_all.npy", indices)
    for split in ["train", "validation"]:
        np.save(
            OUT / f"index_{split}.npy",
            np.asarray([row for r in reports if r["split"] == split for row in r["indices"]], dtype=np.uint64),
        )
    for task in tasks:
        np.save(
            OUT / f"index_{task}.npy",
            np.asarray([row for r in reports if r["task"] == task for row in r["indices"]], dtype=np.uint64),
        )
    mock = []
    for task in tasks:
        r = next(r for r in reports if r["task"] == task and r["episode"] == 0)
        mock.extend([r["indices"][i] for i in [0, len(r["indices"]) // 2, len(r["indices"]) - 1]])
    np.save(OUT / "index_mock.npy", np.asarray(mock, dtype=np.uint64))
    manifest = {
        "format": "dense_reference_video_decoded_v3",
        "base_dataset": ".",
        "source_dataset": str(SOURCE),
        "source_manifest_sha256": hashlib.sha256((SOURCE / "manifest.json").read_bytes()).hexdigest(),
        "tasks": tasks,
        "samples": len(indices),
        "episodes": len(reports),
        "images": sum(r["images"] for r in reports),
        "image_bytes": sum(r["image_bytes"] for r in reports),
        "image_source": "official embedded Parquet images" if LAYOUT == "upstream" else "legacy LeRobot videos",
        "source_identity": MEDIA.identity,
        "image_size": [256, 256],
        "supervision_unchanged": True,
        "shards": [
            dict(path=r["path"], samples=r["samples"], split=r["split"], sha256=r["sha256"], changed=True)
            for r in reports
        ],
    }
    if "memory_protocol" in source:
        manifest["memory_protocol"] = source["memory_protocol"]
    (OUT / "media_roots.json").write_text("{}\n")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with (OUT / "image_inventory.jsonl").open("w") as stream:
        for r in reports:
            for row in r["image_inventory"]:
                stream.write(json.dumps(row) + "\n")
    (OUT / "generation_complete.json").write_text(
        json.dumps(
            {
                "status": "generated",
                "episodes": len(reports),
                "samples": len(indices),
                "images": manifest["images"],
                "seconds": time.time() - start,
            },
            indent=2,
        )
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "shards"}), flush=True)


if __name__ == "__main__":
    main()
