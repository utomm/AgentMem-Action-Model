"""Resolve historical annotation episode IDs against official or legacy data."""

import hashlib
import io
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image


class RoboMMESource:
    """Read official image-backed data by the released annotation episode ID.

    Args:
        root: Local LeRobot dataset root.
        layout: ``upstream`` (default) or historical ``legacy`` video layout.
        video_root: Optional legacy video directory override.
    """

    def __init__(self, root, layout="upstream", video_root=None):
        if layout not in {"upstream", "legacy"}:
            raise ValueError(f"Unknown source layout: {layout}")
        self.root = Path(root).resolve()
        self.layout = layout
        self.video_root = Path(video_root).resolve() if video_root else self.root / "videos"
        mapping_path = Path(__file__).with_name("robomme_source_map.json")
        raw = mapping_path.read_bytes()
        mapping = json.loads(raw)
        self.episodes = {e["annotation_episode"]: e for e in mapping["episodes"]}
        self.identity = {
            "layout": layout,
            "root": str(self.root),
            "video_root": str(self.video_root) if layout == "legacy" else None,
            "mapping_sha256": hashlib.sha256(raw).hexdigest(),
            "upstream_revision": mapping["revision"],
        }

    def source_episode(self, annotation_episode):
        entry = self.episodes[int(annotation_episode)]
        return entry["upstream_episode"] if self.layout == "upstream" else int(annotation_episode)

    def parquet_path(self, annotation_episode):
        episode = self.source_episode(annotation_episode)
        return self.root / f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet"

    def read_numeric(self, annotation_episode, columns=("state", "actions")):
        """Read aligned numeric trajectories and check frozen state/action hashes.

        Args:
            annotation_episode: Episode ID used by AMAM annotations.
            columns: Numeric Parquet columns to read.

        Returns:
            Dict of arrays, with float32 state/actions shaped [T, 8]. No normalization,
            action offset, or annotation task-ID conversion is applied.
        """
        entry = self.episodes[int(annotation_episode)]
        table = pq.read_table(self.parquet_path(annotation_episode), columns=list(columns))
        if len(table) != entry["frames"]:
            raise ValueError(f"Episode length mismatch: {annotation_episode}")
        result = {key: np.asarray(table.column(key).to_pylist()) for key in columns}
        for key in ("state", "actions"):
            if key in result:
                result[key] = result[key].astype(np.float32)
                digest = hashlib.sha256(result[key].astype("<f4").tobytes()).hexdigest()
                if digest != entry[f"{key}_sha256"]:
                    raise ValueError(f"Wrong source episode or dataset revision: {annotation_episode}/{key}")
        return result

    def iter_images(self, annotation_episode, camera="image"):
        """Yield RGB frames in the original within-episode order.

        Args:
            annotation_episode: Episode ID used by AMAM annotations.
            camera: ``image`` (head) or ``wrist_image``.

        Yields:
            RGB uint8 arrays [256, 256, 3].
        """
        if camera not in {"image", "wrist_image"}:
            raise ValueError(f"Unknown RoboMME camera: {camera}")
        entry = self.episodes[int(annotation_episode)]
        if self.layout == "upstream":
            table = pq.read_table(self.parquet_path(annotation_episode), columns=[camera])
            if len(table) != entry["frames"]:
                raise ValueError(f"Episode length mismatch: {annotation_episode}")
            for value in table.column(camera).to_pylist():
                with Image.open(io.BytesIO(value["bytes"])) as image:
                    yield np.asarray(image.convert("RGB"))
        else:
            episode = self.source_episode(annotation_episode)
            path = self.video_root / f"chunk-{episode // 1000:03d}/{camera}/episode_{episode:06d}.mp4"
            count = 0
            with av.open(str(path)) as video:
                video.streams.video[0].thread_count = 1
                for frame in video.decode(video=0):
                    count += 1
                    yield frame.to_ndarray(format="rgb24")
            if count != entry["frames"]:
                raise ValueError(f"Video length mismatch: {annotation_episode}: {count} != {entry['frames']}")
