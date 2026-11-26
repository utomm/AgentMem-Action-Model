"""Read the shard overlay without concatenating or copying shared training data."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from agentmem.agent.robodojo_streaming import SORTING_CAMERAS, sorting_observation

try:
    import h5py
except ImportError:
    h5py = None


class OverlayDataset:
    """Random-access JSONL shards using a compact byte-offset index.

    Args:
        root: Overlay dataset directory.
        split: all (full seen-data training), train, or validation.
        base: Optional relocated original dataset directory.
        media_roots: Optional replacements for named shared image roots.
    """

    def __init__(self, root, split="all", base=None, media_roots=None):
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.base = Path(base).resolve() if base else (self.root / self.manifest["base_dataset"]).resolve()
        self.media_roots = json.loads((self.base / "media_roots.json").read_text())
        if media_roots:
            self.media_roots.update(media_roots)
        self.index = np.load(self.root / f"index_{split}.npy", mmap_mode="r")

    def __len__(self):
        return len(self.index)

    def _media_path(self, name):
        path = Path(name)
        if path.parts[0] == "media":
            return Path(self.media_roots[path.parts[1]]) / Path(*path.parts[2:])
        return self.base / path

    def __getitem__(self, index):
        file_id, offset = map(int, self.index[index])
        shard = self.manifest["shards"][file_id]
        source = self.root if shard["changed"] else self.base
        with (source / shard["path"]).open("rb") as stream:
            stream.seek(offset)
            row = json.loads(stream.readline())
        if "image_refs" in row:
            if h5py is None:
                raise ImportError("HDF5 image_refs require h5py in the VLM training environment")
            images = [None] * len(row["image_refs"])
            files = {}
            for position, ref in enumerate(row["image_refs"]):
                files.setdefault(self._media_path(ref["hdf5"]), []).append((position, ref))
            for path, refs in files.items():
                with h5py.File(path, "r") as h5:
                    for position, ref in refs:
                        if 'composition' in ref:
                            if ref['composition'] != 'sorting_three_view' or ref['encoding'] != 'jpeg':
                                raise ValueError('Unsupported composed HDF5 image reference')
                            views = {}
                            for camera in SORTING_CAMERAS:
                                value = h5[f'vision/{camera}/colors'][ref['frame']]
                                with Image.open(BytesIO(bytes(value))) as decoded:
                                    views[camera] = np.asarray(decoded.convert('RGB'))
                            images[position] = Image.fromarray(sorting_observation(views))
                            continue
                        value = h5[ref["dataset"]][ref["frame"]]
                        if ref["encoding"] == "rgb":
                            images[position] = Image.fromarray(value).convert("RGB")
                        elif ref["encoding"] == "jpeg":
                            with Image.open(BytesIO(bytes(value))) as image:
                                images[position] = image.convert("RGB")
                        else:
                            raise ValueError(f"Unsupported HDF5 image encoding: {ref['encoding']}")
                        if 'image_size' in ref:
                            images[position] = images[position].resize(tuple(ref['image_size']), Image.Resampling.BILINEAR)
            row["images"] = images
        else:
            row["images"] = [str(self._media_path(name)) for name in row["images"]]
        return row
