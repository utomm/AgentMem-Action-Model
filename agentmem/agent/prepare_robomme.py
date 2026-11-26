"""Prepare frozen supervision from official data or the historical video layout."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--data-root", type=Path, help="Official LeRobot dataset root by default")
    data.add_argument("--videos", type=Path, help="Compatibility alias for the historical legacy video directory")
    parser.add_argument("--source-layout", choices=["upstream", "legacy"], default="upstream")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    annotations = args.annotations.resolve()
    if (annotations / "vlm/manifest.json").is_file():
        source = annotations / "vlm"
        metadata = annotations / "source_mapping/episode_metadata"
    else:
        source = annotations
        metadata = annotations / "episodes"
    layout = "legacy" if args.videos else args.source_layout
    root = args.videos.resolve().parent if args.videos else args.data_root.resolve()
    videos = (args.videos.resolve() if args.videos else root / "videos") if layout == "legacy" else None
    paths = {
        "source": str(source),
        "base": str(source),
        "episode_metadata": str(metadata),
        "data_root": str(root),
        "source_layout": layout,
        "videos": str(videos) if videos else None,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path_file = args.output / "paths.json"
    if path_file.exists() and json.loads(path_file.read_text()) != paths:
        raise ValueError("Output already belongs to another dataset/layout; use a separate output directory")
    path_file.write_text(json.dumps(paths, indent=2))
    env = dict(os.environ, VLM_VIDEO_JOB_DIR=str(args.output.resolve()), VLM_VIDEO_BUILD_DIR=str((args.output / "decoded").resolve()))
    project_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join([project_root, env.get("PYTHONPATH", "")])
    for name in ["build.py", "validate.py"]:
        subprocess.run([sys.executable, str(Path(__file__).parent / "video_dataset" / name)], env=env, check=True)


if __name__ == "__main__":
    main()
