"""Download pinned AgentMem assets and verify their published checksums."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]


def verify_files(directory, manifest_name):
    """Verify the relative files listed in a SHA256 manifest.

    Args:
        directory: Directory containing the manifest and payload files.
        manifest_name: Filename of the relative-path to SHA256 mapping.

    Returns:
        Number of verified files.
    """
    directory = Path(directory).resolve()
    checks = json.loads((directory/manifest_name).read_text())
    for name, expected in checks.items():
        path = (directory/name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f'Checksum path escapes the asset directory: {name}')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'SHA256 mismatch: {path}')
    return len(checks)


def extract_annotations(archive, destination):
    """Extract a link-free annotation archive and verify its contents.

    Args:
        archive: Downloaded tar.gz package.
        destination: New extraction directory or a previously verified extraction.

    Returns:
        None; checksum verification fails on missing or modified files.
    """
    destination = Path(destination)
    with tarfile.open(archive, 'r:gz') as bundle:
        members = bundle.getmembers()
        for member in members:
            name = Path(member.name)
            if name.is_absolute() or '..' in name.parts or not member.isfile():
                raise ValueError(f'Unsupported archive member: {member.name}')
        expected = json.load(bundle.extractfile('checksums.json'))
        if destination.exists():
            current = json.loads((destination/'checksums.json').read_text())
            if current != expected:
                raise ValueError(f'Destination contains a different package: {destination}')
        else:
            destination.mkdir(parents=True)
            bundle.extractall(destination, members=members)
    verify_files(destination, 'checksums.json')


def select_repositories(assets, benchmarks, components, vlm_variant):
    """Select pinned assets, downloading the shared VLM only once.

    Args:
        assets: Asset manifest dictionary.
        benchmarks: Requested benchmark names.
        components: Requested component names.
        vlm_variant: Shared '4in1' or per-'benchmark' adapters.

    Returns:
        List of selected model and annotation repository entries.
    """
    selected = [entry for entry in assets['repositories']
                if entry['benchmark'] in benchmarks and entry['component'] in components
                and (entry['component'] != 'vlm' or vlm_variant == 'benchmark')]
    if 'vlm' in components and vlm_variant == '4in1':
        selected.append(assets['shared_vlm'])
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmarks', nargs='+', choices=['robomme', 'rmbench', 'robodojo_mem', 'libero_mem'], required=True)
    parser.add_argument('--components', nargs='+', choices=['base', 'vlm', 'vla', 'annotations', 'original'], default=['base', 'vlm', 'vla'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--vlm-variant', choices=['4in1', 'benchmark'], default='4in1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    assets = json.loads((ROOT/'configs/agentmem/huggingface_assets.json').read_text())
    repositories = select_repositories(assets, args.benchmarks, args.components, args.vlm_variant)
    if args.dry_run:
        print(json.dumps({'root': str(root), 'base': assets['base_model'] if 'base' in args.components else None,
                          'assets': repositories,
                          'originals': {b: assets['upstream_datasets'][b] for b in args.benchmarks} if 'original' in args.components else {}}, indent=2))
        return
    if 'base' in args.components:
        base = assets['base_model']
        snapshot_download(base['repo_id'], revision=base['revision'], local_dir=root/base['local_directory'])
    for entry in repositories:
        destination = root/entry['local_directory']
        download = root/'data/downloads'/entry['repo_id'].split('/')[-1] if entry['component'] == 'annotations' else destination
        snapshot_download(entry['repo_id'], repo_type=entry['repo_type'], revision=entry['revision'], local_dir=download)
        count = verify_files(download, 'SHA256SUMS.json')
        if entry['component'] == 'annotations':
            archive, = download.glob('*.tar.gz')
            extract_annotations(archive, destination)
        print(json.dumps({'repo': entry['repo_id'], 'revision': entry['revision'], 'verified_files': count, 'directory': str(destination)}))
    for benchmark in args.benchmarks:
        if 'original' in args.components:
            original = assets['upstream_datasets'][benchmark]
            annotation = root/f'data/annotations/{benchmark}/actual_training_v1'
            patterns = None
            if benchmark == 'robomme':
                patterns = ['README.md', 'meta/*', 'data/*']
            elif benchmark == 'rmbench':
                manifest = json.loads((annotation/'vla/manifest.json').read_text())
                patterns = ['README.md'] + [f'data/{task}/demo_clean.zip' for task in manifest['tasks']]
            elif benchmark == 'robodojo_mem':
                manifest = json.loads((annotation/'source_mapping/cache_manifest.json').read_text())
                if manifest['source_revision'] != original['revision']:
                    raise ValueError('RoboDojo video revision does not match the annotation cache manifest')
                patterns = ['README.md']
                for episode in manifest['episodes']:
                    index = episode['source_episode_idx']
                    for camera in ('cam_high', 'cam_left_wrist', 'cam_right_wrist'):
                        patterns.append(f'data/RoboDojo_lerobot_v21_video/videos/chunk-{index//1000:03d}/observation.images.{camera}/episode_{index:06d}.mp4')
            snapshot_download(original['repo_id'], repo_type='dataset', revision=original['revision'],
                              local_dir=root/original['local_directory'], allow_patterns=patterns)


if __name__ == '__main__':
    main()
