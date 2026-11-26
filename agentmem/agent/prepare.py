"""Bind released HDF5 annotations to local media and create a VLM training config."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from agentmem.agent.overlay_reader import OverlayDataset

ROOT = Path(__file__).resolve().parents[2]


def prepare_rmbench(source, annotation, output):
    """Extract exactly the released RMBench episodes and check their content hashes.

    Args:
        source: Upstream snapshot containing data/task/demo_clean.zip files.
        annotation: Released annotation package with a VLA episode manifest.
        output: Destination for the original task/aloha_agilex HDF5 layout.

    Returns:
        Path to the extracted media root.
    """
    manifest = json.loads((annotation/'vla/manifest.json').read_text())
    for task in manifest['tasks']:
        with zipfile.ZipFile(source/f'data/{task}/demo_clean.zip') as bundle:
            for episode in manifest['episodes']:
                if episode['task'] != task:
                    continue
                name = Path(episode['path'])
                if name.is_absolute() or '..' in name.parts:
                    raise ValueError(f'Invalid episode path: {name}')
                target = output/name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(str(name)) as source_file, target.open('wb') as destination:
                        shutil.copyfileobj(source_file, destination)
                if hashlib.sha256(target.read_bytes()).hexdigest() != episode['sha256']:
                    raise ValueError(f'Upstream episode differs from the released manifest: {name}')
        print(f'Checked RMBench task: {task}', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=['rmbench', 'robodojo_mem', 'libero_mem'], required=True)
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--base-model', type=Path, default=ROOT/'models/base/Qwen3-VL-4B-Instruct')
    parser.add_argument('--init-adapter', type=Path)
    parser.add_argument('--epochs', type=float, default=3)
    parser.add_argument('--check-samples', type=int, default=3)
    args = parser.parse_args()
    benchmark = args.benchmark
    annotation = (args.annotations or ROOT/f'data/annotations/{benchmark}/actual_training_v1').resolve()
    output = (args.output or ROOT/f'data/prepared/{benchmark}/actual_training_v1').resolve()
    source = args.data_root.resolve()
    if benchmark == 'rmbench' and (source/'data').is_dir():
        source = prepare_rmbench(source, annotation, output/'media')
    bindings = json.loads((annotation/'source_mapping/media_roots.template.json').read_text())
    bindings = {key: str(source) for key in bindings}
    destination = output/'vlm'
    destination.mkdir(parents=True, exist_ok=True)
    for f in (annotation/'vlm').iterdir():
        if f.name == 'media_roots.json':
            continue
        target = destination/f.name
        if target.is_symlink() and target.resolve() == f.resolve():
            continue
        if target.exists():
            raise ValueError(f'Prepared destination belongs to another source: {target}')
        target.symlink_to(f, target_is_directory=f.is_dir())
    binding_file = destination/'media_roots.json'
    if binding_file.exists() and json.loads(binding_file.read_text()) != bindings:
        raise ValueError('Media binding changed; choose a separate output directory')
    binding_file.write_text(json.dumps(bindings, indent=2)+'\n')
    dataset = OverlayDataset(destination)
    checked = np.unique(np.linspace(0, len(dataset)-1, min(args.check_samples, len(dataset)), dtype=int))
    for index in checked:
        sample = dataset[int(index)]
        if not sample['images'] or not all(image.width and image.height for image in sample['images']):
            raise ValueError(f'Invalid images in sample {index}')
    historical = json.loads((annotation/'training/vlm_effective.json').read_text())
    lineage = json.loads((annotation/'training/selection_and_lineage.json').read_text())
    config = {key: value for key, value in historical.items() if not key.endswith('_sha256') and key not in ('lora_target_modules', 'requirements', 'environment', 'source')}
    index_name = lineage['vlm']['index']
    config.update(run_name=f'agentmem_{benchmark}', num_train_epochs=args.epochs,
                  model_path=str(args.base_model.resolve()), init_adapter_path=str(args.init_adapter.resolve()) if args.init_adapter else None,
                  dataset_path=str(destination/'manifest.json'), dataset_manifest_path=str(destination/'manifest.json'),
                  dataset_index_path=str(destination/index_name), media_roots=bindings,
                  output_dir=str(ROOT/f'outputs/{benchmark}'))
    unresolved = [key for key, value in config.items() if isinstance(value, str) and '${LOCAL_PATH}' in value]
    if unresolved:
        raise ValueError(f'Unbound training fields: {unresolved}')
    config_path = output/'train.json'
    config_path.write_text(json.dumps(config, indent=2)+'\n')
    command = f'bash agentmem/agent/train.sh {config_path}'
    report = {'benchmark': benchmark, 'samples': len(dataset), 'checked_samples': checked.tolist(), 'media_roots': bindings,
              'config': str(config_path), 'command': command, 'historical_initialization': lineage['vlm']['initialization'],
              'fresh_lora': args.init_adapter is None}
    (output/'preparation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
