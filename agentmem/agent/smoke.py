"""Run a small, isolated VLM training check without changing the full-data recipe."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--samples', type=int, default=32)
    args = parser.parse_args()
    if min(args.gpus, args.steps, args.samples) < 1:
        parser.error('gpus, steps and samples must be positive')
    config = json.loads(args.config.read_text())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    index = np.load(config['dataset_index_path'], mmap_mode='r')
    selected = np.unique(np.linspace(0, len(index)-1, min(args.samples, len(index)), dtype=int))
    np.save(output/'index_smoke.npy', index[selected])
    config.update(run_name='agentmem_smoke', expected_world_size=args.gpus, expected_global_batch_size=args.gpus,
                  per_device_train_batch_size=1, gradient_accumulation_steps=1, dataset_num_workers=1,
                  dataset_index_path=str(output/'index_smoke.npy'), output_dir=str(output/'train'),
                  logging_steps=1, save_steps=args.steps)
    path = output/'config.json'
    path.write_text(json.dumps(config, indent=2)+'\n')
    env = dict(os.environ, NPROC_PER_NODE=str(args.gpus), EVA_DEBUG_MODE='1', AGENTMEM_PYTHON=sys.executable)
    subprocess.run(['bash', str(Path(__file__).with_name('train.sh')), str(path), '--max-steps', str(args.steps)], env=env, check=True)
    state = json.loads((output/'train'/f'checkpoint-{args.steps}'/'trainer_state.json').read_text())
    if state['global_step'] != args.steps:
        raise ValueError('Smoke run did not reach the requested step')
    print(json.dumps({'completed_steps': state['global_step'], 'output': str(output)}))


if __name__ == '__main__':
    main()
