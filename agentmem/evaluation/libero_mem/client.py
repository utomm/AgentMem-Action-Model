"""Minimal predicted-only LIBERO-Mem evaluation using the frozen environment."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

from .online import install_libero


class TaskSubset:
    def __init__(self, suite, task_ids):
        self.suite, self.task_ids = suite, task_ids
        self.n_tasks = len(task_ids)

    def get_task(self, index):
        return self.suite.get_task(self.task_ids[index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--external-main', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--task-ids', nargs='+', type=int, required=True)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('amam_libero_environment', args.external_main)
    external = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = external
    spec.loader.exec_module(external)
    install_libero(external, gripper_threshold=None)
    suites = external.benchmark.get_benchmark_dict()
    factory = suites['libero_mem']
    suites['libero_mem'] = lambda: TaskSubset(factory(), args.task_ids)
    external.benchmark.get_benchmark_dict = lambda: suites
    config = external.Args(port=args.port, num_trials_per_task=args.episodes, video_out_path=str(args.output/'videos'),
                           rank=0, experiment_root=str(args.output), seed=args.seed, max_steps=0,
                           num_steps_wait=20, replan_steps=16, no_video=not args.video)
    external.eval_libero(config)
    path = args.output/'results/0.csv'
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row['task_id'] = args.task_ids[int(row['task_id'])]
    (args.output/'summary.json').write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows), flush=True)


if __name__ == '__main__':
    main()
