"""Run a local Agent, Action server and benchmark client with independent devices."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def wait_ready(process, port):
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Service exited with {process.returncode}; use --save-logs to inspect startup')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=1):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f'Service on port {port} did not start')


def run(args, output):
    """Start local services, run complete episodes, and close every child process.

    Args:
        args: Parsed local paths, Python interpreters, devices and task selection.
        output: Persistent diagnostic directory or automatically removed scratch.

    Returns:
        None; benchmark results are printed to the terminal.
    """
    config = json.loads(args.config.read_text())
    config.update(benchmark=args.benchmark, model_path=str(args.vlm_base.resolve()), adapter=str(args.vlm_adapter.resolve()))
    vlm_config = output / 'agent.json'
    vlm_config.write_text(json.dumps(config, indent=2))
    vlm_port, vla_port = free_port(), free_port()
    while vla_port == vlm_port:
        vla_port = free_port()
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
               AMAM_URL=f'http://127.0.0.1:{vlm_port}', AMAM_SAVE_LOGS=str(int(args.save_logs)),
               TOKENIZERS_PARALLELISM='false')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        env.pop(key, None)
    vlm = [args.vlm_python, '-m', 'agentmem.agent.serve', '--config', str(vlm_config), '--port', str(vlm_port), '--device', args.vlm_device]
    vla = [args.vla_python, '-m', 'agentmem.action.serve', '--checkpoint', str(args.vla_checkpoint.resolve()),
           '--benchmark', args.benchmark, '--port', str(vla_port), '--device', args.vla_device, '--seed', str(args.seed)]
    if args.save_logs:
        vlm += ['--trace', str(output/'agent_trace.jsonl')]
    with ExitStack() as stack:
        for name, command, port in [('vlm', vlm, vlm_port), ('vla', vla, vla_port)]:
            log = stack.enter_context((output/f'{name}.log').open('w')) if args.save_logs else None
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            stack.callback(stop, process)
            wait_ready(process, port)
            print(f'{name.upper()} ready', flush=True)
        sim = args.sim_root.resolve() if args.sim_root else ROOT/'environments'/args.benchmark
        sim_env = dict(env, CUDA_VISIBLE_DEVICES=args.env_device, PYTHONPATH=f'{ROOT}:{sim}:{sim}/src',
                       MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
        if args.benchmark == 'libero_mem' and not sim_env.get('LIBERO_CONFIG_PATH'):
            config_dir = output/'libero_config'
            config_dir.mkdir()
            benchmark_root = sim/'libero/libero'
            paths = {'benchmark_root': str(benchmark_root), 'bddl_files': str(benchmark_root/'bddl_files'),
                     'init_states': str(benchmark_root/'init_files'), 'assets': str(benchmark_root/'assets'),
                     'datasets': str(benchmark_root.parent/'datasets')}
            (config_dir/'config.yaml').write_text(json.dumps(paths, indent=2))
            sim_env['LIBERO_CONFIG_PATH'] = str(config_dir)
        base = [args.env_python, '-m']
        if args.benchmark == 'robomme':
            commands = [base + ['agentmem.evaluation.robomme.agent_rollout', '--task', task, '--episode-id', str(ep),
                               '--vla-port', str(vla_port), '--memer-url', f'http://127.0.0.1:{vlm_port}/v1',
                               '--memer-output-format', 'steering_json', '--memer-json-point-order', 'xy',
                               '--memer-protocol', 'integrated16_v6', '--output-dir', str(output/'rollouts')]
                        + ([] if args.save_video else ['--no-video'])
                        for task in args.tasks for ep in range(args.episode_start, args.episode_start+args.episodes)]
        elif args.benchmark == 'libero_mem':
            commands = [base + ['agentmem.evaluation.libero_mem.client', '--external-main', str(sim/'main.py'),
                               '--port', str(vla_port), '--task-ids', *args.tasks, '--episodes', str(args.episodes),
                               '--seed', str(args.seed), '--output', str(output/'rollouts')]
                        + (['--video'] if args.save_video else [])]
        elif args.benchmark == 'rmbench':
            commands = [base + ['agentmem.evaluation.rmbench.oracle_client', '--rank', '0', '--world-size', '1',
                               '--episodes', str(args.episodes), '--seed-start', str(args.seed), '--port', str(vla_port),
                               '--tasks', *args.tasks, '--norm-key', 'rmbench', '--output', str(output/'rollouts')]]
        else:
            if not args.extensions:
                raise ValueError('RoboDojo requires --extensions pointing to the installed conveyor extension directory')
            commands = [base + ['agentmem.evaluation.robodojo.client', '--sim-root', str(sim), '--python', args.env_python,
                               '--extensions', str(args.extensions.resolve()), '--output', str(output/'rollouts'),
                               '--host', '127.0.0.1', '--port', str(vla_port), '--vlm-url', env['AMAM_URL'],
                               '--tasks', *args.tasks, '--episodes', str(args.episodes), '--seed', str(args.seed)]
                        + (['--asset-proxy', args.asset_proxy] if args.asset_proxy else [])]
        for command in commands:
            print(json.dumps({'benchmark':args.benchmark,'tasks':args.tasks,'episodes':args.episodes}), flush=True)
            process = subprocess.Popen(command, cwd=sim, env=sim_env, start_new_session=True)
            stack.callback(stop, process)
            code = process.wait()
            if code:
                raise RuntimeError(f'Benchmark client exited with status {code}')
    if args.benchmark == 'robomme':
        rows = [json.loads(p.read_text()) for p in (output/'rollouts').glob('*/result.json')]
        successes = sum(row['outcome'] == 'success' for row in rows)
    elif args.benchmark == 'libero_mem':
        rows = json.loads((output/'rollouts/summary.json').read_text())
        successes = sum(int(row['success']) for row in rows)
    elif args.benchmark == 'rmbench':
        rows = [json.loads(line) for p in (output/'rollouts').glob('rank0_*.jsonl') for line in p.read_text().splitlines()]
        successes = sum(bool(row['success']) for row in rows)
    else:
        result = json.loads((output/'rollouts/summary.json').read_text())
        print(json.dumps({'benchmark':args.benchmark,'results':result}), flush=True)
        return
    expected = len(args.tasks) * args.episodes
    if len(rows) != expected:
        raise RuntimeError(f'Incomplete evaluation: {len(rows)}/{expected} cases')
    result = {'status':'completed','benchmark':args.benchmark,'episodes':len(rows),
              'successes':successes,'success_rate':successes/len(rows),
              'diagnostics':str(output) if args.save_logs else None}
    if args.benchmark == 'libero_mem':
        result['relaxed_success_rate'] = sum(bool(int(row['success'])) or bool(int(row['overshot'])) for row in rows)/len(rows)
        result['completion'] = sum(float(row['completion']) for row in rows)/len(rows)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=['robomme','libero_mem','rmbench','robodojo'], required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--vlm-base', type=Path)
    parser.add_argument('--vlm-adapter', type=Path)
    parser.add_argument('--vlm-variant', choices=['4in1', 'benchmark'], default='4in1')
    parser.add_argument('--vla-checkpoint', type=Path)
    parser.add_argument('--vlm-device', default='cuda:0')
    parser.add_argument('--vla-device', default='cuda:1')
    parser.add_argument('--env-device', default='0', help='Physical CUDA device exposed to the simulator')
    parser.add_argument('--vlm-python', default=sys.executable)
    parser.add_argument('--vla-python', default=sys.executable)
    parser.add_argument('--env-python', default=sys.executable)
    parser.add_argument('--sim-root', type=Path)
    parser.add_argument('--extensions', type=Path)
    parser.add_argument('--asset-proxy', help='Optional proxy used only by RoboDojo asset downloads')
    parser.add_argument('--tasks', '--task', nargs='+', required=True)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--episode-start', type=int, default=0)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--save-logs', action='store_true')
    parser.add_argument('--save-video', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('outputs/smoke'))
    args = parser.parse_args()
    for field in ('vlm_python', 'vla_python', 'env_python'):
        value = getattr(args, field)
        executable = shutil.which(value)
        if executable is None:
            parser.error(f'Python executable not found: {value}')
        setattr(args, field, os.path.abspath(executable))
    assets = json.loads((ROOT/'configs/agentmem/huggingface_assets.json').read_text())
    benchmark = 'robodojo_mem' if args.benchmark == 'robodojo' else args.benchmark
    selected = {entry['component']: entry for entry in assets['repositories'] if entry['benchmark'] == benchmark}
    args.config = args.config or ROOT/'configs/eval'/f'{args.benchmark}.json'
    args.vlm_base = args.vlm_base or ROOT/assets['base_model']['local_directory']
    vlm = assets['shared_vlm'] if args.vlm_variant == '4in1' else selected['vlm']
    args.vlm_adapter = args.vlm_adapter or ROOT/vlm['local_directory']
    args.vla_checkpoint = args.vla_checkpoint or ROOT/selected['vla']['local_directory']
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    if args.save_video and not args.save_logs:
        parser.error('--save-video requires --save-logs')
    if args.seed is None:
        args.seed = {'robomme':7,'libero_mem':7,'rmbench':100000,'robodojo':0}[args.benchmark]
    if args.save_logs:
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=False)
        run(args, args.output)
    else:
        with tempfile.TemporaryDirectory(prefix='amam-eval-') as scratch:
            run(args, Path(scratch))


if __name__ == '__main__':
    main()
