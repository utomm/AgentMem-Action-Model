"""Run the owned RoboDojo client against an EVA policy server."""

import argparse
import json
import os
import subprocess
from pathlib import Path

MEMORY_TASKS = (
    "cover_blocks",
    "match_and_pick_from_conveyor",
    "swap_blocks",
    "swap_T",
    "press_by_number",
    "imitate_sorting_sequence",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--extensions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--asset-proxy")
    parser.add_argument("--vlm-url")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tasks", nargs="+", choices=MEMORY_TASKS, default=list(MEMORY_TASKS))
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=1)
    args = parser.parse_args()
    checkout = {"conditioning": "vlm", "adapter": "EVA_VLM_AMAM"}
    if checkout.get("conditioning", "oracle") == "vlm" and (not args.vlm_url or args.num_envs != 1):
        raise ValueError("VLM mode requires --vlm-url and --num-envs 1; isolate one service per worker")
    args.sim_root = args.sim_root.resolve()
    args.python = args.python.absolute()
    args.extensions = args.extensions.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = args.sim_root / ".eva_runtime"
    (runtime / "bin").mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.check_output(
        [str(args.python), "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"], text=True
    ).strip()
    link = runtime / "bin/ffmpeg"
    if not link.exists():
        link.symlink_to(ffmpeg)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    env = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        env.pop(key, None)
    for key in ("ROBODOJO_REQUEST_TIMEOUT_S", "ROBODOJO_WS_PING_INTERVAL_S", "ROBODOJO_WS_PING_TIMEOUT_S"):
        env.pop(key, None)
    if args.vlm_url:
        env["AMAM_URL"] = args.vlm_url
    if args.asset_proxy:
        env.update(
            http_proxy=args.asset_proxy, https_proxy=args.asset_proxy, no_proxy=f"localhost,127.0.0.1,{args.host}"
        )
    env.update(
        PATH=f"{runtime}/bin:{args.python.parent}:{os.defpath}",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        EVAL_NUM=str(args.episodes),
        PYTHONPATH=f"{args.sim_root}:{args.sim_root}/XPolicyLab",
        OMNI_KIT_ACCEPT_EULA="YES",
    )
    results = {}
    for task in args.tasks:
        output = args.output / task
        output.mkdir()
        env.update(
            ROBODOJO_RESULT_DIR=str(output),
            ROBODOJO_RUN_ID=args.output.name + "_" + task,
            XDG_CACHE_HOME=str(runtime / "cache"),
            XDG_CONFIG_HOME=str(runtime / "config"),
            XDG_DATA_HOME=str(runtime / "data"),
            MPLCONFIGDIR=str(output / "mpl"),
        )
        kit_args = (
            f"--ext-folder {args.extensions} --enable isaacsim.asset.gen.conveyor --/log/file={output}/kit.log "
            f"--/app/userConfigPath={runtime}/config/user.config.json "
            f"--/app/tokens/cache={runtime}/cache --/app/tokens/data={runtime}/data"
        )
        command = [
            str(args.python),
            "-u",
            "src/eval_client/main.py",
            "--task_name",
            task,
            "--env_cfg_type",
            "arx_x5",
            "--device_id",
            "0",
            "--policy_name",
            checkout["adapter"],
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--additional_info",
            args.output.name,
            "--seed",
            str(args.seed),
            "--num_envs",
            str(args.num_envs),
            "--experience",
            str(args.sim_root / "third_party/IsaacLab/apps/isaaclab.python.kit"),
            "--headless",
            "--enable_cameras",
            "--kit_args",
            kit_args,
        ]
        print(json.dumps(dict(task=task, command=command)), flush=True)
        with (output / "client.log").open("w") as log:
            completed = subprocess.run(command, cwd=args.sim_root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=None)
        (output / "exit_code").write_text(str(completed.returncode))
        completed.check_returncode()
        result = json.loads((output / f"{task}_result.json").read_text())
        layouts = args.sim_root / f"Assets/Eval_Layout/RoboDojo/arx_x5/{args.seed}"
        expected = min(args.episodes, len(list(layouts.glob(f"{task}_*.json"))))
        if expected <= 0 or result["eval_time"] != expected:
            raise ValueError(f"Incomplete evaluation: {task}: {result['eval_time']} / {expected}")
        results[task] = result
        (args.output / "summary.json").write_text(json.dumps(results, indent=2))
    (args.output / "complete.json").write_text(json.dumps(dict(tasks=args.tasks, status="passed")))


if __name__ == "__main__":
    main()
