"""Episode-sharded RMBench evaluation with the dataset's oracle prompt contract."""

import argparse
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np
from agentmem.evaluation.rmbench.diagnostics import CaseRecorder, NullRecorder
from agentmem.evaluation.rmbench.recovery import read_results
from agentmem.evaluation.rmbench.vlm_client import PredictedEnvironment
from main import UnStableError, WebsocketClientPolicy, _build_obs_payload, _build_task_args


def _json_numpy(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def run(args, task):
    """Evaluate disjoint test seeds, persisting results and per-stage timings.

    Args:
        args: CLI namespace with rank, world size, episode count and output path.
        task: Simulator task name matching the training manifest.

    Returns:
        None; one JSONL row per completed policy episode is written to disk.
    """
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / f"rank{args.rank}_{task}.jsonl"
    previous = []
    if args.resume and result_path.exists():
        previous = read_results(result_path, repair=True)
        assert all(row["task"] == task and row["rank"] == args.rank and row["episode"] == i
                   for i, row in enumerate(previous)), result_path
    count = len(range(args.rank, args.episodes, args.world_size))
    assert len(previous) <= count, result_path
    if len(previous) == count:
        return
    config = _build_task_args(task, "demo_clean", "oracle_pi05")
    config.update(
        collect_data=False, eval_video_log=False, render_freq=0, eval_mode=True, policy_name="eva_oracle_pi05"
    )
    config["data_type"]["third_view"] = False
    goal = json.loads(Path(f"description/task_instruction/{task}.json").read_text())["seen"][0]
    env = getattr(importlib.import_module(f"envs.{task}"), task)()
    client = WebsocketClientPolicy("127.0.0.1", args.port, connect=False)
    seed = previous[-1]["seed"] + args.world_size if previous else args.seed_start + args.rank
    with result_path.open("a" if args.resume else "w", buffering=1) as results:
        for episode in range(len(previous), count):
            started = time.monotonic()
            rejected = []
            for attempt in range(1000):
                feasible = False
                try:
                    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **config)
                    env.play_once()
                    feasible = bool(env.plan_success and env.check_success())
                except UnStableError:
                    pass
                except AssertionError as error:
                    if str(error) != "target_pose cannot be None for move action.":
                        raise
                    print(
                        json.dumps(dict(event="expert_seed_rejected", task=task, rank=args.rank,
                                        seed=seed, reason=str(error))),
                        flush=True,
                    )
                finally:
                    env.close_env()
                if feasible:
                    break
                rejected.append(seed)
                seed += args.world_size
            else:
                raise RuntimeError("No feasible seed in 1000 attempts")
            expert_seconds = time.monotonic() - started
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **config)
            env.set_instruction(instruction=goal)
            use_vlm = True
            if use_vlm:
                os.environ["AMAM_GOAL"] = goal
                os.environ["AMAM_CASE_JSON"] = json.dumps(dict(task=task, rank=args.rank, episode=episode, seed=seed))
            provider = PredictedEnvironment
            wrapped = provider(env, task, protocol=args.oracle_protocol)
            wrapped.reset_oracle()
            inference_seconds = render_seconds = action_seconds = 0.0
            calls = steps = 0
            history = []
            recorder_type = CaseRecorder if os.environ.get("AMAM_SAVE_LOGS") == "1" else NullRecorder
            recorder = recorder_type(output, task, args.rank, episode, seed, env,
                                    observation=wrapped.observation if use_vlm else None)
            reason = "step_limit"
            try:
                while env.take_action_cnt < env.step_lim and not env.eval_success:
                    oracle = wrapped.get_oracle()
                    if oracle["status"] != "running":
                        reason = oracle["reason"] or oracle["status"]
                        break
                    source = oracle["vla_steering"] if "vla_steering" in oracle else oracle["steering"]
                    steering = {key: source[key] for key in ("task", "hints") if key in source}
                    subtask = steering["task"]
                    prompt = f"{goal.strip()}; Current Subgoal: {json.dumps(steering, separators=(',', ':'))}"
                    tick = time.monotonic()
                    obs = wrapped.observation if use_vlm else env.get_obs()
                    render_seconds += time.monotonic() - tick
                    tick = time.monotonic()
                    response = client.infer(_build_obs_payload(obs, prompt, norm_key=args.norm_key))
                    inference_seconds += time.monotonic() - tick
                    actions = np.asarray(response["actions"])
                    if actions.ndim == 3:
                        actions = actions[0]
                    if actions.shape != (50, 14) or not np.isfinite(actions).all():
                        raise ValueError(f"Invalid actions: {actions.shape}")
                    history.append(dict(step=steps, subtask=subtask, state_id=oracle["state_id"]))
                    if args.oracle_protocol in ("rmbench_cover_release_v3", "rmbench_cover_motion_v4"):
                        history[-1]["oracle_evidence"] = oracle["evidence"]
                    recorder.record("decision", steps, oracle=oracle, prompt=prompt, predicted_actions=actions)
                    calls += 1
                    tick = time.monotonic()
                    for action in actions[:25]:
                        wrapped.take_action(np.array(action, dtype=np.float32, copy=True).tolist(), action_type="qpos")
                        steps += 1
                        recorder.record("action", steps, observation=wrapped.observation if use_vlm else None,
                                        action=action, active_subtask=subtask)
                        if env.eval_success or env.take_action_cnt >= env.step_lim:
                            break
                    action_seconds += time.monotonic() - tick
                success = bool(env.eval_success)
                terminal = wrapped.get_oracle()
                if success:
                    reason = "success"
            finally:
                recorder.record("terminal", steps)
                recorder.close()
                env.close_env(clear_cache=((episode + 1) % 5 == 0))
            row = dict(
                task=task,
                rank=args.rank,
                episode=episode,
                seed=seed,
                success=success,
                reason=reason,
                steps=steps,
                calls=calls,
                seconds=time.monotonic() - started,
                expert_seconds=expert_seconds,
                inference_seconds=inference_seconds,
                render_seconds=render_seconds,
                action_seconds=action_seconds,
                rejected_seeds=rejected,
                history=history,
                execution_schedule="fixed_25_no_oracle_interrupt",
                terminal_oracle=terminal,
                artifact_path=str(recorder.root),
                video_frames=recorder.frame,
                video_fps=15,
                video_sampling="initial_and_every_control_action_head_only",
            )
            payload = json.dumps(row, default=_json_numpy)
            results.write(payload + "\n")
            results.flush()
            os.fsync(results.fileno())
            print("RESULT " + payload, flush=True)
            seed += args.world_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tasks", nargs="+", default=["put_back_block"])
    parser.add_argument("--norm-key", default="rmbench_put_back_block")
    parser.add_argument("--oracle-protocol", default="rmbench_oracle_v1")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for task in args.tasks:
        run(args, task)
