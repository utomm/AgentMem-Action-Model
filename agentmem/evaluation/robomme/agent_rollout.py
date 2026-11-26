"""Run one RoboMME episode through the shared Agent and EVA-VLA services."""

from __future__ import annotations

import argparse
import base64
import json
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import imageio.v2 as imageio
import numpy as np
import requests
import websockets.sync.client
from agentmem.action import msgpack_numpy
from PIL import Image
from robomme.env_record_wrapper import BenchmarkEnvBuilder

from agentmem.evaluation.robomme.memer_client import InvalidMemerOutput, MemerClient
from agentmem.evaluation.robomme.stopcube_oracle import stopcube_oracle_command
from agentmem.evaluation.robomme.task_context import (
    add_robomme_spatial_hint_selectors,
    oracle_official_groundsg_prompt,
    oracle_steering_prompt,
    select_robomme_detection_classes,
)


def _pack_state(joint_state: np.ndarray, gripper_state: np.ndarray) -> np.ndarray:
    return np.concatenate([joint_state, gripper_state[:1]], dtype=np.float32)


class EvaVlaClient:
    """Synchronous client for EVA's ordinary websocket inference protocol."""

    def __init__(self, host: str, port: int, timeout: float) -> None:
        self._packer = msgpack_numpy.Packer()
        self._timeout = timeout
        self._socket = websockets.sync.client.connect(
            f"ws://{host}:{port}",
            compression=None,
            max_size=None,
            ping_timeout=600,
            open_timeout=60,
            close_timeout=10,
        )
        self.metadata = msgpack_numpy.unpackb(self._socket.recv(timeout=self._timeout))
        self.last_server_timing: dict = {}
        self.last_server_batch_size = 1

    def infer(self, image: np.ndarray, wrist: np.ndarray, state: np.ndarray, prompt: str) -> np.ndarray:
        """Request one raw qpos action chunk for current RoboMME observations."""

        self._socket.send(
            self._packer.pack(
                {
                    "observation/image": image,
                    "observation/wrist_image": wrist,
                    "observation/state": state,
                    "prompt": prompt,
                    "norm_key": "robomme",
                }
            )
        )
        response = self._socket.recv(timeout=self._timeout)
        if isinstance(response, str):
            raise RuntimeError(f"EVA-VLA server failed:\n{response}")
        body = msgpack_numpy.unpackb(response)
        if "actions" not in body:
            raise RuntimeError("EVA-VLA response does not contain actions")
        self.last_server_timing = body.get("server_timing", {})
        self.last_server_batch_size = int(body.get("server_batch_size", 1))
        return np.asarray(body["actions"], dtype=np.float32)

    def close(self) -> None:
        self._socket.close()


class HoldPositionVlaClient:
    """No-policy smoke client that repeatedly commands the observed qpos."""

    metadata = {"mock": "hold_position"}
    last_server_timing: dict = {}
    last_server_batch_size = 1

    def infer(self, image: np.ndarray, wrist: np.ndarray, state: np.ndarray, prompt: str) -> np.ndarray:
        del image, wrist, prompt
        return np.repeat(state[None], 20, axis=0)

    def close(self) -> None:
        return None


class AgentControlClient:
    """HTTP client for the centralized concurrent Agent service."""

    def __init__(self, base_url: str, timeout: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._session.trust_env = False

    def start(self, episode_id: str, goal: str, image_size: tuple[int, int], task_context: dict) -> None:
        response = self._session.post(
            f"{self.base_url}/episodes/start",
            json={
                "episode_id": episode_id,
                "goal": goal,
                "image_size": list(image_size),
                "task_context": task_context,
                "replace_existing": True,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()

    def decide(
        self,
        episode_id: str,
        step_index: int,
        image: np.ndarray,
        classes: list[str],
        gripper_aperture: float,
    ) -> dict:
        """Upload one current RGB frame and return a validated control command."""

        buffer = BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=95)
        response = self._session.post(
            f"{self.base_url}/episodes/{quote(episode_id, safe='')}/decide",
            json={
                "step_index": step_index,
                "image_base64": base64.b64encode(buffer.getvalue()).decode(),
                "classes": classes,
                "proprioception": {"gripper_aperture": gripper_aperture},
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def ingest_reference(
        self,
        episode_id: str,
        images: list[np.ndarray],
        classes: list[str],
        source_frames: int,
        storyboard_frames: int,
    ) -> dict:
        """Upload sampled demonstration frames without requesting robot control."""

        images = _sample_reference_frames(images, source_frames)
        encoded = []
        for image in images:
            buffer = BytesIO()
            Image.fromarray(image).save(buffer, format="JPEG", quality=75)
            encoded.append(base64.b64encode(buffer.getvalue()).decode())
        response = self._session.post(
            f"{self.base_url}/episodes/{quote(episode_id, safe='')}/reference",
            json={"images_base64": encoded, "classes": classes, "storyboard_frames": storyboard_frames},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def report_execution(
        self,
        episode_id: str,
        tool: str,
        start_step: int,
        end_step: int,
        requested_chunks: int,
        completed_chunks: int,
        outcome: str,
    ) -> None:
        """Report objective control timing without claiming subtask success."""

        response = self._session.post(
            f"{self.base_url}/episodes/{quote(episode_id, safe='')}/execution",
            json={
                "tool": tool,
                "start_step": start_step,
                "end_step": end_step,
                "requested_chunks": requested_chunks,
                "completed_chunks": completed_chunks,
                "executed_steps": end_step - start_step,
                "outcome": outcome,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()

    def ingest_transition(self, episode_id: str, images: list[np.ndarray], end_step_index: int) -> bool:
        """Upload a fixed-length control window for persistent object tracking."""

        encoded = []
        for image in _sample_transition_frames(images):
            buffer = BytesIO()
            Image.fromarray(image).save(buffer, format="JPEG", quality=85)
            encoded.append(base64.b64encode(buffer.getvalue()).decode())
        response = self._session.post(
            f"{self.base_url}/episodes/{quote(episode_id, safe='')}/transition",
            json={"images_base64": encoded, "end_step_index": end_step_index},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return bool(response.json()["tracked"])

    def end(self, episode_id: str) -> None:
        response = self._session.post(
            f"{self.base_url}/episodes/{quote(episode_id, safe='')}/end",
            timeout=self.timeout,
        )
        response.raise_for_status()

    def close(self) -> None:
        self._session.close()


def _latest_observation(obs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray(obs["front_rgb_list"][-1], dtype=np.uint8),
        np.asarray(obs["wrist_rgb_list"][-1], dtype=np.uint8),
        _pack_state(obs["joint_state_list"][-1], obs["gripper_state_list"][-1]),
    )


def _load_task_context(goal: str, task_context: Path | None, task_catalog: Path | None) -> dict:
    if task_context is not None:
        return json.loads(task_context.read_text())
    if task_catalog is None:
        return {}
    catalog = json.loads(task_catalog.read_text())
    if goal not in catalog["tasks"]:
        raise KeyError(f"task goal is absent from Agent catalog: {goal}")
    return catalog["tasks"][goal]


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _sample_reference_frames(images: list[np.ndarray], limit: int) -> list[np.ndarray]:
    if not images:
        return []
    indices = np.linspace(0, len(images) - 1, min(limit, len(images)), dtype=int)
    return [np.asarray(images[index], dtype=np.uint8) for index in dict.fromkeys(indices)]


def _sample_transition_frames(images: list[np.ndarray], window: int = 16) -> list[np.ndarray]:
    if not images:
        raise ValueError("transition must contain at least one frame")
    indices = np.linspace(0, len(images) - 1, window, dtype=int)
    return [np.asarray(images[index], dtype=np.uint8) for index in indices]


def run_episode(args: argparse.Namespace) -> dict:
    """Execute one episode and persist an auditable decision/result record."""

    builder = BenchmarkEnvBuilder(
        env_id=args.task,
        dataset="test",
        action_space="joint_angle",
        gui_render=False,
        max_steps=args.max_steps,
    )
    env = builder.make_env_for_episode(
        args.episode_id, include_maniskill_obs=args.oracle_steering and args.oracle_prompt_format == "stopcube_dense"
    )
    obs, info = env.reset()
    goal = info["task_goal"]
    goal = goal[0] if isinstance(goal, list) else goal
    image, wrist, state = _latest_observation(obs)
    home_state = state.copy()
    episode_key = f"{args.task}-ep{args.episode_id}"
    classes = [value.strip() for value in args.classes.split(",") if value.strip()]
    if args.oracle_steering or args.memer_url:
        context = {}
        agent = None
    else:
        context = add_robomme_spatial_hint_selectors(_load_task_context(goal, args.task_context, args.task_catalog))
        classes = select_robomme_detection_classes(goal, context, classes)
        agent = AgentControlClient(args.agent_url)
    vla = HoldPositionVlaClient() if args.mock_vla else EvaVlaClient(args.vla_host, args.vla_port, args.vla_timeout)
    output_dir = args.output_dir / episode_key
    output_dir.mkdir(parents=True, exist_ok=True)
    decisions = []
    control_trace = []
    frames = [np.concatenate([im, wr], axis=1) for im, wr in zip(obs["front_rgb_list"], obs["wrist_rgb_list"])]
    step_index = 0
    outcome = "unknown"
    started = time.perf_counter()
    agent_started = False
    reference_memory = None
    reference_frames = list(obs["front_rgb_list"][:-1])
    memer = (
        MemerClient(
            args.memer_url,
            goal,
            reference_frames,
            output_dir,
            args.memer_output_format,
            args.memer_vla_format,
            args.memer_json_point_order,
            "stopcube_dense"
            if args.memer_protocol in ("dense8", "symbolic_v3", "symbolic_v4", "reference_causal_v5", "integrated16_v6") and args.task == "StopCube"
            else args.memer_protocol,
            task_name=args.task,
        )
        if args.memer_url
        else None
    )
    if memer is not None:
        memer.add_frame(image)
    timeline_offset = 0
    first_vla_request_recorded = False
    try:
        if agent is not None:
            agent.start(episode_key, goal, (image.shape[1], image.shape[0]), context)
            agent_started = True
        if agent is not None and reference_frames:
            reference_result = agent.ingest_reference(
                episode_key,
                reference_frames,
                classes,
                args.reference_source_frames,
                args.reference_frames,
            )
            reference_memory = reference_result["memory"]
            timeline_offset = int(reference_result["timeline_index"]) + 1
        while step_index < args.max_steps:
            decision_started = time.perf_counter()
            if memer is not None:
                try:
                    command = memer.decide(step_index)
                except InvalidMemerOutput as error:
                    decisions.append(dict(tool="invalid_vlm_output", step_index=step_index, error=str(error)))
                    outcome = "fail"
                    break
            elif agent is None and args.oracle_prompt_format == "stopcube_dense":
                command = stopcube_oracle_command(env, obs, info, goal)
            elif agent is None:
                oracle_prompt = (
                    oracle_official_groundsg_prompt(goal, info)
                    if args.oracle_prompt_format == "official_groundsg"
                    else oracle_steering_prompt(
                        info,
                        (image.shape[1], image.shape[0]),
                        goal if args.oracle_prompt_format == "steering_json_goal" else None,
                    )
                )
                command = {
                    "tool": "steer_vla",
                    "prompt": oracle_prompt,
                    "max_chunks": 1,
                }
            else:
                command = agent.decide(
                    episode_key,
                    step_index + timeline_offset,
                    image,
                    classes,
                    float(state[-1]),
                )
            command["step_index"] = step_index
            command["observation_index"] = step_index + timeline_offset
            timing_key = (
                "memer_total_seconds" if memer is not None else ("oracle_seconds" if agent is None else "agent_seconds")
            )
            command[timing_key] = time.perf_counter() - decision_started
            decisions.append(command)
            tool = command["tool"]
            if tool in {"finish", "stop"}:
                outcome = f"agent_{tool}"
                break
            if tool == "wait":
                actions = state[None]
                chunks = 1
            elif tool == "home":
                actions = np.repeat(home_state[None], args.obs_horizon, axis=0)
                chunks = 1
            elif tool == "steer_vla":
                prompt = command["prompt"]
                if not isinstance(prompt, str):
                    prompt = json.dumps(prompt, separators=(",", ":"))
                requested_chunks = int(command["max_chunks"])
                chunks = min(requested_chunks, args.max_control_chunks)
                if chunks != requested_chunks:
                    command["requested_max_chunks"] = requested_chunks
                    command["max_chunks"] = chunks
            else:
                raise RuntimeError(f"unsupported Agent control tool: {tool}")

            control_start = step_index
            completed_chunks = 0
            transition_frames = [image]
            for _ in range(chunks):
                if tool == "steer_vla":
                    vla_started = time.perf_counter()
                    response_actions = vla.infer(image, wrist, state, prompt)
                    if response_actions.ndim != 2 or response_actions.shape[1] != state.shape[0]:
                        raise RuntimeError(
                            f"VLA action shape {response_actions.shape} does not match state shape {state.shape}"
                        )
                    if len(response_actions) < args.obs_horizon or not np.isfinite(response_actions).all():
                        raise RuntimeError(
                            f"VLA returned {len(response_actions)} actions for horizon {args.obs_horizon} "
                            f"(finite={bool(np.isfinite(response_actions).all())})"
                        )
                    actions = response_actions[: args.obs_horizon]
                    if not first_vla_request_recorded:
                        command["first_vla_request"] = {
                            "prompt": prompt,
                            "image_shape": list(image.shape),
                            "wrist_shape": list(wrist.shape),
                            "state_shape": list(state.shape),
                            "state": state.tolist(),
                            "response_actions_shape": list(response_actions.shape),
                            "response_actions_finite": bool(np.isfinite(response_actions).all()),
                            "executed_actions_shape": list(actions.shape),
                        }
                        first_vla_request_recorded = True
                    command.setdefault("vla_calls", 0)
                    command.setdefault("vla_seconds", 0.0)
                    command.setdefault("vla_server_infer_ms", [])
                    command.setdefault("vla_server_batch_sizes", [])
                    command["vla_calls"] += 1
                    command["vla_seconds"] += time.perf_counter() - vla_started
                    server_infer_ms = vla.last_server_timing.get("infer_ms")
                    if server_infer_ms is not None:
                        command["vla_server_infer_ms"].append(float(server_infer_ms))
                    command["vla_server_batch_sizes"].append(vla.last_server_batch_size)
                    command.setdefault("vla_server_timings", []).append(dict(vla.last_server_timing))
                chunk_start = step_index
                simulation_started = time.perf_counter()
                for action in actions:
                    state_before = state.copy()
                    obs, _, terminated, truncated, info = env.step(action)
                    step_index += 1
                    image, wrist, state = _latest_observation(obs)
                    if memer is not None:
                        memer.add_frame(image)
                    control_trace.append((chunk_start, state_before, action.copy(), state.copy()))
                    transition_frames.append(image)
                    if not args.no_video:
                        frames.append(np.concatenate([image, wrist], axis=1))
                    if terminated or truncated:
                        outcome = info.get("status", "terminated")
                        break
                    if step_index >= args.max_steps:
                        break
                command["simulation_seconds"] = (
                    command.get("simulation_seconds", 0.0) + time.perf_counter() - simulation_started
                )
                completed_chunks += step_index - chunk_start == len(actions)
                if outcome != "unknown" or step_index >= args.max_steps:
                    break
            if agent is not None:
                agent.ingest_transition(
                    episode_key,
                    transition_frames,
                    step_index + timeline_offset,
                )
                agent.report_execution(
                    episode_key,
                    tool,
                    control_start + timeline_offset,
                    step_index + timeline_offset,
                    chunks,
                    completed_chunks,
                    "running" if outcome == "unknown" else outcome,
                )
            if outcome != "unknown":
                break
        if step_index >= args.max_steps and outcome == "unknown":
            outcome = "timeout"
    finally:
        try:
            if agent_started:
                agent.end(episode_key)
        finally:
            if agent is not None:
                agent.close()
            if memer is not None:
                memer.close()
            vla.close()
            env.close()
            if control_trace:
                np.savez_compressed(
                    output_dir / "control_trace.npz",
                    chunk_start=np.asarray([row[0] for row in control_trace]),
                    state_before=np.stack([row[1] for row in control_trace]),
                    absolute_action=np.stack([row[2] for row in control_trace]),
                    state_after=np.stack([row[3] for row in control_trace]),
                )

    result = {
        "task": args.task,
        "episode_id": args.episode_id,
        "goal": goal,
        "conditioning_source": f"{args.memer_output_format}_memer_vllm"
        if args.memer_url
        else ("simulator_oracle" if args.oracle_steering else "agent"),
        "oracle_prompt_format": args.oracle_prompt_format if args.oracle_steering else None,
        "outcome": outcome,
        "steps": step_index,
        "wall_seconds": time.perf_counter() - started,
        "vla_metadata": vla.metadata,
        "reference_frame_count": len(reference_frames),
        "reference_memory": reference_memory,
        "decisions": decisions,
    }
    if not args.no_video:
        imageio.mimsave(output_dir / f"rollout_{outcome}.mp4", frames, fps=10)
    _write_json(output_dir / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode-id", type=int, default=0)
    parser.add_argument("--agent-url", default="http://127.0.0.1:8766")
    parser.add_argument("--vla-host", default="127.0.0.1")
    parser.add_argument("--vla-port", type=int, default=5432)
    parser.add_argument("--vla-timeout", type=float, default=180.0)
    parser.add_argument("--obs-horizon", type=int, default=16)
    parser.add_argument("--max-control-chunks", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1300)
    parser.add_argument("--reference-frames", type=int, default=32)
    parser.add_argument("--reference-source-frames", type=int, default=256)
    parser.add_argument(
        "--classes",
        default="red cube,blue cube,green cube,target,button,container,peg,bin,box",
    )
    parser.add_argument("--task-context", type=Path)
    parser.add_argument("--task-catalog", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("temp/robomme_agent_rollout"))
    parser.add_argument("--mock-vla", action="store_true")
    parser.add_argument("--oracle-steering", action="store_true")
    parser.add_argument("--memer-url")
    parser.add_argument("--memer-output-format", choices=("official", "steering_json"), default="official")
    parser.add_argument("--memer-vla-format", choices=("same", "official", "steering_json"), default="same")
    parser.add_argument("--memer-json-point-order", choices=("legacy_yx", "xy"), default="legacy_yx")
    parser.add_argument(
        "--memer-protocol", choices=("memer", "stopcube_dense", "dense8", "symbolic_v3", "symbolic_v4", "reference_causal_v5", "integrated16_v6"), default="memer"
    )
    parser.add_argument(
        "--oracle-prompt-format",
        choices=("steering_json", "steering_json_goal", "official_groundsg", "stopcube_dense"),
        default="steering_json",
    )
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.obs_horizon,
            args.max_control_chunks,
            args.max_steps,
            args.reference_frames,
            args.reference_source_frames,
            args.vla_timeout,
        )
        <= 0
    ):
        parser.error("horizons, step limits, reference frame limits, and VLA timeout must be positive")
    print(json.dumps(run_episode(args), indent=2))


if __name__ == "__main__":
    main()
