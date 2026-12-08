from agentmem.evaluation.robomme.streaming import SYSTEM as STREAMING_SYSTEM, REFERENCE_CAUSAL_V5_INSTRUCTION
"""Official MemER prompts and predicted keyframe memory over a vLLM endpoint."""

import base64
import json
import re
import time

from .retry import request_validated
from io import BytesIO
from pathlib import Path

import imageio.v2 as imageio
import requests
from PIL import Image

from agentmem.evaluation.robomme.task_context import oracle_official_groundsg_prompt
from agentmem.evaluation.robomme.streaming import (
    SYMBOLIC_INSTRUCTION, SYMBOLIC_TASKS, SYMBOLIC_V4_INSTRUCTION, SYMBOLIC_V4_TASKS,
    SubtaskRecorder, make_messages, retain_symbolic_v4_frames,
)

BOX = re.compile(r"<\|box_start\|>\((\d+),\s*(\d+)\)<\|box_end\|>")
TASK_SYSTEM_PROMPTS = json.loads(Path(__file__).with_name("task_system_prompts.json").read_text())
SUBTASK_TEMPLATES = json.loads(Path(__file__).with_name("memer_subtask_templates.json").read_text())

SYSTEM = "You are a robot program that predicts actions. The current input images from the front-view camera shows the most recent actions the robot has executed. The past keyframes are selected frames of particular importance from all the actions the robot has executed so far. Based on these, output the current subtask the robot should execute and nothing else. Some tasks may have a video input for initial setup, some may not.\n\nReturn a JSON with:\n- current_subtask: the action that should be executed at the current timestep\n- keyframe_positions: list of frame positions (1-indexed) from the current input images where actions change"


JSON_SYSTEM = """You are a robot program that predicts the current subtask from the task goal, reference video when present, selected historical keyframes, and recent front-view images. Return only a JSON object with:
- task: the coordinate-free subtask to execute now, preserving object descriptions, counts, and direction
- hints: optional list of {"point_2d": [x, y], "label": label}; coordinates are integers from 0 to 1000, left to right and top to bottom in the front-view image
- keyframe_positions: positions (1-indexed) in the current input images where actions change
For one point, use grasp_target for pick-up subtasks, place_target for place/put/drop/insert subtasks, and move_target otherwise. For two-point push or hook subtasks, list move_target then place_target. Omit hints when no point is available. Do not output null or explanatory text."""


def convert_prediction(prediction: dict, source: str, target: str, json_point_order: str = "legacy_yx") -> dict:
    """Convert MemER subtask schemas through their training pixel conventions.

    Args:
        prediction: Parsed VLM output, including unchanged keyframe positions.
        source: Official YX box-token text or steering_json hints.
        target: Desired VLA conditioning schema, with XY points for JSON.
        json_point_order: Coordinate order learned by the source JSON checkpoint.

    Returns:
        Converted prediction with original subtask semantics and memory positions.
    """
    if source == "steering_json" and json_point_order == "legacy_yx":
        prediction = dict(prediction)
        if "hints" in prediction:
            prediction["hints"] = [dict(hint, point_2d=hint["point_2d"][::-1]) for hint in prediction["hints"]]
    if source == target:
        return prediction
    positions = prediction["keyframe_positions"]
    if source == "official":
        text = prediction["current_subtask"]
        points = BOX.findall(text)
        task = BOX.sub("<bbox>", text).replace(" at <bbox>", "")
        if "<bbox>" in task or len(points) > 2:
            raise ValueError(f"Unconvertible grounded subtask: {text}")
        labels = (
            ("move_target", "place_target")
            if len(points) == 2
            else (
                "grasp_target"
                if task.startswith("pick up")
                else "place_target"
                if task.startswith(("place", "put", "drop", "insert"))
                else "move_target",
            )
        )
        value = {"task": task, "keyframe_positions": positions}
        if points:
            value["hints"] = [
                {
                    "point_2d": [round(min(255, round(int(v) * 256 / 1000)) * 1000 / 255) for v in reversed(point)],
                    "label": label,
                }
                for point, label in zip(points, labels)
            ]
        return value
    task = prediction["task"]
    hints = prediction.get("hints", [])
    if not hints:
        text = task
    else:
        text = SUBTASK_TEMPLATES[task]
        if text.count("<bbox>") != len(hints):
            raise ValueError(f"Subtask/point count mismatch: {prediction}")
        for hint in hints:
            x, y = [round(round(v * 255 / 1000) * 1000 / 256) for v in hint["point_2d"]]
            text = text.replace("<bbox>", f"<|box_start|>({y},{x})<|box_end|>", 1)
    return {"current_subtask": text, "keyframe_positions": positions}


def image_part(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


def validate_prediction(raw, indices, symbolic, output_format):
    """Validate Agent JSON before any episode memory is updated.

    Args:
        raw: Generated JSON string.
        indices: Indices of the current observation frames.
        symbolic: Whether a facts list is required.
        output_format: Official MemER or steering JSON schema.

    Returns:
        Validated prediction dictionary.
    """
    prediction = json.loads(raw.removesuffix("<|im_end|>").strip())
    if symbolic:
        memory = prediction["memory"]
        if not isinstance(memory, list) or not all(isinstance(f, str) and f.strip() for f in memory):
            raise ValueError("Symbolic memory must be a list of nonempty factual strings")
    positions = prediction["keyframe_positions"]
    task_key = "task" if output_format == "steering_json" else "current_subtask"
    if (
        not isinstance(prediction[task_key], str)
        or not prediction[task_key].strip()
        or not isinstance(positions, list)
        or not all(type(p) is int and 1 <= p <= len(indices) for p in positions)
    ):
        raise ValueError(f"Invalid MemER prediction: {prediction}")
    if output_format == "steering_json":
        hints = prediction.get("hints", [])
        if not isinstance(hints, list) or len(hints) > 2:
            raise ValueError(f"Invalid hints: {hints}")
        for hint in hints:
            point = hint["point_2d"]
            if (
                hint["label"] not in ("grasp_target", "place_target", "move_target")
                or not isinstance(point, list)
                or len(point) != 2
                or not all(type(x) is int and 0 <= x <= 1000 for x in point)
            ):
                raise ValueError(f"Invalid hint: {hint}")
    return prediction


class InvalidMemerOutput(ValueError):
    """A model response cannot be decoded as JSON."""


class MemerClient:
    """Maintain episode-local image memory; never consume oracle subgoals."""

    def __init__(
        self,
        url: str,
        goal: str,
        reference: list,
        output: Path,
        output_format: str = "official",
        vla_format: str = "same",
        json_point_order: str = "legacy_yx",
        protocol: str = "memer",
        task_name: str = "",
    ):
        if protocol == "integrated16_v6":
            protocol = ("reference_causal_v5" if task_name in {"PatternLock", "RouteStick", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "VideoUnmask", "VideoUnmaskSwap"}
                        else "symbolic_v3" if task_name == "ButtonUnmaskSwap" else "dense8")
        self.task_name = task_name
        self.protocol = protocol
        self.symbolic = protocol == "reference_causal_v5" or (protocol == "symbolic_v3" and task_name in SYMBOLIC_TASKS) or (
            protocol == "symbolic_v4" and task_name in SYMBOLIC_V4_TASKS
        )
        self.recorder = SubtaskRecorder(symbolic=self.symbolic)
        if protocol != "memer" and (
            output_format != "steering_json" or vla_format not in ("same", "steering_json") or json_point_order != "xy"
        ):
            raise ValueError("Dense streaming requires native XY JSON conditioning")
        if protocol == "stopcube_dense" and reference:
            raise ValueError("StopCube has no reference phase")
        self.json_point_order = json_point_order
        self.output_format = output_format
        self.vla_format = output_format if vla_format == "same" else vla_format
        self.url = url.rstrip("/")
        self.goal = goal
        self.output = output
        self.frames = []
        self.reference_count = 0
        self.reference_processed = False
        if protocol in ("dense8", "symbolic_v3", "symbolic_v4", "reference_causal_v5"):
            self.frames = [frame.copy() for frame in reference]
            self.reference_count = len(reference)
        self.keyframes = {}
        self.session = requests.Session()
        self.session.trust_env = False
        self.video = None
        if reference and protocol == "memer":
            path = output / "reference.mp4"
            video_frames = (
                reference if len(reference) >= 30 else [*reference, *([reference[-1]] * (30 - len(reference)))]
            )
            imageio.mimsave(path, video_frames, fps=30, codec="libx264")
            self.video = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()

    def add_frame(self, image):
        self.frames.append(image.copy())

    def decide(self, step: int) -> dict:
        """Predict a grounded subgoal from current and remembered frames.

        Args:
            step: Current simulator control-step index.

        Returns:
            VLA command with raw prediction, memory indices and request timing.
        """
        if self.reference_count and not self.reference_processed:
            self._decide_window([0], -1, "reference")
            for first in range(2, self.reference_count, 16):
                self._decide_window(list(range(first, min(first + 16, self.reference_count), 2)), -1, "reference")
            self.reference_processed = True
        indices = (
            [self.reference_count]
            if len(self.frames) == self.reference_count + 1
            else list(range(len(self.frames) - 15, len(self.frames), 2))
        )
        return self._decide_window(indices, step, "execution")

    def _decide_window(self, indices: list[int], step: int, phase: str) -> dict:
        start = time.perf_counter()
        past = sorted(self.keyframes)
        parts = []
        if self.video is not None:
            parts.extend(
                [
                    {"type": "text", "text": "The task has a video input for initial setup: "},
                    {"type": "video_url", "video_url": {"url": self.video}},
                    {"type": "text", "text": "\n"},
                ]
            )
        parts.append(
            {
                "type": "text",
                "text": f"The task goal is: {self.goal}\nHere are the selected frames from the entirety of the full execution that are of particular importance:[",
            }
        )
        for j, i in enumerate(past):
            if j:
                parts.append({"type": "text", "text": ", "})
            parts.append(image_part(self.keyframes[i]))
        parts.append({"type": "text", "text": "]\nHere is current input image list from the front-view camera: ["})
        for j, i in enumerate(indices):
            if j:
                parts.append({"type": "text", "text": ", "})
            parts.append(image_part(self.frames[i]))
        parts.append(
            {"type": "text", "text": "]\n\nWhat subtask should the robot execute and what is the keyframe position?"}
        )
        system = JSON_SYSTEM if self.output_format == "steering_json" else SYSTEM
        request = dict(
            model="memer",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": parts}],
            temperature=0,
            max_tokens=256 if self.output_format == "steering_json" else 128,
            skip_special_tokens=False,
            chat_template_kwargs={"enable_thinking": False},
        )
        if self.protocol != "memer":
            self.recorder.enter_phase(phase)
            before = self.recorder.snapshot()
            messages = make_messages(
                self.goal,
                phase,
                before,
                ["reference" if i < self.reference_count else "execution" for i in past],
                len(indices),
                None,
                "stopcube_cube_last_frame_v1" if self.protocol == "stopcube_dense" else None,
            )
            messages[0]["content"] = TASK_SYSTEM_PROMPTS[self.task_name]
            if self.symbolic:
                messages[0]["content"] += SYMBOLIC_V4_INSTRUCTION if self.protocol == "symbolic_v4" else SYMBOLIC_INSTRUCTION
                request["max_tokens"] = 1024
            if self.protocol == "reference_causal_v5":
                messages[0]["content"] = STREAMING_SYSTEM + REFERENCE_CAUSAL_V5_INSTRUCTION
            assert all(i < indices[0] for i in past)
            images = [self.keyframes[i] for i in past] + [self.frames[i] for i in indices]
            texts = messages[1]["content"].split("<image>")
            content = []
            for text, im in zip(texts, images):
                content.extend([{"type": "text", "text": text}, image_part(im)])
            content.append({"type": "text", "text": texts[-1]})
            messages[1]["content"] = content
            request["messages"] = messages
        sent = time.perf_counter()
        prediction, body, attempts = request_validated(
            self.session, self.url + "/chat/completions", request,
            lambda raw: validate_prediction(raw, indices, self.symbolic, self.output_format),
        )
        returned = time.perf_counter()
        with (self.output / "generation_attempts.jsonl").open("a") as log:
            log.write(json.dumps(dict(phase=phase, step_index=step, attempts=attempts)) + "\n")
        if prediction is None:
            record = dict(error=attempts[-1]['error'], phase=phase, step_index=step, attempts=attempts)
            (self.output / "invalid_prediction.json").write_text(json.dumps(record, indent=2))
            raise InvalidMemerOutput(attempts[-1]['error'])
        positions = prediction["keyframe_positions"]
        retained = None
        if self.protocol in ("symbolic_v4", "reference_causal_v5"):
            retained = set(retain_symbolic_v4_frames(self.keyframes, [indices[p - 1] for p in positions], self.reference_count))
        for p in positions:
            i = indices[p - 1]
            if retained is None or i in retained:
                self.keyframes[i] = self.frames[i]
        if self.protocol != "memer":
            self.recorder.update(phase, prediction)
        else:
            groups = []
            for i in sorted(self.keyframes):
                if not groups or i - groups[-1][-1] > 8:
                    groups.append([i])
                else:
                    groups[-1].append(i)
            self.keyframes = {g[len(g) // 2]: self.keyframes[g[len(g) // 2]] for g in groups}
        conditioning = convert_prediction(prediction, self.output_format, self.vla_format, self.json_point_order)
        if self.vla_format == "steering_json":
            steering = {key: conditioning[key] for key in ("task", "hints") if key in conditioning}
            text = json.dumps(steering, ensure_ascii=False, separators=(",", ":"))
            goal = self.goal.strip().replace("_", " ").replace("\n", " ")
            prompt = f"Task: {goal};\nCurrent Subgoal: {text};\nAction: "
        else:
            subgoal = re.sub(
                r"<\|box_start\|>\((\d+),(\d+)\)<\|box_end\|>",
                lambda m: f"<{int(int(m[1]) * 256 / 1000)}, {int(int(m[2]) * 256 / 1000)}>",
                conditioning["current_subtask"],
            )
            prompt = oracle_official_groundsg_prompt(self.goal, {"grounded_subgoal_online": subgoal})
        command = dict(
            tool="steer_vla",
            prompt=prompt,
            max_chunks=1,
            vlm_seconds=returned - sent,
            vlm_prepare_seconds=sent - start,
            vlm_request_id=body["id"],
            vlm_usage=body["usage"],
            prediction=prediction,
            conditioning=conditioning,
            vla_format=self.vla_format,
            json_point_order=self.json_point_order,
            current_frames=indices,
            past_keyframes=past,
            next_keyframes=sorted(self.keyframes),
            step_index=step,
            timestamp=time.time(),
        )
        if self.protocol != "memer":
            command.update(
                protocol=self.protocol,
                phase=phase,
                decision_memory=before,
                next_decision_memory=self.recorder.snapshot(),
            )
        with (self.output / "memer.jsonl").open("a") as stream:
            stream.write(json.dumps(command) + "\n")
        return command

    def close(self):
        self.session.close()
