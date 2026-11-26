"""Record control-rate head video and native simulator judge results."""

import json
import time
from pathlib import Path
from uuid import uuid4

import imageio.v2 as imageio
import numpy as np


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


class CaseRecorder:
    """Observe native judge calls without adding calls or changing their return values."""

    def __init__(self, root, task, rank, episode, seed, env, observation=None):
        self.root = Path(root) / "cases" / task / f"rank{rank}_ep{episode:03d}_seed{seed}" / uuid4().hex
        self.root.mkdir(parents=True)
        self.env = env
        self.task = task
        self.frame = 0
        self.judge_calls = []
        self.original_check = env.check_success
        env.check_success = self._check_success
        self.trace = (self.root / "trace.jsonl").open("w", buffering=1)
        self.video = imageio.get_writer(str(self.root / "head.mp4"), format="FFMPEG", mode="I", fps=15, codec="libx264")
        self.record("initial", 0, observation=observation)

    def _check_success(self, *args, **kwargs):
        result = self.original_check(*args, **kwargs)
        self.judge_calls.append(dict(result=bool(result), action_count=int(self.env.take_action_cnt)))
        return result

    def record(self, event, step, observation=None, **fields):
        """Save an event; initial/action events each append one head-camera frame.

        Args:
            event: Initial, action, decision or terminal event name.
            step: Number of executed control actions.
            observation: Optional observation already captured after this action; never reused across actions.
            fields: JSON-serializable action/decision details; arrays are supported.

        Returns:
            None. Privileged simulator fields are written only to diagnostic files.
        """
        env = self.env
        state = {name: getattr(env, name) for name in (
            "press_cnt_1", "press_cnt_2", "press_cnt_check_button", "card_id_1", "card_id_2",
            "press_flag_1", "press_flag_2", "press_flag_check_button", "press_cnt", "press_flag",
            "stage_id", "current_state_pointer", "target_state_transition", "fail_flag", "flag",
            "get_obs_cnt", "selected_idx", "max_reward",
        ) if hasattr(env, name)}
        actors = {}
        for name in ("T_block1", "T_block2", "block", "block1", "block2", "green_mat", "mid_mat", "final_occupy_mat"):
            if hasattr(env, name):
                pose = getattr(env, name).get_pose()
                actors[name] = dict(position=np.asarray(pose.p), quaternion=np.asarray(pose.q))
        for name in ("blocks_lst", "mat_lst"):
            if hasattr(env, name):
                actors[name] = [dict(position=np.asarray(actor.get_pose().p), quaternion=np.asarray(actor.get_pose().q)) for actor in getattr(env, name)]
        snapshot = dict(simulator_success=bool(env.eval_success), native_judge_calls=self.judge_calls,
                        judge_state=state, actors=actors,
                        arm_poses={arm: np.asarray(env.get_arm_pose(arm)) for arm in ("left", "right")})
        self.judge_calls = []
        if self.task == "swap_T":
            criteria = {}
            for color, actor, target, reference, arm in (
                ("red", env.T_block1, env.target_pose2, env.verify_T_block1_q, "left"),
                ("blue", env.T_block2, env.target_pose1, env.verify_T_block2_q, "right"),
            ):
                pose = actor.get_pose()
                q, ref = np.asarray(pose.q, dtype=float), np.asarray(reference, dtype=float)
                angle = 2 * np.arccos(np.clip(abs(np.dot(q / (np.linalg.norm(q) + 1e-12), ref / (np.linalg.norm(ref) + 1e-12))), -1, 1))
                error = float(np.linalg.norm(np.asarray(pose.p)[:2] - np.asarray(target)[:2]))
                criteria[color] = dict(xy_error=error, angle_error_degrees=float(np.degrees(angle)),
                                       xy_pass=error < 0.025, angle_pass=bool(angle < np.deg2rad(15)),
                                       height_pass=bool(pose.p[2] < 0.77),
                                       gripper_open=bool(getattr(env, f"is_{arm}_gripper_open")()))
            snapshot["swap_T_criteria"] = criteria
        if event in ("initial", "action"):
            obs = env.get_obs() if observation is None else observation
            snapshot["joint_state"] = obs["joint_action"]["vector"]
            self.video.append_data(np.asarray(obs["observation"]["head_camera"]["rgb"], dtype=np.uint8))
            snapshot["video_frame"] = self.frame
            self.frame += 1
        self.trace.write(json.dumps({"event": event, "step": step, "timestamp": time.time(), **snapshot, **fields}, default=_json_value) + "\n")

    def close(self):
        self.env.check_success = self.original_check
        self.video.close()
        self.trace.close()


class NullRecorder:
    """Skip control traces and videos for the default lightweight run."""

    def __init__(self, root, task, rank, episode, seed, env, observation=None):
        self.root = Path(root)
        self.frame = 0

    def record(self, *args, **kwargs):
        pass

    def close(self):
        pass
