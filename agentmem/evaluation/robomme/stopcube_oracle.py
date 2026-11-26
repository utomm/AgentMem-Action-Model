"""Live StopCube oracle for the online countdown and cube-grounding protocol."""

import json

import numpy as np

from agentmem.evaluation.robomme.task_context import oracle_steering_prompt


def stopcube_oracle_command(env, obs: dict, info: dict, goal: str) -> dict:
    """Build training-compatible conditioning from the current simulator observation.

    Args:
        env: Wrapped StopCube environment with privileged motion parameters.
        obs: Current batch of observations, including the original segmentation.
        info: Online subgoal and success metadata for the current observation.
        goal: Overall task instruction.

    Returns:
        VLA command with native XY hints and auditable oracle evidence.
    """
    task_env = env.unwrapped
    assert task_env.spec.id == "StopCube"
    raw = obs["maniskill_obs"][-1]
    segmentation = raw["sensor_data"]["base_camera"]["segmentation"][0].detach().cpu().numpy().squeeze()
    cube_ids = [key for key, actor in task_env.segmentation_id_map.items() if actor is task_env.cube]
    pixels = np.argwhere(np.isin(segmentation, cube_ids))
    if not len(pixels):
        raise ValueError("Live StopCube oracle cannot locate the visible cube")
    height, width = segmentation.shape
    y, x = pixels.mean(axis=0)
    point = [round(float(x) * 1000 / (width - 1)), round(float(y) * 1000 / (height - 1))]
    # StopCube moves the actor after rendering the observation returned by step().
    visible_step = max(0, int(task_env.elapsed_steps) - 1)
    visits = min(task_env.stop_time - 1, (visible_step + task_env.move_interval // 2) // task_env.move_interval)
    if info["status"] == "success":
        visits = task_env.stop_time
    remaining = task_env.stop_time - visits
    conditioning = oracle_steering_prompt(info, (width, height))
    if not conditioning["task"].startswith("move to the top"):
        conditioning["hints"] = [{"point_2d": point, "label": "move_target"}]
    conditioning["task"] += f"; {remaining} target visits remaining"
    goal = goal.strip().replace("_", " ").replace("\n", " ")
    text = json.dumps(conditioning, ensure_ascii=False, separators=(",", ":"))
    return {
        "tool": "steer_vla",
        "prompt": f"Task: {goal};\nCurrent Subgoal: {text};\nAction: ",
        "max_chunks": 1,
        "conditioning": conditioning,
        "oracle_evidence": {
            "protocol": "stopcube_cube_last_frame_v1",
            "stage_source": "simple_subgoal_online",
            "cube_source": "current_observation_segmentation_centroid",
            "cube_xy": point,
            "visible_motion_step": visible_step,
            "half_cycle_steps": task_env.move_interval,
            "target_visits": task_env.stop_time,
            "remaining_visits": remaining,
        },
    }
