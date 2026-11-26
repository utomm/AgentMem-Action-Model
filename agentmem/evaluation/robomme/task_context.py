"""RoboMME-specific additions to the benchmark-neutral Agent task context."""

import json
import re

_POINT_PATTERN = re.compile(r"<\s*(\d+)\s*,\s*(\d+)\s*>")


def oracle_official_groundsg_prompt(goal: str, info: dict) -> str:
    """Format simulator oracle text exactly like the official GroundSG dataset builder."""

    task = str(goal).strip().replace("_", " ").replace("\n", " ")
    subgoal = str(info["grounded_subgoal_online"]).strip().replace("_", " ").replace("\n", " ")
    return f"Task: {task};\nCurrent Subgoal: {subgoal};\nAction: "


def oracle_steering_prompt(info: dict, image_size: tuple[int, int], goal: str | None = None) -> dict | str:
    """Convert privileged online simulator annotations to EVA steering input.

    Args:
        info: Current RoboMME step metadata with simple and grounded subgoals.
        image_size: Agent-view image size as ``(width, height)``.
        goal: Optional overall task for the training-compatible wrapped JSON format.

    Returns:
        Task/hints dictionary, or a formatted task/subgoal string when goal is given.
    """

    task = str(info["simple_subgoal_online"]).strip().lower()
    grounded = str(info["grounded_subgoal_online"])
    width, height = image_size
    points = [
        [round(int(x) * 1000 / (width - 1)), round(int(y) * 1000 / (height - 1))]
        for y, x in _POINT_PATTERN.findall(grounded)
    ]
    if len(points) == 2:
        labels = ("move_target", "place_target")
    elif task.startswith("pick up"):
        labels = ("grasp_target",)
    elif task.startswith(("place", "put", "drop", "insert")):
        labels = ("place_target",)
    else:
        labels = ("move_target",)
    prompt = {"task": task}
    if points:
        prompt["hints"] = [{"point_2d": point, "label": label} for label, point in zip(labels, points)]
    if goal is not None:
        goal = goal.strip().replace("_", " ").replace("\n", " ")
        text = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
        return f"Task: {goal};\nCurrent Subgoal: {text};\nAction: "
    return prompt


def select_robomme_detection_classes(goal: str, context: dict, classes: list[str]) -> list[str]:
    """Keep detector labels that can participate in this episode's task.

    Args:
        goal: Episode-level language instruction.
        context: Serialized RoboMME task context containing legal subtasks.
        classes: Available open-vocabulary detector labels.

    Returns:
        Relevant labels in their original order, or all labels when none match.
    """

    task_text = " ".join((goal, *context.get("allowed_subtasks", ()))).casefold()
    cube_labels = [label for label in classes if label.casefold().endswith(" cube")]
    specific_cubes = {label for label in cube_labels if label.casefold() in task_text}
    generic_cube_task = not specific_cubes and ("cube" in task_text or "block" in task_text)
    has_peg_label = any(label.casefold() == "peg" for label in classes)
    selected = []
    for label in classes:
        normalized = label.casefold()
        if label in cube_labels:
            if label in specific_cubes or generic_cube_task:
                selected.append(label)
        elif normalized == "cube":
            if generic_cube_task and not cube_labels:
                selected.append(label)
        elif normalized == "peg":
            if "peg" in task_text or "stick" in task_text:
                selected.append(label)
        elif normalized == "stick":
            if "stick" in task_text and not has_peg_label:
                selected.append(label)
        elif normalized in task_text:
            selected.append(label)
    return selected or list(classes)


def add_robomme_spatial_hint_selectors(context: dict) -> dict:
    """Bind explicit left/right target language using the fixed agent camera.

    Args:
        context: Serialized Agent task context from the RoboMME catalog.

    Returns:
        A shallow copy with deterministic selectors for spatial target references.
    """

    value = dict(context)
    selectors = {}
    for subtask in value.get("allowed_subtasks", ()):
        if "right-side target" in subtask:
            selection = "min_x"
        elif "left-side target" in subtask:
            selection = "max_x"
        else:
            continue
        if "move_object" in value.get("hint_roles", {}).get(subtask, ()):
            selectors[subtask] = {"move_object": {"label": "target", "selection": selection}}
    if selectors:
        value["hint_selectors"] = selectors
    return value
