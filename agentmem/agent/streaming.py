"""Deterministic text memory and prompts shared by streaming data and inference."""

import json
from copy import deepcopy

SYSTEM = (
    "You observe a robot task as a continuous stream. During reference, describe the demonstrated current subtask; "
    "do not command the live robot. During execution, predict the current subtask to execute. "
    "Use the overall task, ordered past observations, previous decision and current images. "
    "Text history records previous decisions, not proof of successful completion. "
    "Return only JSON with task, optional hints, and keyframe_positions. "
    "Hints are {point_2d:[x,y],label} with integer coordinates 0..1000; labels are grasp_target for picking, "
    "place_target for placing/dropping/inserting, move_target otherwise; two-point push/hook uses move_target "
    "then place_target. keyframe_positions is a possibly empty list of 1-based positions in CURRENT images "
    "worth remembering for stage, count, or motion changes. Never index past images. "
    "StopCube task text also states remaining target visits. Do not output timestamps or explanations."
)


SYMBOLIC_TASKS = frozenset(
    {"VideoPlaceButton", "VideoPlaceOrder", "VideoRepick", "VideoUnmaskSwap", "ButtonUnmaskSwap"}
)
SYMBOLIC_INSTRUCTION = (
    " Also return memory, a complete compact list of factual strings to retain for the next decision. "
    "Preserve previously confirmed relevant facts unless new visible evidence corrects them. "
    "Keep reference observations separate from execution progress. A command is not evidence of completion. "
    "Record observed placement order, button-event relations, target identity and confirmed relocations when relevant. "
    "Use stable visual identities and fixed stationary location anchors in XY coordinates 0..1000. "
    "During movement retain identity, mark moving, and do not update coordinates until a new stationary location is visible. "
    "Do not guess unseen events or future destinations; use unknown when evidence is insufficient. "
    "Memory is symbolic history for you, not a robot command. Keep task, hints and keyframe_positions unchanged in meaning."
)


SYMBOLIC_V4_TASKS = frozenset({"PatternLock", "VideoPlaceButton", "VideoRepick"})
SYMBOLIC_V4_INSTRUCTION = (
    " Also return memory, a complete compact list of observed facts for the next decision. "
    "Keep reference observations separate from confirmed execution progress. A command is not completion. "
    "For PatternLock retain the demonstrated direction sequence and confirmed execution segment count. "
    "For VideoPlaceButton retain the placement target requested before or after the observed button press. "
    "For VideoRepick retain the demonstrated cube identity, last stationary location and confirmed pickup progress. "
    "Use fixed XY 0..1000 anchors only for stationary objects; mark moving without predicting unseen destinations. "
    "Select initial layout, visible arrivals, grasp or release evidence, button contact and identity-changing motion. "
    "Do not invent unseen events. Keep memory short; task and hints remain the current robot command."
)


def retain_symbolic_v4_frames(past, selected, reference_count):
    """Retain selected evidence frames with same-phase temporal deduplication.

    Args:
        past: Previously retained absolute frame indices.
        selected: Newly selected absolute frame indices, in observed time order.
        reference_count: First execution frame index.

    Returns:
        Sorted retained frame indices; selections within eight frames of a retained
        frame in the same phase are redundant.
    """
    kept = sorted(set(past))
    for frame in sorted(set(selected)):
        same_phase = [i for i in kept if (i < reference_count) == (frame < reference_count)]
        if not any(abs(frame - i) <= 8 for i in same_phase):
            kept.append(frame)
    return sorted(kept)


class SubtaskRecorder:
    """Keep completed decision segments separately from the active prediction."""

    def __init__(self, symbolic=False):
        self.symbolic = symbolic
        self.facts = []
        self.history = []
        self.active = None

    def enter_phase(self, phase):
        if self.active is not None and self.active["phase"] != phase:
            self.history.append({"phase": self.active["phase"], "task": self.active["task"]})
            self.active = None

    def snapshot(self):
        result = {"history": self.history, "active": self.active}
        if self.symbolic:
            result["facts"] = self.facts
        return deepcopy(result)

    def update(self, phase, output):
        """Record a decision after consuming its window, ignoring coordinate jitter.

        Args:
            phase: Reference or execution.
            output: Parsed JSON prediction with task and optional hints.

        Returns:
            None. Consecutive identical task strings form one segment.
        """
        if self.symbolic:
            facts = output["memory"]
            if not isinstance(facts, list) or not all(isinstance(f, str) and f.strip() for f in facts):
                raise ValueError("Symbolic memory must be a list of nonempty factual strings")
            self.facts = deepcopy(facts)
        self.enter_phase(phase)
        task = " ".join(output["task"].strip().lower().split())
        if self.active is not None and self.active["task"] != task:
            self.history.append({"phase": phase, "task": self.active["task"]})
        self.active = {"phase": phase, "task": task}
        if "hints" in output:
            self.active["hints"] = deepcopy(output["hints"])


def make_messages(goal, phase, memory, past_phases, current_count, output, grounding_protocol=None):
    """Build text-only metadata plus image placeholders without absolute times.

    Args:
        goal: Overall task instruction.
        phase: Current reference/execution stage.
        memory: Recorder snapshot before the current prediction.
        past_phases: Stage of each history image in temporal order.
        current_count: Number of newly observed images, at most eight.
        output: Ground-truth JSON target, or None for inference.
        grounding_protocol: Optional dataset-specific hint semantics.

    Returns:
        Chat messages; callers supply images in past-then-current order.
    """
    past = "\n".join(f"Past keyframe {i + 1} ({stage}): <image>" for i, stage in enumerate(past_phases))
    current = "\n".join(f"Current image {i + 1}: <image>" for i in range(current_count))
    prompt = (
        f"Overall task: {goal}\nPhase: {phase}\nDecision memory: {json.dumps(memory, ensure_ascii=False)}\n"
        f"Past keyframes:\n{past}\nCurrent images:\n{current}"
    )
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    if grounding_protocol == "stopcube_cube_last_frame_v1":
        messages[0]["content"] += (
            " For StopCube, hints during remain static and press the button identify the moving cube "
            "in the LAST current image, not the button or stop region. During preparation hints identify "
            "the button. Coordinate changes alone do not indicate a subtask change."
        )
    if output is not None:
        messages.append({"role": "assistant", "content": json.dumps(output, ensure_ascii=False)})
    return messages

REFERENCE_CAUSAL_V5_INSTRUCTION = ' Also return memory as a complete compact list of observed facts. During reference, output observe without hints until motion or contact makes the action and target identifiable. A previous prediction is not evidence. Confirm route segments only after reaching their endpoints; retain repeated directions as separate segments. For placements, do not give a destination hint before the destination is visually established. Keep reference evidence separate from confirmed execution progress. For unmask tasks use unmask, mask, move, movedone as observed states; initial hints identify visible cubes, covered hints identify their containers, and moving states omit hints. Replace initial reveal coordinates with the latest confirmed container binding once covered. Retain identity while moving and update its location only after settling. At execution use the latest binding, not the original reveal location. For unmask tasks observe the initial reveal image once and record its identities in memory, but do not select that initial image as a keyframe. Subsequent windows use the recorded facts and later container evidence. Other execution task and hint meanings stay unchanged.'
