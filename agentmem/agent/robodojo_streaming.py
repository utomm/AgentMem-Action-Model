"""Shared causal windows, symbolic memory and visual inputs for RoboDojo memory."""

import numpy as np
from PIL import Image

from agentmem.agent.streaming import SubtaskRecorder, make_messages


SORTING_CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
SYSTEM = (
    'Observe the continuous robot task using current images and retained history. '
    'Infer whether the demonstration is still in progress; no external phase signal is supplied. '
    'For sorting, watch until all five demonstrated placements are observed, then execute the observed order. '
    'For the conveyor, remember the first object, then pick the matching object after the reference leaves the display region. '
    'Return only JSON with task, memory, and keyframe_positions. Do not provide coordinate hints. '
    'memory is the complete compact list of observed facts to retain for the next decision. '
    'Never infer completion from a command or expose unseen demonstration order. '
    'Keep demonstration order separate from confirmed execution progress. '
    'The task suffix operation K identifies the current operation. For sorting, handoff keeps the same '
    'operation number; only final placement advances it. '
    'keyframe_positions contains 1-based positions in CURRENT images worth retaining. Never index past images. '
    'Do not output timestamps or explanations.'
)


def sorting_observation(views):
    """Decode legacy three-view artifacts; current RoboDojo VLM uses head only.

    Args:
        views: Camera-name map of RGB uint8 arrays [H,W,3].

    Returns:
        RGB uint8 array [H,3W,3], ordered head, left wrist, right wrist.
    """
    images = [np.asarray(views[camera]) for camera in SORTING_CAMERAS]
    if any(image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 for image in images):
        raise ValueError('Sorting views must be RGB uint8 arrays')
    if any(image.shape != images[0].shape for image in images):
        raise ValueError('Sorting views must have matching dimensions')
    return np.concatenate(images, axis=1)


def memory_facts(state):
    """Render only fields present in the current causal oracle/annotation state.

    Args:
        state: Current symbolic state, with optional reference/completion fields.

    Returns:
        Compact factual strings shared by supervised targets and oracle formatting.
    """
    facts = []
    for field, label in [('reference_order', 'Demonstration order'),
                         ('completed_prefix', 'Completed placements')]:
        if field in state and state[field]:
            facts.append(f"{label}: " + ' -> '.join(state[field]))
    for field, label in [('reference_object', 'Reference object'),
                         ('current_object', 'Current target'), ('handoff_state', 'Execution stage')]:
        if field in state and state[field] is not None:
            facts.append(f'{label}: {state[field]}')
    return facts


class RoboDojoStream:
    """Build identical prediction windows from supervised or predicted past decisions."""

    def __init__(self, goal, task, max_past=24, subtask_style='legacy'):
        self.goal = goal
        self.task = task
        self.max_past = max_past
        self.system = SYSTEM
        if task == 'swap_T' and subtask_style == 'compact_v3_swap_t_hint':
            self.system = SYSTEM.replace('Do not provide coordinate hints.',
                "For swap_T placement, include the opposite T-block's initial XY and stem direction in task; keep these fixed throughout the episode.")
        elif task == 'swap_T' and subtask_style in ('compact_v3_swap_t_structured', 'compact_v3_fixed_slots', 'compact_v4_sorting_arms', 'compact_v5_countdown'):
            self.system = SYSTEM.replace('task, memory, and keyframe_positions. Do not provide coordinate hints.',
                'task, optional hints, memory, and keyframe_positions. Keep task as action text. '
                'For swap_T placement, hints contain point_2d [x,y] in 0..1000, direction_2d '
                '[dx,dy] normalized to length 100, and label place_target. '
                "Use the opposite T-block's initial center and stem direction, fixed throughout the episode.")
        if task in ('cover_blocks', 'swap_blocks') and subtask_style in ('compact_v3_fixed_slots', 'compact_v4_sorting_arms', 'compact_v5_countdown'):
            self.system = SYSTEM.replace('task, memory, and keyframe_positions. Do not provide coordinate hints.',
                'task, hints, memory, and keyframe_positions. Keep task as action text. '
                'Put fixed head-image slot coordinates in hints with point_2d and label. '
                'Use grasp_target for source slots, place_target for destination slots, '
                'and move_target for the button. Keep each slot coordinate constant across stages.')
        self.recorder = SubtaskRecorder(symbolic=True)
        self.past = []
        self.past_phases = []
        self.previous = -1
        self.current = []

    def messages(self, endpoint, output=None):
        """Prepare a prediction without injecting current ground-truth memory or phase.

        Args:
            endpoint: Last currently available observation index.
            output: Optional supervised JSON target; absent during online inference.

        Returns:
            Chat messages and ordered past-then-current observation indices.
        """
        if endpoint <= self.previous:
            raise ValueError('A new window must advance the observation index')
        self.current = np.linspace(self.previous + 1, endpoint,
                                   min(8, endpoint - self.previous), dtype=int).tolist()
        messages = make_messages(self.goal, 'stream', self.recorder.snapshot(),
                                 self.past_phases, len(self.current), output)
        messages[0]['content'] = self.system
        return messages, self.past + self.current

    def commit(self, output):
        """Commit a completed prediction and retain only selected current frames.

        Args:
            output: Parsed JSON task, memory and current-image keyframe positions.

        Returns:
            None. State advances only after the current prediction is available.
        """
        selected = output['keyframe_positions']
        if len(set(selected)) != len(selected) or any(not 1 <= position <= len(self.current) for position in selected):
            raise ValueError('Keyframe positions must uniquely index current images')
        phase = 'reference' if output['task'].startswith(('Watch the demonstration.', 'Remember the first object')) else 'execution'
        self.recorder.update(phase, output)
        for position in sorted(selected):
            self.past.append(self.current[position - 1])
            self.past_phases.append(phase)
        if len(self.past) > self.max_past:
            self.past = self.past[:1] + self.past[-(self.max_past - 1):]
            self.past_phases = self.past_phases[:1] + self.past_phases[-(self.max_past - 1):]
        self.previous = self.current[-1]

    def runtime_input(self, endpoint, read_views):
        """Build online messages and head-camera images matching training.

        Args:
            endpoint: Last available observation index.
            read_views: Callable returning synchronized RGB camera arrays for an index.

        Returns:
            Messages and PIL RGB images in the model's expected placeholder order.
        """
        messages, frames = self.messages(endpoint)
        images = []
        for frame in frames:
            views = read_views(frame)
            pixels = views['cam_head']
            images.append(Image.fromarray(pixels).convert('RGB').resize((320, 240), Image.Resampling.BILINEAR))
        return messages, images
