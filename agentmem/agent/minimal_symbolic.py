"""Shared minimal visual evidence and symbolic memory for RMBench and RoboDojo."""

from PIL import Image

from agentmem.agent.streaming import SYSTEM as BASE_SYSTEM, SubtaskRecorder, make_messages


SYSTEM = (
    'Observe the continuous robot task using current images, retained keyframes and decision memory. '
    'Return only JSON with task, optional hints, memory and keyframe_positions. '
    'Use the task and hints contract learned for this benchmark; do not add operation-number suffixes. '
    'memory is a complete compact list of factual strings, replacing the previous facts snapshot. '
    'Preserve initial identities, colors, target counts and stationary anchors when relevant. '
    'Update progress only from visible evidence, not from a command or the intended next action. '
    'Never expose unseen demonstration order, hidden trial answers or future outcomes. '
    'Keep observed demonstration order separate from execution progress. '
    'For uncertain observations retain confirmed facts and use unknown instead of guessing. '
    'Hints use point_2d [x,y] and label; T placement also uses direction_2d [dx,dy]. '
    'Points are integer coordinates in 0..1000; T directions have length approximately 100. '
    'Keep initial grounding fixed; do not continuously track moving object coordinates in memory. '
    'keyframe_positions contains 1-based positions in CURRENT images, never past-image indices. '
    'Retain the initial frame. Select evidence for subtask transitions, completed count cycles, '
    'demonstrated placements and newly settled layouts. All previously selected keyframes remain '
    'available alongside the current window, except step-near duplicates merged by the frame bank. '
    'Do not select redundant motion frames. '
    'For counting, report remaining presses and confirm completion only after a press-and-release cycle. '
    'Do not output timestamps or explanations.'
)


FACT_TASKS = {
    'rmbench': frozenset({'cover_blocks', 'swap_blocks', 'swap_T', 'place_block_mat'}),
    'robodojo': frozenset({'cover_blocks', 'swap_T', 'imitate_sorting_sequence', 'match_and_pick_from_conveyor'}),
}


def current_frame_indices(endpoint, previous):
    """Return up to eight observed frame indices, stride three, ending at endpoint."""
    if endpoint <= previous:
        raise ValueError('Observation endpoints must increase')
    return list(range(endpoint, max(previous, endpoint - 24), -3))[::-1]


class MinimalSymbolicStream:
    """Use identical causal image windows and memory updates in training and inference.

    Args:
        goal: Overall instruction.
        benchmark: rmbench or robodojo.
        task: Benchmark task name.
    """

    def __init__(self, goal, benchmark, task):
        self.goal, self.benchmark, self.task = goal, benchmark, task
        self.recorder = SubtaskRecorder(symbolic=task in FACT_TASKS[benchmark])
        self.past, self.current = [], []
        self.previous = -1

    def messages(self, endpoint, output=None):
        """Build a prompt from prior predictions and observations up to endpoint.

        Args:
            endpoint: Last available observation index.
            output: Optional teacher-forced response; absent online.

        Returns:
            Messages and ordered historical/current frame indices.
        """
        self.current = current_frame_indices(endpoint, self.previous)
        messages = make_messages(self.goal, 'stream', self.recorder.snapshot(),
                                 ['stream']*len(self.past), len(self.current), output)
        messages[0]['content'] = SYSTEM if self.recorder.symbolic else (
            BASE_SYSTEM + ' T placement hints also include direction_2d [dx,dy] with length approximately 100. '
            'Retain the initial frame and select observed subtask transitions and settled layouts. '
            'Do not output memory for this task.'
        )
        return messages, self.past + self.current

    def commit(self, output):
        """Persist model facts and selected evidence without simulator state.

        Args:
            output: Parsed task, optional hints, memory and keyframe_positions.

        Returns:
            None; retains every selected frame for subsequent prediction windows.
        """
        positions = output['keyframe_positions']
        if len(positions) != len(set(positions)) or any(not 1 <= p <= len(self.current) for p in positions):
            raise ValueError('Keyframes must uniquely index current observations')
        selected = [self.current[p-1] for p in sorted(positions)]
        if self.previous < 0 and 0 not in selected:
            selected.insert(0,0)
        self.past.extend(selected)
        groups = []
        for frame in sorted(set(self.past)):
            if not groups or frame-groups[-1][-1]>8:
                groups.append([frame])
            else:
                groups[-1].append(frame)
        self.past = [0 if group[0]==0 else group[len(group)//2] for group in groups]
        self.recorder.update('stream',output)
        self.previous = self.current[-1]

    def runtime_input(self, endpoint, read_views):
        """Return prompts and head-only RGB images resized to [240,320,3].

        Args:
            endpoint: Last available observation index.
            read_views: Callable returning camera-name RGB arrays for an index.

        Returns:
            Messages and PIL images matching the training input ordering.
        """
        messages,frames = self.messages(endpoint)
        images = [Image.fromarray(read_views(t)['cam_head']).convert('RGB').resize((320,240),Image.Resampling.BILINEAR)
                  for t in frames]
        return messages,images
