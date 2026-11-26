"""Frozen streaming output validators."""

import json

def validate_output(text, image_count, symbolic):
    output = json.loads(text)
    if not isinstance(output['task'], str) or not output['task'].strip():
        raise ValueError('Empty task')
    positions = output['keyframe_positions']
    if not isinstance(positions, list) or any(type(i) is not int or not 1 <= i <= image_count for i in positions):
        raise ValueError('Invalid keyframe positions')
    if len(positions) != len(set(positions)):
        raise ValueError('Duplicate keyframe positions')
    if symbolic:
        memory = output['memory']
        if not isinstance(memory, list) or any(not isinstance(f, str) or not f.strip() for f in memory):
            raise ValueError('Invalid memory')
    hints = output.get('hints', [])
    if not isinstance(hints, list) or len(hints) > 2:
        raise ValueError('Invalid hints')
    for hint in hints:
        point = hint['point_2d']
        if hint['label'] not in ('grasp_target', 'place_target', 'move_target'):
            raise ValueError('Invalid hint label')
        if not isinstance(point, list) or len(point) != 2 or any(type(v) is not int or not 0 <= v <= 1000 for v in point):
            raise ValueError('Invalid point')
        if 'direction_2d' in hint:
            direction = hint['direction_2d']
            if not isinstance(direction, list) or len(direction) != 2 or any(type(v) is not int or abs(v) > 100 for v in direction):
                raise ValueError('Invalid direction')
    return output


def parse_response(text, image_count, output_format="official"):
    """Validate official or steering JSON output without repairing predictions."""
    try:
        value = json.loads(text)
        subtask = value["task" if output_format == "steering_json" else "current_subtask"]
        if output_format == "steering_json":
            hints = value.get("hints", [])
            if not isinstance(hints, list) or len(hints) > 2:
                raise ValueError("invalid hints")
            for hint in hints:
                point = hint["point_2d"]
                if hint["label"] not in ("grasp_target", "move_target", "place_target"):
                    raise ValueError("invalid hint label")
                if (
                    not isinstance(point, list)
                    or len(point) != 2
                    or any(type(x) is not int or not 0 <= x <= 1000 for x in point)
                ):
                    raise ValueError("invalid hint point")
        positions = value["keyframe_positions"]
        if not isinstance(subtask, str) or not subtask.strip():
            raise ValueError("empty/non-string subtask")
        if not isinstance(positions, list) or any(type(i) is not int or not 1 <= i <= image_count for i in positions):
            raise ValueError("invalid keyframe positions")
        return value, None
    except (ValueError, KeyError, TypeError) as error:
        return None, str(error)

