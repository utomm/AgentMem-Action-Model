"""Resume episode evaluations while isolating per-launch runtime artifacts."""

import fcntl
import json
import os
import time
import uuid
from pathlib import Path


def read_results(path, repair=False):
    """Read committed JSONL rows; optionally archive an interrupted final write.

    Args:
        path: Per-rank episode result file.
        repair: Truncate only a final line without its commit newline.

    Returns:
        Complete episode dictionaries in their original order.
    """
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    end = data.rfind(b'\n') + 1
    if end != len(data) and repair:
        path.with_name(path.name + '.partial.' + uuid.uuid4().hex).write_bytes(data[end:])
        with path.open('r+b') as stream:
            stream.truncate(end)
            stream.flush()
            os.fsync(stream.fileno())
    return [json.loads(line) for line in data[:end].splitlines() if line.strip()]


class EvaluationSession:
    """Hold a process lease and allocate a unique runtime directory per attempt."""

    def __init__(self, output):
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = None
        inherited = os.environ.get('RMBENCH_EVAL_ATTEMPT')
        if inherited:
            self.attempt = Path(inherited)
            if self.attempt.parent != self.output / 'attempts' or not self.attempt.is_dir():
                raise ValueError('Inherited evaluation attempt belongs to a different output')
            return
        self.lock = (self.output / 'evaluation.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError(f'Another evaluation is active in {self.output}') from None
        self.attempt = self.output / 'attempts' / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:12])
        self.attempt.mkdir(parents=True)
        os.environ['RMBENCH_EVAL_ATTEMPT'] = str(self.attempt)
        (self.attempt / 'launch.json').write_text(json.dumps(dict(pid=os.getpid(), host=os.uname().nodename, started_at=time.time())) + '\n')

    def close(self):
        if self.lock is not None:
            os.environ.pop('RMBENCH_EVAL_ATTEMPT', None)
            fcntl.flock(self.lock, fcntl.LOCK_UN)
            self.lock.close()
