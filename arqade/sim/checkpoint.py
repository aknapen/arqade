'''
    Checkpointing a simulation point's progress, so a run that is cut short
    (e.g. by a SLURM time limit) keeps its partial results and can be resumed.

    A point's shots are split into numbered tasks. A checkpoint records which
    tasks have finished and the sum of their statistics, along with the
    settings they were produced under, so a resumed run only adds to results
    that came from the same settings.
'''

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from arqade.errors import ArqadeError

class CheckpointMismatch(ArqadeError):
    '''
        Raised when a checkpoint was written under different settings from the
        run trying to resume it.
    '''

@dataclass(frozen=True)
class Progress:
    '''
        The finished tasks of a simulation point and their summed statistics.
        Immutable, so the progress a checkpoint saves is always a consistent
        snapshot, even if the run is interrupted while recording a task.

        Attributes:
            completed (frozenset[int]): indices of the finished tasks
            stats (dict): the finished tasks' statistics, summed. Values are
                JSON-serializable and combine as follows:
                - numbers are summed, except under a key starting with "min_"
                  or "max_", which keeps the smaller or larger;
                - lists are combined elementwise, and must have equal lengths;
                - dicts (e.g. sparse histograms, with string keys) are
                  combined key by key, keeping keys only one of them has;
                - None combines with anything as the other value.
    '''
    completed: frozenset = frozenset()
    stats: dict = field(default_factory=dict)

    def add(self, tasks, stats: dict):
        '''
            Parameters:
                tasks (int | Iterable[int]): the task, or tasks, that finished.
                    Statistics gathered over several tasks at once (e.g. a
                    batch) are added together with all of them, so a
                    checkpoint never holds part of them.
                stats (dict): the tasks' statistics

            Returns:
                Progress: this progress with the tasks finished
        '''
        tasks = {tasks} if isinstance(tasks, int) else set(tasks)
        summed = dict(self.stats)
        for key, value in stats.items():
            summed[key] = _add(summed[key], value, key) if key in summed else value
        return Progress(self.completed | tasks, summed)

def _add(a, b, key: str = ""):
    '''
        Combines two values of the statistic named `key` (see `Progress.stats`).
    '''
    if a is None or b is None:
        return b if a is None else a
    if isinstance(a, dict):
        return {k: _add(a[k], b[k], k) if k in a and k in b else a.get(k, b.get(k))
                for k in a.keys() | b.keys()}
    if isinstance(a, list):
        if len(a) != len(b):
            raise ValueError(f"cannot add statistics of lengths {len(a)} and {len(b)}")
        return [_add(x, y) for x, y in zip(a, b)]
    if key.startswith("min_"):
        return min(a, b)
    if key.startswith("max_"):
        return max(a, b)
    return a + b

def _write_json_atomically(path: Path, data: dict, indent=None):
    # Write to a temporary file and rename it into place, so an interruption
    # mid-write can never leave a truncated file behind
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=indent)
    os.replace(tmp, path)

class Checkpoint:
    '''
        The checkpoint file of one simulation point.

        Parameters:
            path (Path): where the checkpoint is kept
            settings (dict): everything that determines the point's results
                (JSON-serializable); a checkpoint only resumes a run with
                identical settings
    '''
    def __init__(self, path: Path, settings: dict):
        self.path = Path(path)
        # Round-trip through JSON so the comparison with a loaded checkpoint
        # isn't thrown off by tuples vs lists and the like
        self.settings = json.loads(json.dumps(settings))

    def load(self):
        '''
            Returns:
                Progress: the saved progress, or no progress if there is no
                    checkpoint

            Raises:
                CheckpointMismatch: if the checkpoint was saved under different
                    settings
        '''
        if not self.path.exists():
            return Progress()

        with open(self.path, "r") as f:
            saved = json.load(f)

        if saved["settings"] != self.settings:
            differences = ", ".join(
                f"{key} {saved['settings'].get(key)} (checkpoint) vs {self.settings.get(key)} (this run)"
                for key in sorted(set(saved["settings"]) | set(self.settings))
                if saved["settings"].get(key) != self.settings.get(key)
            )
            raise CheckpointMismatch(
                f"checkpoint {self.path} was saved with different settings: {differences}. "
                f"Delete it, use a different sim ID, or pass --no_resume to start over."
            )
        return Progress(frozenset(saved["completed_tasks"]), saved["stats"])

    def save(self, progress: Progress):
        _write_json_atomically(self.path, {
            "settings": self.settings,
            "completed_tasks": sorted(progress.completed),
            "stats": progress.stats,
        })

    def remove(self):
        self.path.unlink(missing_ok=True)

def results_match(path: Path, settings: dict):
    '''
        Whether a finished point's results file exists and was produced under
        `settings` (recorded in its "settings" entry), so the point need not
        be run again.
    '''
    path = Path(path)
    if not path.exists():
        return False
    with open(path, "r") as f:
        results = json.load(f)
    return results.get("settings") == json.loads(json.dumps(settings))

def write_results(path: Path, results: dict, settings: dict, indent=None):
    '''
        Writes a finished point's results, recording the settings they were
        produced under.
    '''
    _write_json_atomically(Path(path), {**results, "settings": settings}, indent=indent)
