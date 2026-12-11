'''
    Running a simulation point's shots as tasks over worker processes, with
    periodic checkpoints, and laying out the results on disk.
'''

import math
import signal
import time
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from arqade.errors import ArqadeError

# A point's shots are split into about this many tasks, so they spread over
# the workers and finished work is checkpointed in small pieces
TARGET_NUM_TASKS = 1024
# ...but no task is larger than this, so that no single task takes too long,
# and so that a GPU engine batch (65,536 shots) is sampled by 32 workers
MAX_TASK_SHOTS = 2048

class Interrupted(ArqadeError):
    '''
        Raised when a run is stopped by SIGTERM (e.g. at a SLURM time limit)
        or Ctrl-C, after its progress has been checkpointed.
    '''

def split_tasks(num_shots: int):
    '''
        Splits a point's shots into tasks: `TARGET_NUM_TASKS` equal tasks of
        at most `MAX_TASK_SHOTS` shots, with the last task taking the
        remainder. The split depends only on `num_shots`, never on the number
        of workers, so a checkpoint can be resumed with any number of workers.

        Returns:
            list[int]: shots per task
    '''
    task_shots = min(max(math.ceil(num_shots / TARGET_NUM_TASKS), 1), MAX_TASK_SHOTS)
    num_tasks = num_shots // task_shots
    tasks = [task_shots] * num_tasks
    if num_shots % task_shots:
        tasks.append(num_shots % task_shots)
    return tasks

def chunk_sizes(num_shots: int, chunk_shots: int):
    '''
        Sizes of the chunks `num_shots` shots are sampled in, so that sampling
        many shots at a time doesn't hold them all in memory at once.
    '''
    for start in range(0, num_shots, chunk_shots):
        yield min(chunk_shots, num_shots - start)

def task_seed(seed: int | None, *keys: int):
    '''
        A seed for one task, derived from the run's base seed and keys that
        identify the task (e.g. the instance, error rate, sim ID and task
        index), so every task gets independent but reproducible shots no matter
        which worker runs it or whether the run was resumed.

        Returns:
            int | None: the seed, or None (a random seed) if `seed` is None
    '''
    if seed is None:
        return None
    return int(np.random.SeedSequence([seed, *keys]).generate_state(1, dtype=np.uint64)[0])

def error_rate_key(error_rate: float):
    '''
        An integer identifying an error rate, for use as a seed key.
    '''
    return int(round(error_rate * 1e12))

class _IndexedTask:
    '''
        Wraps a task function so a worker's result comes back tagged with the
        index of the task it belongs to (results arrive in completion order).
    '''
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, indexed_args):
        index, args = indexed_args
        return index, self.fn(args)

def _init_worker(initializer, initargs):
    # Workers die on SIGTERM as usual; only the main process turns it into a
    # checkpoint. They inherit its handler when forked, so it is reset here.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if initializer is not None:
        initializer(*initargs)

@contextmanager
def _sigterm_interrupts():
    def handler(signum, frame):
        raise Interrupted("received SIGTERM")

    previous = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)

def _collect(results, num_tasks: int, progress, save, checkpoint_interval_s: float, stop=None):
    '''
        Adds tasks' statistics to the progress as `results` yields them,
        saving periodically, and saving and stopping on SIGTERM or Ctrl-C.

        Parameters:
            results (Iterable[tuple[int | list[int], dict]]): (task index,
                statistics) pairs, or (task indices, their summed statistics)
                for statistics gathered over several tasks at once
            num_tasks (int): number of tasks in the point, for progress messages
            stop (Callable[[dict], bool] | None): see `run_tasks`

        Returns:
            Progress: the progress once `results` is exhausted, or once `stop`
                says the point has run enough

        Raises:
            Interrupted: on SIGTERM or Ctrl-C, after saving the progress made
    '''
    last_save = time.monotonic()
    with _sigterm_interrupts():
        try:
            for index, stats in results:
                progress = progress.add(index, stats)
                if stop is not None and stop(progress.stats):
                    break
                if time.monotonic() - last_save >= checkpoint_interval_s:
                    save(progress)
                    last_save = time.monotonic()
                    print(f"[checkpoint] {len(progress.completed)}/{num_tasks} tasks done",
                          flush=True)
        except (Interrupted, KeyboardInterrupt):
            save(progress)
            raise Interrupted(f"stopped with {len(progress.completed)}/{num_tasks} "
                              f"tasks done; progress saved, rerun to resume")
    return progress

def make_pool(num_workers: int, initializer=None, initargs=(), start_method: str = "fork"):
    '''
        A pool of worker processes that leave SIGTERM to the main process
        (which checkpoints on it), running `initializer(*initargs)` once each.

        Parameters:
            start_method (str): how workers are started. It is always given
                explicitly, because importing CUDA-Q QEC changes Python's
                default (to "forkserver"). "fork" is fastest. Use "spawn" when
                the main process holds GPU state that workers must not inherit.
    '''
    return get_context(start_method).Pool(num_workers, _init_worker, (initializer, initargs))

def run_tasks(fn, task_args: list, num_workers: int, progress, save,
              checkpoint_interval_s: float, initializer=None, initargs=(), stop=None):
    '''
        Runs the tasks of a simulation point that haven't finished yet, in a
        pool of worker processes, saving progress periodically and when
        interrupted.

        Parameters:
            fn (Callable): runs one task given its arguments and returns its
                statistics (a dict of additive numbers)
            task_args (list): the arguments of every task, indexed by task
            num_workers (int): number of worker processes
            progress (Progress): the progress so far (e.g. from a checkpoint);
                tasks it lists as completed are not run again
            save (Callable[[Progress], None]): saves progress (e.g.
                `Checkpoint.save`)
            checkpoint_interval_s (float): seconds between saves
            initializer (Callable | None): run once in each worker process,
                e.g. to build its decoder
            initargs (tuple): arguments to `initializer`
            stop (Callable[[dict], bool] | None): given the summed statistics
                so far, whether the point has run enough (e.g. seen enough
                errors); checked as each task finishes. Tasks still running
                when it says so are discarded.

        Returns:
            Progress: the progress with every task finished

        Raises:
            Interrupted: on SIGTERM or Ctrl-C, after saving the progress made
    '''
    pending = [(i, args) for i, args in enumerate(task_args) if i not in progress.completed]
    if not pending or (stop is not None and stop(progress.stats)):
        return progress

    # Leaving the pool terminates it, so stopping early discards the tasks in flight
    with make_pool(num_workers, initializer, initargs) as pool:
        return _collect(pool.imap_unordered(_IndexedTask(fn), pending), len(task_args),
                        progress, save, checkpoint_interval_s, stop)

def run_batches(process_batches, task_args: list, task_shots: list[int], batch_shots: int,
                progress, save, checkpoint_interval_s: float, stop=None):
    '''
        Runs the unfinished tasks of a simulation point in the main process,
        a batch of consecutive tasks at a time (e.g. so a GPU sees many shots
        at once), saving progress periodically and when interrupted.

        Parameters:
            process_batches (Callable): runs batches, given a list of batches,
                each a list of (task index, task arguments) pairs, and yields
                (task index, statistics) pairs as tasks finish, or (task
                indices, summed statistics) pairs for statistics gathered over
                several tasks at once. Taking every batch at once lets it start
                on the next batch before the current one is finished.
            task_args (list): the arguments of every task, indexed by task
            task_shots (list[int]): the number of shots of every task
            batch_shots (int): batches hold as many tasks as fit in this many
                shots (and at least one)
            progress (Progress): the progress so far; tasks it lists as
                completed are not run again
            save, checkpoint_interval_s, stop: as for `run_tasks`

        Returns:
            Progress: the progress with every task finished

        Raises:
            Interrupted: on SIGTERM or Ctrl-C, after saving the progress made
    '''
    if stop is not None and stop(progress.stats):
        return progress
    batches, batch, shots = [], [], 0
    for i, args in enumerate(task_args):
        if i in progress.completed:
            continue
        if batch and shots + task_shots[i] > batch_shots:
            batches.append(batch)
            batch, shots = [], 0
        batch.append((i, args))
        shots += task_shots[i]
    if batch:
        batches.append(batch)

    return _collect(process_batches(batches), len(task_args), progress, save,
                    checkpoint_interval_s, stop)

def overlap_batches(batches: list, start, finish):
    '''
        Runs batches in two overlapping steps: the next batch's first step
        (e.g. sampling in worker processes) runs while this process does the
        current batch's second step (e.g. decoding on a GPU).

        Parameters:
            batches (list): the batches
            start (Callable): starts a batch's first step, returning an
                `AsyncResult` (e.g. from `Pool.map_async`)
            finish (Callable): given a batch, its first step's result and how
                long it was waited for, does its second step

        Yields:
            what `finish` returns for each batch, in order
    '''
    pending = start(batches[0]) if batches else None
    for i, batch in enumerate(batches):
        waited = time.perf_counter()
        result = pending.get()
        waited = time.perf_counter() - waited
        # Start the next batch before finishing this one. Work this process
        # gives the workers meanwhile queues behind it; they stay busy either way.
        if i + 1 < len(batches):
            pending = start(batches[i + 1])
        yield finish(batch, result, waited)

def results_dir(config, instance, error_rate: float, *parts: str):
    '''
        The directory holding one (instance, error rate) point's results,
        `<output_dir>/<code_name>/<parts...>/[[n,k,d]]/e=<error_rate>/`,
        created if it doesn't exist.

        Parameters:
            config (SimConfig): the run's settings
            instance (registry.Instance): the code instance
            error_rate (float): the physical error rate
            parts (str): the experiment's own subdirectories, e.g. the decoder,
                predecoder and noise model
    '''
    directory = Path(config.output_dir, config.code_name, *parts, str(instance),
                     f"e={error_rate:.4f}")
    directory.mkdir(parents=True, exist_ok=True)
    return directory

def checkpoint_path(config, instance, error_rate: float, *parts: str, name: str):
    '''
        Where a point's checkpoint is kept: the same layout as `results_dir`,
        under `<output_dir>/checkpoints/`. It is kept out of the results
        directory because the graph scripts read every file there.
    '''
    return _side_path("checkpoints", config, instance, error_rate, *parts, name=name)

def detail_path(config, instance, error_rate: float, *parts: str, name: str):
    '''
        Where a point's detailed statistics (e.g. arrays too large for its
        results file) are kept: the same layout as `results_dir`, under
        `<output_dir>/predecoder_detail/`, out of the results directory for
        the same reason as `checkpoint_path`.
    '''
    return _side_path("predecoder_detail", config, instance, error_rate, *parts, name=name)

def _side_path(tree: str, config, instance, error_rate: float, *parts: str, name: str):
    return Path(config.output_dir, tree, config.code_name, *parts, str(instance),
                f"e={error_rate:.4f}", name)
