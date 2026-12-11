'''
    Profiles the engines of the logical error rate (LER) experiments
    (`arqade.sim.ler`) on one machine: how fast each component runs on the
    CPU and on the GPU, where a whole simulation's time goes, and how much of
    the CPU and GPU it keeps busy.

    For each (instance, error rate) point it measures:

    1. Sampling: stim's throughput on one core and over the worker pool.
    2. The predecoder (hardware Arqade): the CPU predecoder the CPU engine
       runs (one core, and the worker pool), the batched predecoder on the
       CPU through NumPy/BLAS, and the GPU predecoder, Tier A
       (`BatchedPredecoder` on CuPy) and Tier B (`GraphedPredecoder`, a CUDA
       graph), at several batch sizes. The GPU's time is split into
       host-to-device copies, the predecode itself, and device-to-host copies.
    3. The global decoders, on the shots with detection events: PyMatching,
       BP-OSD (stimbposd) and Relay-BP (relay-bp) on the CPU (one core, and
       the worker pool), and BP-OSD and Relay-BP from CUDA-Q QEC on the GPU.
    4. Whole simulations, through the real engines: the CPU engine (`sim` in
       a worker pool) and the GPU engine (`GpuEngine`), with thin timers
       around the GPU predecoder and the CUDA-Q decoders. Each gives a
       steady-state throughput and a breakdown of its wall time into
       sampling, host<->GPU copies, predecoding and decoding.

    Every measurement records the resources it used (`resources.ResourceMonitor`):
    each core's busy time, the CPU time of the main process and of the
    workers, and the GPU's utilization.

    Results go to `<output_dir>/<code>/<noise>/[[n,k,d]]/e=<p>/profile_<sim_id>.json`.
'''

import gc
import math
import os
import signal
import sys
import time
import traceback
import faulthandler
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from arqade.errors import ArqadeError
from arqade.sim.checkpoint import write_results
from arqade.sim.cli import make_parser, parse_config
from arqade.sim.decoders import DECODERS, build_decoder, cudaq_decoder_config, dem_matrices
from arqade.sim.instance import CodeInstance
from arqade.sim.ler import GpuEngine, init_worker, predecode_chunk, sim
from arqade.sim.noise import apply_noise
from arqade.sim.runner import MAX_TASK_SHOTS, make_pool, results_dir, task_seed
from arqade.sim.sampling import TaskArgs, sample_task

from resources import (GpuSampler, ResourceMonitor, describe_machine, fastest_core,
                       usable_cores)

DEFAULT_SAMPLE_SHOTS = 2 ** 18
DEFAULT_BATCH_SIZES = (4096, 16384, 65536, 262144)
# The GPU decoders and the decoders CUDA-Q QEC provides for them
GPU_DECODERS = ("bposd", "relaybp5")
SECTIONS = ("sampling", "predecoder", "decoders", "pipelines")
DEFAULT_SEED = 2026
NUMPY_BATCH_SHOTS = 4096 # batch of the batched predecoder on the CPU (NumPy/BLAS)

# Shared with forked pool workers: set before a pool is made, so workers read
# the sampled shots without copying them through a pipe
_shared = {}

def log(message: str):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)

def sync_gpu():
    import cupy
    cupy.cuda.Device().synchronize()

def free_gpu():
    gc.collect()
    try:
        import cupy
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
    except ImportError:
        pass

@contextmanager
def pinned(core: int):
    '''
        Runs the calling thread on one core, e.g. a single-threaded
        measurement on the fastest core of a heterogeneous CPU. Pools must
        not be made inside, since their workers would inherit the pinning.
    '''
    previous = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {core})
    try:
        yield
    finally:
        os.sched_setaffinity(0, previous)

# ---------------------------------------------------------------------------
# Pool workers

def _init_shared_worker(kind: str, *args):
    if kind == "predecoder":
        _shared["inst"], _shared["l1"] = args
    elif kind == "decoder":
        _shared["decoder"] = build_decoder(*args)

def _worker_pid(delay: float):
    time.sleep(delay)
    return os.getpid()

def _predecode_range(bounds):
    start, end = bounds
    complex_mask, _, _, _ = predecode_chunk(_shared["l1"], _shared["inst"],
                                            _shared["dets"][start:end],
                                            _shared["obs"][start:end], False)
    return end - start, int(complex_mask.sum())

def _decode_range(bounds):
    start, end = bounds
    _shared["decoder"].decode_batch(_shared["nontrivial"][start:end])
    return end - start

def wait_for_workers(pool, num_workers: int, timeout_s: float = 600):
    '''
        Waits until every worker of a pool has started (and run its
        initializer, e.g. built its decoder), so that start-up is not timed.
    '''
    seen, start = set(), time.monotonic()
    while len(seen) < num_workers and time.monotonic() - start < timeout_s:
        seen.update(pool.map(_worker_pid, [0.05] * (2 * num_workers), chunksize=1))

def pool_pids(pool):
    return [p.pid for p in pool._pool]

def ranges(total: int, chunk: int, available: int):
    '''
        `total` items in (start, end) chunks of at most `chunk`, cycling over
        `available` items.
    '''
    out, done = [], 0
    while done < total:
        start = done % available
        end = min(start + chunk, available, start + total - done)
        out.append((start, end))
        done += end - start
    return out

def timed_loop(step, budget_s: float, first_size: int, max_size: int, min_calls: int = 1):
    '''
        Calls `step(offset, size)` (which returns the items it processed)
        until `budget_s` has passed, doubling `size` while a call takes under
        a twentieth of the budget.

        Returns:
            tuple[int, float]: items processed and seconds taken
    '''
    size, done, calls = first_size, 0, 0
    start = time.perf_counter()
    while True:
        t = time.perf_counter()
        done += step(done, size)
        calls += 1
        dt = time.perf_counter() - t
        if time.perf_counter() - start >= budget_s and calls >= min_calls:
            break
        if dt < budget_s / 20 and size < max_size:
            size *= 2
    return done, time.perf_counter() - start

# ---------------------------------------------------------------------------
# Sampling

def profile_sampling(dem, num_shots: int, num_workers: int, seed: int, core: int, gpu):
    '''
        Samples the point's shots over the worker pool, timing it, and times
        sampling on one core.

        Returns:
            tuple[np.ndarray, np.ndarray, dict]: detectors, observable flips,
                and the measurements
    '''
    one_core_shots = min(num_shots, 65536)
    with pinned(core):
        start = time.perf_counter()
        sample_task(dem, TaskArgs(0, one_core_shots, seed))
        one_core_s = time.perf_counter() - start

    task_shots = MAX_TASK_SHOTS
    tasks = [TaskArgs(i * task_shots, min(task_shots, num_shots - i * task_shots),
                      task_seed(seed, i))
             for i in range(math.ceil(num_shots / task_shots))]
    _shared["dem"] = dem
    gc.collect()
    with make_pool(num_workers, _init_shared_worker, ("none",)) as pool:
        wait_for_workers(pool, num_workers)
        with ResourceMonitor(gpu, pool_pids(pool), "sampling: pool") as mon:
            start = time.perf_counter()
            samples = pool.map(_sample_task, tasks, chunksize=1)
            pool_s = time.perf_counter() - start
    dets = np.concatenate([s[0] for s in samples])
    obs = np.concatenate([s[1] for s in samples])
    return dets, obs, {
        "one_core": {"shots": one_core_shots, "seconds": one_core_s,
                     "shots_per_s": one_core_shots / one_core_s},
        "pool": {"shots": num_shots, "seconds": pool_s, "shots_per_s": num_shots / pool_s,
                 "num_workers": num_workers, "resources": mon.summary},
    }

def _sample_task(task):
    dets, obs, _ = sample_task(_shared["dem"], task)
    return dets, obs

# ---------------------------------------------------------------------------
# Predecoders

def profile_cpu_predecoder(inst, dets, obs, num_workers: int, args, core: int, gpu):
    '''
        The CPU engine's hardware Arqade predecoder (`predecode_chunk`, shot
        by shot), on one core and over the worker pool.
    '''
    l1 = inst.load_predecoder("Arqade", hardware=True)
    num_shots = len(dets)
    complex_count = [0]

    def step(offset, size):
        start = offset % num_shots
        end = min(start + size, num_shots)
        mask, _, _, _ = predecode_chunk(l1, inst, dets[start:end], obs[start:end], False)
        complex_count[0] += int(mask.sum())
        return end - start

    with pinned(core):
        with ResourceMonitor(gpu, (), "cpu predecoder: one core") as mon1:
            done, seconds = timed_loop(step, args.single_thread_seconds, 64, 4096)
    one_core = {"shots": done, "seconds": seconds, "shots_per_s": done / seconds,
                "complex_fraction": complex_count[0] / done, "core": core,
                "resources": mon1.summary}

    total = int(min(max(one_core["shots_per_s"] * num_workers * args.pool_seconds,
                        num_workers * 64), 50 * num_shots))
    chunk = max(16, total // (16 * num_workers))
    _shared.update(dets=dets, obs=obs)
    gc.collect()
    with make_pool(num_workers, _init_shared_worker, ("predecoder", inst, l1)) as pool:
        wait_for_workers(pool, num_workers)
        with ResourceMonitor(gpu, pool_pids(pool), "cpu predecoder: pool") as mon:
            start = time.perf_counter()
            results = list(pool.imap_unordered(_predecode_range, ranges(total, chunk, num_shots)))
            seconds = time.perf_counter() - start
    shots = sum(r[0] for r in results)
    return {"one_core": one_core,
            "pool": {"shots": shots, "seconds": seconds, "shots_per_s": shots / seconds,
                     "num_workers": num_workers,
                     "complex_fraction": sum(r[1] for r in results) / shots,
                     "resources": mon.summary}}

def profile_numpy_predecoder(inst, dets, args, gpu):
    '''
        The batched predecoder on the CPU (`BatchedPredecoder` on NumPy): the
        GPU's algorithm with BLAS on every core, separating what batching
        gains from what the GPU gains.
    '''
    from arqade.gpu.batched import BatchedPredecoder

    predecoder = BatchedPredecoder.from_instance(inst, xp=np)
    num_shots = len(dets)

    def step(offset, size):
        start = offset % num_shots
        end = min(start + size, num_shots)
        predecoder.decode_shots(dets[start:end])
        return end - start

    with ResourceMonitor(gpu, (), "numpy batched predecoder") as mon:
        done, seconds = timed_loop(step, args.single_thread_seconds, NUMPY_BATCH_SHOTS,
                                   NUMPY_BATCH_SHOTS)
    return {"shots": done, "seconds": seconds, "shots_per_s": done / seconds,
            "batch_shots": NUMPY_BATCH_SHOTS, "resources": mon.summary}

def profile_gpu_predecoder(inst, dets, tier: str, batch_shots: int, args, gpu):
    '''
        The GPU predecoder at one batch size, as the "arqade" CUDA-Q QEC
        decoder uses it: copy a batch's detectors to the GPU, predecode it,
        and copy its results back (observable flips, complex mask, weights,
        fire counts). Each step is timed separately, with a synchronization
        after it.

        Parameters:
            tier (str): "A" (`BatchedPredecoder` on CuPy, a few kernels per
                stage per window) or "B" (`GraphedPredecoder`, one CUDA graph
                replay per `batch_shots` shots)
    '''
    import cupy
    from arqade.gpu.batched import build_predecoder, to_numpy

    batch_shots = min(batch_shots, len(dets))
    num_shots = len(dets)
    with cupy.cuda.Device(args.device):
        start = time.perf_counter()
        predecoder = build_predecoder(inst, "cupy", 0 if tier == "A" else batch_shots)
        sync_gpu()
        setup_s = time.perf_counter() - start

        # The first call compiles kernels and, for Tier B, captures the graph
        start = time.perf_counter()
        predecoder.decode_shots(cupy.asarray(dets[:batch_shots]))
        sync_gpu()
        first_call_s = time.perf_counter() - start

        t = dict(h2d=0.0, launch=0.0, compute=0.0, d2h=0.0)
        h2d_bytes = d2h_bytes = shots = batches = complex_shots = 0
        offset = 0
        with ResourceMonitor(gpu, (), f"gpu predecoder tier {tier}, batch {batch_shots}") as mon:
            loop_start = time.perf_counter()
            while batches < 3 or time.perf_counter() - loop_start < args.gpu_seconds:
                if offset + batch_shots > num_shots:
                    offset = 0
                host = dets[offset:offset + batch_shots]
                offset += batch_shots

                t0 = time.perf_counter()
                device = cupy.asarray(host)
                sync_gpu()
                t1 = time.perf_counter()
                result = predecoder.decode_shots(device)
                t2 = time.perf_counter()
                sync_gpu()
                t3 = time.perf_counter()
                outputs = [to_numpy(x) for x in (result.obs_flips, result.complex_mask,
                                                 result.input_weight, result.residual_weight,
                                                 result.fire_counts)]
                t4 = time.perf_counter()

                t["h2d"] += t1 - t0
                t["launch"] += t2 - t1
                t["compute"] += t3 - t1
                t["d2h"] += t4 - t3
                h2d_bytes += host.nbytes
                d2h_bytes += sum(o.nbytes for o in outputs)
                complex_shots += int(outputs[1].sum())
                shots += len(host)
                batches += 1
            wall = time.perf_counter() - loop_start

    del predecoder, device, result
    free_gpu()
    total = t["h2d"] + t["compute"] + t["d2h"]
    return {
        "tier": tier, "batch_shots": batch_shots, "batches": batches, "shots": shots,
        "setup_s": setup_s, "first_call_s": first_call_s, "seconds": t, "wall_s": wall,
        "compute_shots_per_s": shots / t["compute"],
        "shots_per_s": shots / total, # with the copies
        "h2d_bytes_per_shot": h2d_bytes / shots, "d2h_bytes_per_shot": d2h_bytes / shots,
        "h2d_gb_per_s": h2d_bytes / t["h2d"] / 1e9 if t["h2d"] else None,
        "d2h_gb_per_s": d2h_bytes / t["d2h"] / 1e9 if t["d2h"] else None,
        # How much of the predecode the host spends launching its kernels:
        # near 1, the GPU waits on Python and the kernel launches
        "launch_fraction": t["launch"] / t["compute"],
        "complex_fraction": complex_shots / shots,
        "resources": mon.summary,
    }

# ---------------------------------------------------------------------------
# Decoders

def profile_cpu_decoder(name: str, dem, distance: int, nontrivial, num_workers: int, args,
                        core: int, gpu):
    '''
        A CPU decoder (`build_decoder`), on the shots with detection events:
        on one core, and over the worker pool, each worker with its own
        decoder, as in the CPU engine.
    '''
    start = time.perf_counter()
    decoder = build_decoder(name, dem, distance)
    build_s = time.perf_counter() - start
    num_shots = len(nontrivial)

    def step(offset, size):
        start = offset % num_shots
        end = min(start + size, num_shots)
        decoder.decode_batch(nontrivial[start:end])
        return end - start

    with pinned(core):
        with ResourceMonitor(gpu, (), f"{name} cpu: one core") as mon1:
            done, seconds = timed_loop(step, args.decoder_seconds, 4, 4096)
    one_core = {"shots": done, "seconds": seconds, "shots_per_s": done / seconds,
                "core": core, "resources": mon1.summary}

    total = int(min(max(one_core["shots_per_s"] * num_workers * args.pool_seconds,
                        num_workers * 4), 50 * num_shots))
    chunk = max(1, total // (16 * num_workers))
    _shared["nontrivial"] = nontrivial
    gc.collect()
    with make_pool(num_workers, _init_shared_worker, ("decoder", name, dem, distance)) as pool:
        wait_for_workers(pool, num_workers)
        with ResourceMonitor(gpu, pool_pids(pool), f"{name} cpu: pool") as mon:
            start = time.perf_counter()
            shots = sum(pool.imap_unordered(_decode_range, ranges(total, chunk, num_shots)))
            seconds = time.perf_counter() - start
    return {"impl": "cpu", "build_s": build_s, "one_core": one_core,
            "pool": {"shots": shots, "seconds": seconds, "shots_per_s": shots / seconds,
                     "num_workers": num_workers, "resources": mon.summary}}

def gpu_decoder(name: str, distance: int, matrices, device: int):
    '''
        The CUDA-Q QEC decoder the GPU engine builds for `name`, with the same
        parameters (`GpuEngine`).
    '''
    import cudaq_qec as qec
    H, priors, O = matrices
    decoder_name, params = cudaq_decoder_config(name, distance, priors)
    params["cuda_device_id"] = device
    return qec.get_decoder(decoder_name, H, O=np.ascontiguousarray(O.toarray(), dtype=np.uint8),
                           **params), params

def profile_gpu_decoder(name: str, distance: int, matrices, nontrivial, args, gpu):
    '''
        A CUDA-Q QEC decoder on the GPU, on the shots with detection events,
        in calls that start at its BP batch size and double while a call
        takes under a quarter of the budget (up to 65,536 shots).
    '''
    start = time.perf_counter()
    decoder, params = gpu_decoder(name, distance, matrices, args.device)
    build_s = time.perf_counter() - start

    start = time.perf_counter()
    decoder.decode_batch(nontrivial[:min(256, len(nontrivial))])
    first_call_s = time.perf_counter() - start

    size = min(params.get("bp_batch_size", 4096), len(nontrivial))
    calls, offset, converged = [], 0, 0
    with ResourceMonitor(gpu, (), f"{name} gpu") as mon:
        loop_start = time.perf_counter()
        while not calls or time.perf_counter() - loop_start < args.decoder_seconds:
            if offset + size > len(nontrivial):
                offset = 0
            chunk = nontrivial[offset:offset + size]
            offset += size
            t = time.perf_counter()
            result = decoder.decode_batch(chunk)
            dt = time.perf_counter() - t
            converged += int(np.count_nonzero(np.asarray(result.converged)))
            calls.append((len(chunk), dt))
            if dt < args.decoder_seconds / 4 and size < min(65536, len(nontrivial)):
                size = min(2 * size, 65536, len(nontrivial))
    del decoder
    free_gpu()
    shots = sum(n for n, _ in calls)
    seconds = sum(dt for _, dt in calls)
    largest = max(n for n, _ in calls)
    at_largest = [(n, dt) for n, dt in calls if n == largest]
    return {"impl": "cudaq", "build_s": build_s, "first_call_s": first_call_s,
            "calls": calls, "shots": shots, "seconds": seconds, "shots_per_s": shots / seconds,
            "largest_call_shots": largest,
            "largest_call_shots_per_s": (sum(n for n, _ in at_largest)
                                         / sum(dt for _, dt in at_largest)),
            "converged_fraction": converged / shots, "resources": mon.summary}

# ---------------------------------------------------------------------------
# Whole simulations

class _Timed:
    '''
        Stands in for an object, adding the time each `method` call takes to
        `timers[key]`; everything else passes through.
    '''
    def __init__(self, inner, method: str, key: str, timers: dict):
        self._inner, self._method, self._key, self._timers = inner, method, key, timers

    def __getattr__(self, name):
        attribute = getattr(self._inner, name)
        if name != self._method:
            return attribute

        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return attribute(*args, **kwargs)
            finally:
                self._timers[self._key] += time.perf_counter() - start
        return timed

class _TimedPredecoder:
    '''
        Stands in for the GPU predecoder inside the "arqade" CUDA-Q decoder,
        copying a batch to the GPU itself so that the copy and the predecode
        are timed apart. The synchronizations it adds are ones the decoder
        makes anyway when it copies the results back.
    '''
    def __init__(self, inner, timers: dict):
        self._inner, self._timers = inner, timers

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def decode_shots(self, dets, return_residual: bool = False):
        import cupy
        t0 = time.perf_counter()
        device = cupy.asarray(dets)
        sync_gpu()
        t1 = time.perf_counter()
        result = self._inner.decode_shots(device, return_residual)
        t2 = time.perf_counter()
        sync_gpu()
        t3 = time.perf_counter()
        self._timers["h2d"] += t1 - t0
        self._timers["launch"] += t2 - t1
        self._timers["gpu_predecode"] += t3 - t1
        return result

def _timed_function(fn, key: str, timers: dict):
    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            timers[key] += time.perf_counter() - start
    return timed

@contextmanager
def _timed_statistics(engine, timers: dict):
    '''
        Times the GPU engine's host-side statistics (`tally_ler`, `shot_stats`
        and the tracked detectors they take), which it looks up in
        `arqade.sim.ler` on every batch.
    '''
    import arqade.sim.ler as ler
    originals = {name: getattr(ler, name) for name in ("tally_ler", "shot_stats")}
    try:
        for name, fn in originals.items():
            setattr(ler, name, _timed_function(fn, "statistics", timers))
        # The layout is a frozen dataclass; this shadows its method on this
        # instance only
        layout = engine.inst.layout
        object.__setattr__(layout, "tracked_detectors",
                           _timed_function(layout.tracked_detectors, "statistics", timers))
        yield
    finally:
        for name, fn in originals.items():
            setattr(ler, name, fn)
        layout.__dict__.pop("tracked_detectors", None)

PIPELINE_COUNTS = ("num_l1_shots", "num_l2_shots", "num_l1_errors", "num_l2_errors",
                   "num_trivial_shots", "seconds_sampling", "seconds_predecoding",
                   "seconds_decoding")

def _add_counts(total: dict, stats: dict):
    for key in PIPELINE_COUNTS:
        total[key] = total.get(key, 0) + stats.get(key, 0)

def pipeline_configs(decoders: dict):
    '''
        The engine configurations to run, given which decoders are available:
        `decoders[(name, impl)]` holds each decoder's measurements.
    '''
    configs = []
    cpu = [d for d in DECODERS if (d, "cpu") in decoders]
    cuda = [d for d in GPU_DECODERS if (d, "cudaq") in decoders]
    for d in cpu:
        configs.append(dict(engine="cpu", tier=None, predecoder="Arqade", decoder=d, impl="cpu"))
        configs.append(dict(engine="cpu", tier=None, predecoder="None", decoder=d, impl="cpu"))
    for tier in ("A", "B"):
        for d in cpu:
            configs.append(dict(engine="gpu", tier=tier, predecoder="Arqade", decoder=d,
                                impl="cpu"))
        for d in cuda:
            configs.append(dict(engine="gpu", tier=tier, predecoder="Arqade", decoder=d,
                                impl="cudaq"))
    for d in cuda:
        configs.append(dict(engine="gpu", tier=None, predecoder="None", decoder=d, impl="cudaq"))
    for c in configs:
        c["name"] = pipeline_name(c)
    return configs

def pipeline_name(c: dict):
    engine = "CPU engine" if c["engine"] == "cpu" else (
        f"GPU engine, Tier {c['tier']}" if c["tier"] else "GPU engine")
    where = "GPU" if c["impl"] == "cudaq" else "CPU"
    pre = "Arqade + " if c["predecoder"] == "Arqade" else ""
    return f"{engine}: {pre}{c['decoder']} ({where})"

def _seconds_per_shot(rate):
    return 1 / rate if rate else 0.0

def profile_cpu_pipeline(inst, circuit, config: dict, est: dict, num_workers: int, args,
                         seed: int, gpu):
    '''
        The CPU engine: each worker samples, predecodes (CPU hardware Arqade)
        and decodes its own tasks (`arqade.sim.ler.sim`), as `run_ler` runs it.
        Tasks are sized to take about 0.3 s, and the run stops at the first
        task to finish after the budget.
    '''
    has_predecoder = config["predecoder"] == "Arqade"
    per_shot = (_seconds_per_shot(est["sampling_one_core"])
                + (_seconds_per_shot(est["predecoder_one_core"]) if has_predecoder else 0)
                + (est["complex_fraction"] if has_predecoder else est["nontrivial_fraction"])
                * _seconds_per_shot(est["decoder_one_core"][config["decoder"]]))
    task_shots = int(min(max(0.3 / per_shot, 8), MAX_TASK_SHOTS))

    def task(i):
        return TaskArgs(i * task_shots, task_shots, task_seed(seed, 1, i))

    l1 = inst.load_predecoder("Arqade", hardware=True) if has_predecoder else None
    start = time.perf_counter()
    gc.collect()
    pool = make_pool(num_workers, init_worker,
                     (inst, circuit, l1, config["decoder"], False, False))
    try:
        wait_for_workers(pool, num_workers)
        setup_s = time.perf_counter() - start
        # Two tasks per worker in flight keep every worker busy; when the
        # budget is up, the tasks still in flight finish (uncounted) before
        # the pool is terminated. Terminating a pool while a worker is
        # sending a result can leave the pool's result thread waiting on a
        # half-written message forever.
        in_flight = deque(pool.apply_async(sim, (task(i),)) for i in range(2 * num_workers))
        submitted = len(in_flight)
        totals, done = {}, 0
        with ResourceMonitor(gpu, pool_pids(pool), config["name"]) as mon:
            loop_start = time.perf_counter()
            while True:
                _add_counts(totals, in_flight.popleft().get())
                done += 1
                wall = time.perf_counter() - loop_start
                if wall >= args.pipeline_seconds and done >= 2 * num_workers:
                    break
                in_flight.append(pool.apply_async(sim, (task(submitted),)))
                submitted += 1
        for result in in_flight:
            result.wait()
    finally:
        pool.terminate()
        pool.join()

    shots = totals["num_l1_shots"] + totals["num_l2_shots"]
    worker_seconds = {phase: totals[f"seconds_{phase}"]
                      for phase in ("sampling", "predecoding", "decoding")}
    return {
        **config, "setup_s": setup_s, "task_shots": task_shots, "tasks": done, "shots": shots,
        "wall_s": wall, "shots_per_s": shots / wall,
        # Summed over the workers, which run the phases one after another
        "worker_seconds": worker_seconds,
        "decoded_shots": totals["num_l2_shots"] - totals["num_trivial_shots"] * (not has_predecoder),
        "counts": totals, "resources": mon.summary,
    }

def profile_gpu_pipeline(inst, circuit, config: dict, batch_shots: int, num_workers: int,
                         args, seed: int, gpu):
    '''
        The GPU engine (`GpuEngine`), as `run_ler` runs it: workers sample the
        next batch while the main process predecodes the current one on the
        GPU and decodes the shots it leaves, with CUDA-Q QEC on the GPU or the
        CPU decoders in the workers.

        Timers around the GPU predecoder (`_TimedPredecoder`), the "arqade"
        decoder and the CUDA-Q decoders split each batch's time. The first
        batch (CUDA graph capture, first CUDA-Q calls) is not timed.
    '''
    has_predecoder = config["predecoder"] == "Arqade"
    options = {"engine": "gpu", "decoder_impl": config["impl"], "chunk_shots": batch_shots,
               "device": args.device, "array_module": "cupy",
               "cuda_graph_shots": 0 if config["tier"] == "A" else batch_shots}

    # Tasks small enough that every worker samples part of each batch
    task_shots = max(1, min(MAX_TASK_SHOTS, math.ceil(batch_shots / num_workers)))
    tasks_per_batch = math.ceil(batch_shots / task_shots)
    batch_shots = tasks_per_batch * task_shots
    max_batches = 2000
    batches = [[(b * tasks_per_batch + k,
                 TaskArgs((b * tasks_per_batch + k) * task_shots, task_shots,
                          task_seed(seed, 2, b * tasks_per_batch + k)))
                for k in range(tasks_per_batch)] for b in range(max_batches)]

    start = time.perf_counter()
    timers = dict.fromkeys(("h2d", "launch", "gpu_predecode", "arqade", "global_decoder",
                            "process", "statistics"), 0.0)
    with GpuEngine(inst, circuit, config["predecoder"], config["decoder"], config["impl"],
                   options, num_workers) as engine, _timed_statistics(engine, timers):
        wait_for_workers(engine.pool, num_workers)
        engine._process_samples = _timed_function(engine._process_samples, "process", timers)
        if has_predecoder:
            plugin = engine.gpu
            plugin.predecoder = _TimedPredecoder(plugin.predecoder, timers)
            if plugin.global_decoder is not None:
                plugin.global_decoder = _Timed(plugin.global_decoder, "decode_batch",
                                               "global_decoder", timers)
            engine.gpu = _Timed(plugin, "decode_batch", "arqade", timers)
        elif engine.decoder is not None:
            engine.decoder = _Timed(engine.decoder, "decode_batch", "global_decoder", timers)
        setup_s = time.perf_counter() - start

        results = engine.process_batches(batches)
        start = time.perf_counter()
        next(results)
        first_batch_s = time.perf_counter() - start
        before = dict(timers)

        totals, walls = {}, []
        with ResourceMonitor(gpu, pool_pids(engine.pool), config["name"]) as mon:
            loop_start = last = time.perf_counter()
            for _, stats in results:
                _add_counts(totals, stats)
                now = time.perf_counter()
                walls.append(now - last)
                last = now
                if now - loop_start >= args.pipeline_seconds and len(walls) >= 2:
                    break
            wall = time.perf_counter() - loop_start
        results.close()
        # The workers are still sampling the next batch. Terminating the pool
        # while one sends its samples can leave the pool's result thread
        # waiting on a half-written message forever, so wait until every
        # worker has taken a task queued after that sampling.
        wait_for_workers(engine.pool, num_workers)
    free_gpu()

    t = {k: timers[k] - before[k] for k in timers}
    shots = totals["num_l1_shots"] + totals["num_l2_shots"]
    phases = {"sampling_wait": totals["seconds_sampling"]}
    if has_predecoder:
        phases["h2d"] = t["h2d"]
        phases["gpu_predecode"] = t["gpu_predecode"]
        # The rest of the "arqade" decoder: copying the results back, and
        # its host-side work
        phases["d2h_and_host"] = t["arqade"] - t["h2d"] - t["gpu_predecode"] - t["global_decoder"]
    phases["gpu_decoder"] = t["global_decoder"]
    phases["cpu_decoder"] = totals["seconds_decoding"] if config["impl"] == "cpu" else 0.0
    # Counting errors and gathering the predecoder statistics on the host
    phases["statistics"] = t["statistics"]
    # The rest of the main process's work on a batch (e.g. concatenating the
    # workers' samples, selecting the shots to decode)
    phases["other_host"] = t["process"] - sum(v for k, v in phases.items()
                                              if k != "sampling_wait")
    # Between batches: handing the next batch to the workers
    phases["dispatch"] = wall - phases["sampling_wait"] - t["process"]

    decoded = totals["num_l2_shots"] - (0 if has_predecoder else totals["num_trivial_shots"])
    return {
        **config, "batch_shots": batch_shots, "task_shots": task_shots, "setup_s": setup_s,
        "first_batch_s": first_batch_s, "batches": len(walls), "batch_walls_s": walls,
        "shots": shots, "wall_s": wall, "shots_per_s": shots / wall, "phases": phases,
        "launch_s": t["launch"], "decoded_shots": decoded, "counts": totals,
        "resources": mon.summary,
    }

def choose_batch_shots(config: dict, est: dict, args):
    '''
        A GPU engine batch size that gives a few batches within the budget:
        the largest power of two from 1,024 to 65,536 whose estimated time is
        at most a quarter of it. Slow decoders get small batches, and fast
        ones the engine's default.
    '''
    has_predecoder = config["predecoder"] == "Arqade"
    gpu_rate = est["gpu_predecoder"].get(config["tier"]) if has_predecoder else None
    if config["impl"] == "cudaq":
        decoder_rate = est["decoder_gpu"].get(config["decoder"])
    else:
        decoder_rate = est["decoder_pool"].get(config["decoder"])
    fraction = est["complex_fraction"] if has_predecoder else est["nontrivial_fraction"]
    main = _seconds_per_shot(gpu_rate) + fraction * _seconds_per_shot(decoder_rate)
    per_shot = max(main, _seconds_per_shot(est["sampling_pool"]))
    target = args.pipeline_seconds / 4 / per_shot if per_shot else 65536
    shots = 1024
    while shots * 2 <= min(target, 65536):
        shots *= 2
    return shots

# ---------------------------------------------------------------------------
# A point

def _attempt(results: dict, key, fn, *fn_args):
    '''
        Runs one measurement, recording its error rather than ending the run
        if it fails (e.g. PyMatching on a DEM with hyperedges).
    '''
    try:
        results[key] = fn(*fn_args)
    except Exception as error:
        traceback.print_exc()
        results[key] = {"error": f"{type(error).__name__}: {error}"}
    return results[key]

def profile_point(config, instance, error_rate: float, args, gpu, core: int):
    # One worker per usable core, as the engines' default of one per CPU
    # gives on a whole machine
    num_workers = config.num_workers or len(usable_cores())
    seed = config.seed if config.seed is not None else DEFAULT_SEED
    inst = CodeInstance.load(config.code_name, instance)
    circuit = apply_noise(inst.circuit, config.noise_model, error_rate)
    dem = circuit.detector_error_model()
    out = {"code": config.code_name, "instance": str(instance), "error_rate": error_rate,
           "noise_model": config.noise_model, "num_workers": num_workers,
           "dem": {"num_detectors": dem.num_detectors, "num_errors": dem.num_errors,
                   "num_observables": dem.num_observables,
                   "syndrome_rounds": inst.syndrome_rounds, "num_syndromes": inst.num_syndromes}}

    log(f"{config.code_name} {instance} p={error_rate}: sampling {config.num_shots} shots")
    dets, obs, out["sampling"] = profile_sampling(dem, config.num_shots, num_workers, seed,
                                                  core, gpu)
    nontrivial = dets[dets.any(axis=1)]
    out["dem"]["nontrivial_fraction"] = len(nontrivial) / len(dets)
    out["dem"]["mean_detection_events"] = float(dets.sum(axis=1).mean())

    est = {"sampling_one_core": out["sampling"]["one_core"]["shots_per_s"],
           "sampling_pool": out["sampling"]["pool"]["shots_per_s"],
           "nontrivial_fraction": out["dem"]["nontrivial_fraction"],
           "complex_fraction": out["dem"]["nontrivial_fraction"],
           "gpu_predecoder": {}, "decoder_one_core": {}, "decoder_pool": {}, "decoder_gpu": {}}

    # The predecoder
    pre = out["predecoder"] = {}
    if "predecoder" not in args.skip:
        log("predecoder: CPU (one core, pool)")
        cpu = _attempt(pre, "cpu", profile_cpu_predecoder, inst, dets, obs, num_workers, args,
                       core, gpu)
        if "error" not in cpu:
            est["predecoder_one_core"] = cpu["one_core"]["shots_per_s"]
            est["complex_fraction"] = cpu["pool"]["complex_fraction"]
        if not args.skip_numpy:
            log("predecoder: batched on the CPU (NumPy)")
            _attempt(pre, "numpy_batched", profile_numpy_predecoder, inst, dets, args, gpu)
        pre["gpu"] = []
        for tier in ("A", "B"):
            for batch in args.batch_sizes:
                if batch > len(dets):
                    continue
                log(f"predecoder: GPU Tier {tier}, batch {batch}")
                result = {}
                _attempt(result, "r", profile_gpu_predecoder, inst, dets, tier, batch, args, gpu)
                pre["gpu"].append({"tier": tier, "batch_shots": batch, **result["r"]})
        for tier in ("A", "B"):
            # The engine's default batch (65,536), or the largest measured
            runs = [r for r in pre["gpu"] if r["tier"] == tier and "error" not in r]
            if runs:
                best = min(runs, key=lambda r: abs(r["batch_shots"] - 65536))
                est["gpu_predecoder"][tier] = best["shots_per_s"]
    est.setdefault("predecoder_one_core", None)

    # The decoders
    decoders = {}
    out["decoders"] = []
    if "decoders" not in args.skip:
        matrices = dem_matrices(dem)
        for name in args.decoders:
            log(f"decoder: {name} on the CPU")
            result = {}
            r = _attempt(result, "r", profile_cpu_decoder, name, dem, inst.distance, nontrivial,
                         num_workers, args, core, gpu)
            out["decoders"].append({"decoder": name, "impl": "cpu", **r})
            if "error" not in r:
                decoders[(name, "cpu")] = r
                est["decoder_one_core"][name] = r["one_core"]["shots_per_s"]
                est["decoder_pool"][name] = r["pool"]["shots_per_s"]
            if name in GPU_DECODERS:
                log(f"decoder: {name} on the GPU (CUDA-Q QEC)")
                result = {}
                r = _attempt(result, "r", profile_gpu_decoder, name, inst.distance, matrices,
                             nontrivial, args, gpu)
                out["decoders"].append({"decoder": name, "impl": "cudaq", **r})
                if "error" not in r:
                    decoders[(name, "cudaq")] = r
                    est["decoder_gpu"][name] = r["shots_per_s"]
    del nontrivial

    # Whole simulations
    out["pipelines"] = []
    if "pipelines" not in args.skip:
        for c in pipeline_configs(decoders):
            if c["engine"] == "gpu" and c["predecoder"] == "Arqade" \
                    and c["tier"] not in est["gpu_predecoder"]:
                continue
            result = {}
            if c["engine"] == "cpu":
                if c["predecoder"] == "Arqade" and est["predecoder_one_core"] is None:
                    continue
                log(f"pipeline: {c['name']}")
                _attempt(result, "r", profile_cpu_pipeline, inst, circuit, c, est, num_workers,
                         args, seed, gpu)
            else:
                batch = choose_batch_shots(c, est, args)
                log(f"pipeline: {c['name']}, batch {batch}")
                _attempt(result, "r", profile_gpu_pipeline, inst, circuit, c, batch, num_workers,
                         args, seed, gpu)
            out["pipelines"].append({**c, **result["r"]})
            r = result["r"]
            if "error" not in r:
                log(f"  {r['shots_per_s']:,.0f} shots/s over {r['shots']} shots")
    return out

def package_versions():
    versions = {"python": sys.version.split()[0]}
    for package in ("numpy", "scipy", "stim", "cupy-cuda13x", "cupy-cuda12x", "cudaq-qec",
                    "PyMatching", "stimbposd", "ldpc", "relay-bp"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return versions

def parse_args():
    parser = make_parser(default_output_dir="stats/")
    parser.set_defaults(num_shots=DEFAULT_SAMPLE_SHOTS)
    parser.add_argument("-d", "--decoders", nargs="+", choices=DECODERS, default=list(DECODERS),
                        help="Global decoders to profile (on the CPU, and BP-OSD and Relay-BP "
                             "also on the GPU)")
    parser.add_argument("--batch_sizes", nargs="+", type=int, default=list(DEFAULT_BATCH_SIZES),
                        help="Batch sizes of the GPU predecoder measurements")
    parser.add_argument("--device", type=int, default=0, help="The GPU to use")
    parser.add_argument("--single_thread_seconds", type=float, default=4.0,
                        help="Seconds per single-core measurement")
    parser.add_argument("--pool_seconds", type=float, default=4.0,
                        help="Target seconds per worker-pool measurement")
    parser.add_argument("--gpu_seconds", type=float, default=2.0,
                        help="Seconds per GPU predecoder measurement (per tier and batch size)")
    parser.add_argument("--decoder_seconds", type=float, default=4.0,
                        help="Seconds per decoder measurement (one core, and GPU)")
    parser.add_argument("--pipeline_seconds", type=float, default=10.0,
                        help="Seconds of steady state per whole-simulation measurement")
    parser.add_argument("--skip", nargs="*", default=[],
                        choices=[s for s in SECTIONS if s != "sampling"],
                        help="Sections to leave out")
    parser.add_argument("--skip_numpy", action="store_true",
                        help="Leave out the batched predecoder on the CPU (NumPy)")
    option_keys = ("decoders", "batch_sizes", "device", "single_thread_seconds",
                   "pool_seconds", "gpu_seconds", "decoder_seconds", "pipeline_seconds", "skip",
                   "skip_numpy")
    config = parse_config(parser, optional_keys=option_keys)
    return config

class _Args:
    def __init__(self, options: dict):
        self.__dict__.update(options)

def main():
    # `kill -USR1 <pid>` prints every thread's stack, to see what a long run
    # is doing
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    config = parse_args()
    args = _Args(config.options)
    core = fastest_core()
    machine = describe_machine(args.device)
    gpu = GpuSampler(args.device)
    log(f"profiling {config.code_name} {[str(i) for i in config.instances]} at "
        f"p = {config.error_rates}; single-core measurements on core {core}")
    try:
        for instance in config.instances:
            for error_rate in config.error_rates:
                path = results_dir(config, instance, error_rate, config.noise_model) \
                    / f"profile_{config.sim_id}.json"
                if path.exists() and config.resume:
                    log(f"{path} exists; skipping (--no_resume to redo it)")
                    continue
                start = time.perf_counter()
                result = profile_point(config, instance, error_rate, args, gpu, core)
                result.update(machine=machine, versions=package_versions(),
                              date=datetime.now(timezone.utc).isoformat(),
                              profile_seconds=time.perf_counter() - start)
                write_results(path, result, {**config.options, "num_shots": config.num_shots,
                                             "seed": config.seed, "single_core": core},
                              indent=1)
                log(f"wrote {path} ({result['profile_seconds']:.0f} s)")
    finally:
        gpu.close()

if __name__ == "__main__":
    try:
        main()
    except ArqadeError as error:
        raise SystemExit(f"[ERROR] {error}")
