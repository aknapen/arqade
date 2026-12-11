'''
    Measuring how much of the machine a stretch of a simulation uses: each CPU
    core's busy time, the CPU time of the simulation's own processes (the main
    process, which drives the GPU, and its worker pool), and the GPU's
    utilization. CPU figures cover the cores this process may run on.
    Linux only: the CPU figures come from /proc, and the GPU's
    from `nvidia-smi`. No dependency beyond the standard library.
'''

import os
import platform
import shutil
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path

_CLOCK_TICKS = os.sysconf("SC_CLK_TCK")

# Read once, on import, before any measurement pins a thread to one core
_USABLE_CORES = sorted(os.sched_getaffinity(0))

def usable_cores():
    '''
        The cores this process could run on when it started (e.g. a SLURM
        step's share of a node), in order.
    '''
    return list(_USABLE_CORES)

def cpu_times(cores):
    '''
        Returns:
            list[tuple[int, int]]: (busy, total) jiffies of each of `cores`
                since boot. Busy is everything but idle and iowait.
    '''
    times = {}
    with open("/proc/stat") as f:
        for line in f:
            if not line.startswith("cpu") or line.startswith("cpu "):
                continue
            name, *rest = line.split()
            fields = [int(x) for x in rest]
            idle = fields[3] + fields[4] # idle + iowait
            total = sum(fields[:8]) # guest time is already counted in user time
            times[int(name[3:])] = (total - idle, total)
    return [times[c] for c in cores]

def process_cpu_seconds(pid: int):
    '''
        User + system CPU seconds of a process, over all of its threads, or
        None if it no longer exists.
    '''
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # utime and stime are fields 14 and 15 of the stat line, i.e. 11 and 12
    # after the process name
    return (int(fields[11]) + int(fields[12])) / _CLOCK_TICKS

def thread_cpu_seconds(pid: int):
    '''
        CPU seconds of each of a process's threads, summed by thread name
        (e.g. the main thread, BLAS or OpenMP threads, CUDA's helper threads).
    '''
    by_name = defaultdict(float)
    for task in Path(f"/proc/{pid}/task").glob("*"):
        try:
            name = (task / "comm").read_text().strip()
            fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        by_name[name] += (int(fields[11]) + int(fields[12])) / _CLOCK_TICKS
    return dict(by_name)

def core_max_frequencies():
    '''
        The maximum frequency in MHz of each of `usable_cores` (None where
        unknown), which tells the cores of a heterogeneous CPU apart.
    '''
    freqs = []
    for cpu in usable_cores():
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq")
        freqs.append(int(path.read_text()) // 1000 if path.exists() else None)
    return freqs

def fastest_core():
    '''
        The highest-numbered core with the highest maximum frequency, for
        single-threaded measurements.
    '''
    cores, freqs = usable_cores(), core_max_frequencies()
    if all(f is None for f in freqs):
        return cores[-1]
    best = max(f for f in freqs if f is not None)
    return max(c for c, f in zip(cores, freqs) if f == best)

class GpuSampler:
    '''
        Samples a GPU's utilization, SM clock and power with `nvidia-smi`
        every `interval_ms`, in the background, for the whole run. A
        `ResourceMonitor` takes the samples inside its own window.

        utilization.gpu is the fraction of each sample period during which at
        least one kernel was running on the GPU. It shows whether the GPU is
        kept busy, not how much of its compute each kernel uses (a kernel on
        one SM counts as fully busy).
    '''
    FIELDS = ("utilization.gpu", "clocks.sm", "power.draw")

    def __init__(self, device: int = 0, interval_ms: int = 100):
        self.samples = [] # (monotonic time, utilization %, SM MHz, watts)
        self.process = None
        if shutil.which("nvidia-smi") is None:
            return
        self.process = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={','.join(self.FIELDS)}", "--format=csv,noheader,nounits",
             f"-lms={interval_ms}", f"--id={device}"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.process.stdout:
            values = []
            for field in line.split(","):
                try:
                    values.append(float(field))
                except ValueError: # "[N/A]" or "Not Supported"
                    values.append(None)
            if len(values) == len(self.FIELDS):
                self.samples.append((time.monotonic(), *values))

    def window(self, start: float, end: float):
        return [s for s in self.samples if start <= s[0] <= end]

    def close(self):
        if self.process is not None:
            self.process.terminate()
            self.process.wait()

def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None

class ResourceMonitor:
    '''
        Measures the resources used between entering and leaving it.

        Parameters:
            gpu (GpuSampler | None): the run's GPU sampler
            workers (Callable[[], list[int]] | list[int]): the pids of the
                worker processes (e.g. a multiprocessing pool's), read on entry
            label (str): what the window measures, for the record

        After leaving, `summary` holds:
            wall_s: the window's length
            cpu: the busy fraction of each core, their sum (`busy_cores`: how
                many cores' worth of CPU was used, by anything) and their mean;
                the CPU time of the main process (and of its busiest threads)
                and of the workers, each as cores used (CPU seconds / wall
                seconds); and what the rest of the machine used
            gpu: the mean and peak utilization, the mean SM clock and power,
                and the number of samples they come from
    '''
    def __init__(self, gpu: GpuSampler | None = None, workers=(), label: str = ""):
        self.gpu = gpu
        self.workers = workers
        self.label = label
        self.summary = None

    def __enter__(self):
        pids = self.workers() if callable(self.workers) else self.workers
        self.worker_pids = list(pids)
        self.pid = os.getpid()
        self.cores = usable_cores()
        self.start = time.monotonic()
        self.cpu_start = cpu_times(self.cores)
        self.main_start = process_cpu_seconds(self.pid)
        self.threads_start = thread_cpu_seconds(self.pid)
        self.worker_start = {p: process_cpu_seconds(p) for p in self.worker_pids}
        return self

    def __exit__(self, *exc):
        end = time.monotonic()
        wall = end - self.start
        cpu_end = cpu_times(self.cores)
        main = process_cpu_seconds(self.pid) - self.main_start
        threads_end = thread_cpu_seconds(self.pid)
        workers = 0.0
        for p, start in self.worker_start.items():
            now = process_cpu_seconds(p)
            if start is not None and now is not None:
                workers += now - start

        per_core = []
        for (b0, t0), (b1, t1) in zip(self.cpu_start, cpu_end):
            per_core.append((b1 - b0) / (t1 - t0) if t1 > t0 else 0.0)
        busy_cores = sum(per_core)

        threads = {name: threads_end[name] - self.threads_start.get(name, 0.0)
                   for name in threads_end}
        top_threads = sorted(((n, s) for n, s in threads.items() if s > 0.01),
                             key=lambda x: -x[1])[:6]

        gpu = None
        if self.gpu is not None and self.gpu.process is not None:
            samples = self.gpu.window(self.start, end)
            gpu = {
                "num_samples": len(samples),
                "util_mean": _mean([s[1] for s in samples]),
                "util_max": max((s[1] for s in samples if s[1] is not None), default=None),
                "sm_clock_mhz_mean": _mean([s[2] for s in samples]),
                "power_w_mean": _mean([s[3] for s in samples]),
            }

        main_cores = main / wall if wall else 0.0
        worker_cores = workers / wall if wall else 0.0
        self.summary = {
            "label": self.label,
            "wall_s": wall,
            "cpu": {
                "num_cores": len(per_core),
                "cores": self.cores,
                "per_core_busy": [round(x, 3) for x in per_core],
                "busy_cores": busy_cores,
                "busy_fraction": busy_cores / len(per_core) if per_core else None,
                "main_process_cores": main_cores,
                "main_process_threads": {n: s / wall for n, s in top_threads} if wall else {},
                "num_workers": len(self.worker_pids),
                "worker_cores": worker_cores,
                # Everything else on the machine (other processes, the kernel)
                "other_cores": max(busy_cores - main_cores - worker_cores, 0.0),
            },
            "gpu": gpu,
        }
        return False

def describe_machine(device: int = 0):
    '''
        The machine's CPU and GPU, for the record.
    '''
    cores, freqs = usable_cores(), core_max_frequencies()
    by_freq = defaultdict(list)
    for core, f in zip(cores, freqs):
        by_freq[f].append(core)
    info = {
        "hostname": platform.node(),
        "cpu_arch": platform.machine(),
        "num_cores": os.cpu_count(),
        "usable_cores": len(cores),
        "cores_by_max_mhz": {str(f): cores for f, cores in sorted(by_freq.items(),
                                                                   key=lambda x: -(x[0] or 0))},
        "memory_gb": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30,
        # Thread-count settings that change how many cores BLAS or OpenMP use
        "environment": {k: os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                   "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES")
                        if k in os.environ},
    }
    try:
        with open("/proc/cpuinfo") as f:
            models = {line.split(":", 1)[1].strip() for line in f if line.startswith("model name")}
        if models:
            info["cpu_models"] = sorted(models)
    except OSError:
        pass
    if shutil.which("lscpu"):
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        info["cpu_models"] = sorted({line.split(":", 1)[1].strip() for line in out.splitlines()
                                     if line.startswith("Model name")})
    try:
        import cupy
        props = cupy.cuda.runtime.getDeviceProperties(device)
        info["gpu"] = {
            "name": props["name"].decode(),
            "num_sms": props["multiProcessorCount"],
            "compute_capability": f"{props['major']}.{props['minor']}",
            "memory_gb": props["totalGlobalMem"] / 2 ** 30,
            "integrated": bool(props.get("integrated", 0)),
            "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion(),
            "cuda_driver": cupy.cuda.runtime.driverGetVersion(),
        }
    except Exception as error: # no GPU, or CuPy not installed
        info["gpu"] = {"error": str(error)}
    return info
