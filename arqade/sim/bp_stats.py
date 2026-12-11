'''
    The engines of the BP convergence experiments (osd_reduction.py,
    bp_hierarchical_decoding.py, relay_reduction.py). A BP-based decoder
    (BP-OSD or Relay-BP) decodes every shot with detection events, and the
    experiments record what BP did (iterations, whether it converged, Relay-BP's
    ensembles), split by whether hardware Arqade resolves the shot ("trivial")
    or not ("complex").

    - The CPU engine's workers sample the shots and run the CPU Arqade and the
      CPU decoder (stimbposd, or the relay/ fork of relay-bp) shot by shot.
    - The GPU engine (BP-OSD only) has workers sample the shots, and runs the
      batched Arqade predecoder and CUDA-Q QEC's BP-OSD (nv-qldpc-decoder) on
      the GPU, a batch at a time. Its BP is not stimbposd's, so iteration
      counts can differ; each result records which ran (its "decoder_impl").

    Both engines sample each task the same way from the same seeds, and the
    batched predecoder is bit-exact with the CPU one, so they classify the
    same shots the same way.
'''

import gc
from contextlib import nullcontext
from dataclasses import dataclass
from os import cpu_count

import numpy as np
import stim

from arqade.predecoders import L1Predecoder
from arqade.sim.cli import ConfigError
from arqade.sim.decoders import (RELAY_NUM_SETS, RELAY_STOP_NCONV, DecoderHandle,
                                 bp_iteration_budget, build_decoder, cudaq_decoder_config,
                                 dem_matrices)
from arqade.sim.instance import CodeInstance
from arqade.sim.points import points
from arqade.sim.runner import make_pool, overlap_batches, run_batches, run_tasks
from arqade.sim.sampling import TaskArgs, sample_task

ENGINES = ("cpu", "gpu")
DEFAULT_GPU_BATCH_SHOTS = 65536 # Shots the GPU engine decodes at a time

# The engines' options (`add_engine_arguments`), as SimConfig.options keys
ENGINE_OPTION_KEYS = ("engine", "chunk_shots", "device", "array_module", "cuda_graph_shots")

# Which implementation of each decoder each engine runs, as recorded in the results
DECODER_IMPLS = {("cpu", "bposd"): "stimbposd", ("cpu", "relaybp5"): "relay-bp",
                 ("gpu", "bposd"): "cudaq"}

# The most Relay-BP ensembles a shot can run: the first, then every relay ensemble
MAX_RELAY_LEGS = RELAY_NUM_SETS + 1

@dataclass
class BpShots:
    '''
        A batch of shots, predecoded and decoded. "Empty" shots have no
        detection events; neither the predecoder nor the decoder runs on them,
        and they count as resolved by the predecoder, with BP converged in 0
        iterations (and, for Relay-BP, the `RELAY_STOP_NCONV` ensembles a shot
        needs at least, so they add no extra ones).

        Attributes:
            obs (np.ndarray): (S, K) the true observable flips
            nonempty (np.ndarray): (S,) bool, shots with detection events
            complex_mask (np.ndarray): (S,) bool, shots Arqade can't resolve
            pre_obs (np.ndarray): (S, K) Arqade's predictions
            iterations, converged, dec_obs (np.ndarray): the decoder on each
                shot's syndrome: (S,) BP iterations, (S,) whether BP
                converged, and (S, K) its predictions
            relay_legs (np.ndarray | None): (S,) Relay-BP's ensembles per
                shot; None for BP-OSD
            residual_iterations, residual_converged, residual_obs
                (np.ndarray | None): the same for the decoder on Arqade's
                residual syndrome of the complex shots (other shots: 0, True,
                0); None unless the residuals were decoded
            max_iterations (int): the decoder's BP iteration budget
    '''
    obs: np.ndarray
    nonempty: np.ndarray
    complex_mask: np.ndarray
    pre_obs: np.ndarray
    iterations: np.ndarray
    converged: np.ndarray
    dec_obs: np.ndarray
    relay_legs: np.ndarray | None
    residual_iterations: np.ndarray | None
    residual_converged: np.ndarray | None
    residual_obs: np.ndarray | None
    max_iterations: int

    def histogram(self, iterations: np.ndarray, mask: np.ndarray):
        '''
            Returns:
                list[int]: how many of the masked shots took each number of BP
                    iterations, from 0 to `max_iterations`
        '''
        return _histogram(iterations[mask], self.max_iterations, "BP iterations")

    def relay_leg_histogram(self, mask: np.ndarray):
        '''
            Returns:
                list[int]: how many of the masked shots ran each number of
                    Relay-BP ensembles, from 0 to `MAX_RELAY_LEGS`
        '''
        return _histogram(self.relay_legs[mask], MAX_RELAY_LEGS, "Relay-BP ensembles")

def _histogram(values: np.ndarray, maximum: int, what: str):
    if values.size and values.max() > maximum:
        raise ValueError(f"a shot took {values.max()} {what}, more than the most possible, "
                         f"{maximum}")
    return np.bincount(values, minlength=maximum + 1).tolist()

def _empty_results(num_shots: int, num_observables: int):
    return (np.zeros(num_shots, dtype=np.int64), np.ones(num_shots, dtype=bool),
            np.zeros((num_shots, num_observables), dtype=np.uint8))

@dataclass
class WorkerState:
    '''
        What a worker process needs, built once per process by `init_worker`.
        GPU engine workers only sample, so they have no predecoder or decoder.
    '''
    inst: CodeInstance
    dem: stim.DetectorErrorModel
    predecoder: L1Predecoder | None
    decoder: DecoderHandle | None
    decode_residuals: bool
    tally: object # Callable[[BpShots], dict]

# This worker process's state (see `init_worker`)
_worker: WorkerState | None = None

def init_worker(inst: CodeInstance, circuit: stim.Circuit, predecoder: L1Predecoder | None,
                decoder_name: str, bp_iters_scale: int, decode_residuals: bool, tally):
    global _worker
    dem = circuit.detector_error_model()
    # The decoder cannot be pickled by the multiprocessing library, so it is
    # built within each worker
    decoder = (build_decoder(decoder_name, dem, inst.distance, bp_iters_scale)
               if predecoder is not None else None)
    _worker = WorkerState(inst, dem, predecoder, decoder, decode_residuals, tally)

def decode_on_cpu(state: WorkerState, dets: np.ndarray, obs: np.ndarray):
    '''
        Predecodes and decodes shots one at a time with the CPU Arqade and the
        CPU decoder.

        Returns:
            BpShots: the shots' results
    '''
    inst, predecoder, decoder = state.inst, state.predecoder, state.decoder
    num_shots = len(dets)
    K = inst.num_observables

    nonempty = dets.any(axis=1)
    complex_mask = np.zeros(num_shots, dtype=bool)
    pre_obs = np.zeros((num_shots, K), dtype=np.uint8)
    iterations, converged, dec_obs = _empty_results(num_shots, K)
    relay_legs = (np.full(num_shots, RELAY_STOP_NCONV, dtype=np.int64)
                  if decoder.name == "relaybp5" else None)
    residual = _empty_results(num_shots, K) if state.decode_residuals else (None, None, None)

    for shot in np.flatnonzero(nonempty):
        syndromes = inst.layout.to_rounds(dets[shot])
        pre_obs[shot], complex_mask[shot] = predecoder.decode_batch(syndromes)

        # The decoder runs whether or not the predecoder resolved the shot, to
        # see how it would have fared without the predecoder
        dec_obs[shot] = decoder.decode(dets[shot])
        info = decoder.bp_info()
        iterations[shot], converged[shot] = info.iterations, info.converged
        if relay_legs is not None:
            relay_legs[shot] = info.relay_legs

        if state.decode_residuals and complex_mask[shot]:
            # decode_batch leaves the residual syndrome in `syndromes`; the
            # detectors the predecoder does not track keep their values
            residual_dets = inst.layout.to_detectors(syndromes, dets[shot])
            residual[2][shot] = decoder.decode(residual_dets)
            info = decoder.bp_info()
            residual[0][shot], residual[1][shot] = info.iterations, info.converged

    return BpShots(obs, nonempty, complex_mask, pre_obs, iterations, converged, dec_obs,
                   relay_legs, *residual, decoder.max_bp_iterations)

def bp_task(task: TaskArgs):
    '''
        Runs one task on the CPU engine.

        Returns:
            dict: the task's statistics, from the experiment's `tally`
    '''
    dets, obs, _ = sample_task(_worker.dem, task)
    return _worker.tally(decode_on_cpu(_worker, dets, obs))

def sample_worker(task: TaskArgs):
    return sample_task(_worker.dem, task)

class GpuEngine:
    '''
        Runs a point's tasks on the GPU engine, a batch at a time: CPU workers
        sample the shots, and the batched hardware Arqade predecoder and
        CUDA-Q QEC's BP-OSD run on the GPU.

        Parameters:
            inst (CodeInstance): the code instance
            circuit (stim.Circuit): the noisy circuit to sample from
            options (dict): the run's engine options
            num_workers (int): CPU worker processes
            bp_iters_scale (int): multiplies BP-OSD's BP iteration budget
            decode_residuals (bool): whether BP-OSD also decodes Arqade's
                residual syndromes of the complex shots
            tally (Callable): the experiment's statistics of a `BpShots`
    '''
    def __init__(self, inst: CodeInstance, circuit: stim.Circuit, options: dict,
                 num_workers: int, bp_iters_scale: int, decode_residuals: bool, tally):
        import cudaq_qec as qec
        from arqade.gpu.batched import build_predecoder

        self.inst = inst
        self.decode_residuals = decode_residuals
        self.tally = tally
        self.max_iterations = bp_iteration_budget("bposd", inst.distance, bp_iters_scale)
        self.device = options["device"]

        # The workers only sample, and never use CUDA, which makes forking
        # them safe (see arqade.sim.ler.GpuEngine). Collecting garbage first
        # frees earlier points' CUDA objects here rather than in a worker.
        gc.collect()
        self.pool = make_pool(num_workers, init_worker,
                              (inst, circuit, None, "bposd", bp_iters_scale, decode_residuals,
                               tally),
                              start_method="fork")

        H, priors, O = dem_matrices(circuit.detector_error_model())
        name, params = cudaq_decoder_config("bposd", inst.distance, priors, bp_iters_scale)
        self.decoder = qec.get_decoder(name, H, O=np.ascontiguousarray(O.toarray(), dtype=np.uint8),
                                       cuda_device_id=self.device,
                                       opt_results={"num_iter": True}, **params)

        self.array_module = options["array_module"]
        with self._on_device():
            self.predecoder = build_predecoder(inst, self.array_module, options["cuda_graph_shots"])

    def _on_device(self):
        if self.array_module != "cupy":
            return nullcontext()
        import cupy
        return cupy.cuda.Device(self.device)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.terminate()
        self.pool.join()
        return False

    def _bp(self, dets: np.ndarray):
        '''
            BP-OSD on the GPU.

            Returns:
                tuple[np.ndarray, np.ndarray, np.ndarray]: each shot's BP
                    iterations, whether BP converged, and the predictions
        '''
        if not len(dets):
            return _empty_results(0, self.inst.num_observables)
        result = self.decoder.decode_batch(np.ascontiguousarray(dets, dtype=np.uint8))
        iterations = np.array([r["num_iter"] for r in result.opt_results], dtype=np.int64)
        return (iterations, np.asarray(result.converged, dtype=bool),
                (np.asarray(result.result) > 0.5).astype(np.uint8))

    def decode(self, dets: np.ndarray, obs: np.ndarray):
        '''
            Predecodes and decodes a batch of shots on the GPU.

            Returns:
                BpShots: the shots' results
        '''
        from arqade.gpu.batched import to_numpy

        num_shots = len(dets)
        K = self.inst.num_observables
        with self._on_device():
            predecoded = self.predecoder.decode_shots(dets, return_residual=self.decode_residuals)
            complex_mask = to_numpy(predecoded.complex_mask)
            pre_obs = to_numpy(predecoded.obs_flips)
            residual_dets = (self.inst.layout.to_detectors(to_numpy(predecoded.residual), dets)
                             if self.decode_residuals else None)

        nonempty = dets.any(axis=1)
        iterations, converged, dec_obs = _empty_results(num_shots, K)
        decoded = np.flatnonzero(nonempty)
        iterations[decoded], converged[decoded], dec_obs[decoded] = self._bp(dets[decoded])

        residual = (None, None, None)
        if self.decode_residuals:
            residual = _empty_results(num_shots, K)
            unresolved = np.flatnonzero(complex_mask)
            (residual[0][unresolved], residual[1][unresolved],
             residual[2][unresolved]) = self._bp(residual_dets[unresolved])

        return BpShots(obs, nonempty, complex_mask, pre_obs, iterations, converged, dec_obs,
                       None, *residual, self.max_iterations)

    def _sample(self, batch: list):
        return self.pool.map_async(sample_worker, [task for _, task in batch])

    def _finish(self, batch: list, samples: list, waited: float):
        dets = np.concatenate([s[0] for s in samples])
        obs = np.concatenate([s[1] for s in samples])
        return [index for index, _ in batch], self.tally(self.decode(dets, obs))

    def process_batches(self, batches: list):
        '''
            Runs batches of tasks, sampling each batch in the CPU workers while
            the GPU works on the one before it.

            Yields:
                (task indices, statistics): one pair per batch
        '''
        yield from overlap_batches(batches, self._sample, self._finish)

def run_bp_experiment(config, parts: tuple, result_stem: str, tally, summarize,
                      decoder: str = "bposd", bp_iters_scale: int = 1,
                      decode_residuals: bool = False):
    '''
        Runs a BP convergence experiment: every (instance, error rate) point of
        `config`, on the engine its "engine" option names.

        Parameters:
            config (SimConfig): the run's settings, with `ENGINE_OPTION_KEYS`
                as options
            parts (tuple[str]): the experiment's subdirectories above the
                instance (see `arqade.sim.points.points`)
            result_stem (str): the results file's name, before the sim ID
            tally (Callable): maps a `BpShots` to its additive statistics
                (numbers, or lists of them)
            summarize (Callable): maps a point's summed statistics, its
                number of shots and its BP iteration budget to its results
            decoder (str): "bposd", or "relaybp5" (CPU engine only)
            bp_iters_scale (int): multiplies BP-OSD's BP iteration budget
            decode_residuals (bool): whether BP-OSD also decodes Arqade's
                residual syndromes of the complex shots
    '''
    options = config.options
    engine = options["engine"]
    if (engine, decoder) not in DECODER_IMPLS:
        raise ConfigError(f"the {engine} engine can't decode with {decoder}")
    decoder_impl = DECODER_IMPLS[engine, decoder]
    num_workers = config.num_workers or cpu_count()

    settings = {"decoder": decoder, "decoder_impl": decoder_impl,
                "bp_iters_scale": bp_iters_scale}
    description = f"predecoder: Arqade, decoder: {decoder} ({decoder_impl}), engine: {engine}"
    inst, predecoder = None, None
    for point in points(config, parts, settings, result_stem, description=description,
                        num_workers=num_workers):
        if engine == "cpu":
            if point.inst is not inst:
                predecoder = point.inst.load_predecoder("Arqade", hardware=True)
            progress = run_tasks(bp_task, point.task_args, num_workers, point.progress,
                                 point.checkpoint.save, config.checkpoint_interval_s,
                                 initializer=init_worker,
                                 initargs=(point.inst, point.circuit, predecoder, decoder,
                                           bp_iters_scale, decode_residuals, tally))
        else:
            with GpuEngine(point.inst, point.circuit, options, num_workers, bp_iters_scale,
                           decode_residuals, tally) as gpu:
                progress = run_batches(gpu.process_batches, point.task_args, point.task_shots,
                                       options["chunk_shots"], point.progress,
                                       point.checkpoint.save, config.checkpoint_interval_s)
        inst = point.inst

        max_iterations = bp_iteration_budget(decoder, inst.distance, bp_iters_scale)
        results = {**summarize(progress.stats, config.num_shots, max_iterations),
                   "engine": engine, "decoder_impl": decoder_impl}
        point.finish(results, indent=4)

def add_engine_arguments(parser):
    '''
        Adds the engine options (`ENGINE_OPTION_KEYS`) to an experiment's
        argument parser.
    '''
    parser.add_argument("--engine", choices=ENGINES, default="cpu",
                        help="Decode with stimbposd on the CPU, or run the predecoder and "
                             "CUDA-Q QEC's BP-OSD on a GPU")
    parser.add_argument("--chunk_shots", type=int, default=DEFAULT_GPU_BATCH_SHOTS,
                        help="GPU engine: shots decoded at a time")
    parser.add_argument("--device", type=int, default=0, help="GPU engine: the GPU to use")
    parser.add_argument("--array_module", choices=["cupy", "numpy"], default="cupy",
                        help="GPU engine: run the batched predecoder on the GPU (cupy) or, "
                             "for testing, the CPU (numpy)")
    parser.add_argument("--cuda_graph_shots", type=int, default=None,
                        help="GPU engine with cupy: shots per replay of the predecoder's CUDA "
                             "graph (default: the predecoder's own); 0 runs it without a graph")
