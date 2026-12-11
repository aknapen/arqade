'''
    The logical error rate (LER) experiment's two engines, shared by the
    experiments that measure LERs (logical_error_rate.py, remove_stages.py):

    - the CPU engine runs the CPU predecoders shot by shot in worker
      processes, which also sample the shots and run the CPU decoders;
    - the GPU engine runs the batched hardware Arqade predecoder on a GPU,
      through the "arqade" CUDA-Q QEC decoder, a batch of shots at a time,
      with CPU workers sampling the shots and, optionally, decoding them.

    Both sample each task's shots the same way from the same seeds, so they
    count the same errors on the same shots.
'''

import gc
import os
import time
from dataclasses import dataclass
from os import cpu_count

import numpy as np
import stim

from arqade.predecoders import L1Predecoder
from arqade.sim.cli import ConfigError
from arqade.sim.debug import build_dem_error_explanations, format_predecoder_failure
from arqade.sim.decoders import DecoderHandle, build_decoder, cudaq_decoder_config, dem_matrices
from arqade.sim.instance import CodeInstance
from arqade.sim.predecoder_stats import phase_seconds, shot_stats, summarize
from arqade.sim.points import points
from arqade.sim.runner import make_pool, overlap_batches, run_batches, run_tasks
from arqade.sim.sampling import TaskArgs, sample_task
from arqade.sim.tally import LER_COUNTS, PAIRED_COUNTS, tally_ler, tally_paired

DEFAULT_GPU_BATCH_SHOTS = 65536 # Shots the GPU engine predecodes at a time

# The CPU engine runs the CPU predecoders shot by shot in worker processes.
# The GPU engine runs the batched hardware Arqade predecoder on a GPU, through
# the "arqade" CUDA-Q QEC decoder, a batch of shots at a time.
ENGINES = ("cpu", "gpu")

# Which implementation decodes the shots the predecoder can't resolve: the CPU
# libraries (PyMatching, stimbposd, relay-bp) or CUDA-Q QEC. "auto" picks
# CUDA-Q QEC for the BP decoders on the GPU engine, and the CPU otherwise.
DECODER_IMPLS = ("auto", "cpu", "cudaq")

# The GPU engine's options (`add_engine_arguments`), as SimConfig.options keys
ENGINE_OPTION_KEYS = ("engine", "decoder_impl", "chunk_shots", "device", "array_module",
                      "cuda_graph_shots", "bp_batch_size")

# When True, the Arqade predecoder tracks which primitives it fired per shot,
# and every shot in which the predecoder introduces a logical error is dumped
# (DEM error explanations + fired primitives) as a single atomic block. This
# adds per-shot overhead and generates a lot of output, so keep it off for
# production LER runs and enable it only when debugging elevated error rates.
DEBUG_PREDECODER = False

@dataclass
class WorkerState:
    '''
        What a worker process needs to run tasks, built once per process by
        `init_worker`.
    '''
    inst: CodeInstance
    circuit: stim.Circuit # the noisy circuit to sample from
    dem: stim.DetectorErrorModel
    predecoder: L1Predecoder | None
    decoder: DecoderHandle | None
    debug: bool # whether to sample errors and dump the predecoder's failures
    # whether the decoder also runs on the shots the predecoder resolves, to
    # compare the hierarchy with the decoder alone (`tally_paired`)
    paired: bool = False
    dem_explanations: list | None = None

# This worker process's state (see `init_worker`)
_worker: WorkerState | None = None

def init_worker(inst: CodeInstance, circuit: stim.Circuit, predecoder: L1Predecoder | None,
                decoder_name: str | None, debug: bool, paired: bool = False):
    global _worker
    dem = circuit.detector_error_model()

    # The decoder cannot be pickled by the multiprocessing library,
    # so we instantiate it within each worker
    decoder = build_decoder(decoder_name, dem, inst.distance) if decoder_name else None
    _worker = WorkerState(inst, circuit, dem, predecoder, decoder, debug, paired)

def predecode_chunk(predecoder: L1Predecoder, inst: CodeInstance, dets: np.ndarray,
                    obs: np.ndarray, debug: bool):
    '''
        Runs the predecoder on each shot of a chunk.

        Parameters:
            predecoder (L1Predecoder): the predecoder
            inst (CodeInstance): the code instance being predecoded
            dets (np.ndarray): (num_shots, num_detectors) detectors
            obs (np.ndarray): (num_shots, num_observables) true observable
                flips, used only to find the predecoder's failures when debugging
            debug (bool): whether to collect the primitives the predecoder
                fired in the shots it got wrong

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, list]: for each shot,
                whether its residual syndrome was non-zero (it needs the
                decoder), the predecoder's observable predictions, and the
                residual syndrome's weight; and, when debugging, a (shot
                index, fired primitives) pair for each shot the predecoder
                resolved incorrectly
    '''
    num_shots = len(dets)
    complex_mask = np.zeros(num_shots, dtype=bool)
    pre_obs = np.zeros((num_shots, inst.num_observables), dtype=np.uint8)
    residual_weight = np.zeros(num_shots, dtype=np.int64)
    failures = []

    # If the syndromes are all zero, the predecoder doesn't do anything, so
    # only shots with detection events are predecoded
    for shot in np.flatnonzero(dets.any(axis=1)):
        syndromes = inst.layout.to_rounds(dets[shot])
        pre_obs[shot], complex_mask[shot] = predecoder.decode_batch(syndromes)
        # decode_batch leaves the residual syndrome in `syndromes`
        residual_weight[shot] = syndromes.sum()

        # Capture the primitives the predecoder used for this shot
        # immediately, before the next shot overwrites them
        if debug and not complex_mask[shot] and np.any(pre_obs[shot] != obs[shot]):
            failures.append((shot, predecoder.get_last_fired_primitives()))

    return complex_mask, pre_obs, residual_weight, failures

def decode_chunk(decoder: DecoderHandle, dets: np.ndarray, complex_mask: np.ndarray,
                 num_observables: int):
    '''
        Runs the decoder on the shots of a chunk that need it.

        Returns:
            np.ndarray: (num_shots, num_observables) predictions, zero for the
                shots the decoder did not run on
    '''
    dec_obs = np.zeros((len(dets), num_observables), dtype=np.uint8)
    needs_decoder = np.flatnonzero(complex_mask)
    if needs_decoder.size:
        dec_obs[needs_decoder] = decoder.decode_batch(dets[needs_decoder])
    return dec_obs

def dump_failures(state: WorkerState, failures: list, shot_ids: np.ndarray, errs: np.ndarray,
                  obs: np.ndarray, pre_obs: np.ndarray):
    '''
        Dumps the errors that fired in each shot the predecoder got wrong and
        the primitives it used, as a single atomic block so worker processes
        don't interleave.

        Parameters:
            failures (list): (shot index, fired primitives) pairs from
                `predecode_chunk`
            shot_ids (np.ndarray): each shot's index within its point
    '''
    for shot, fired_primitives in failures:
        # The DEM error explanations are built LAZILY on the first failure —
        # building them is expensive, and low-error-rate runs may have no
        # failures at all
        if state.dem_explanations is None:
            state.dem_explanations = build_dem_error_explanations(state.circuit,
                                                                  state.inst.layout)
        block = format_predecoder_failure(
            os.getpid(), int(shot_ids[shot]), np.flatnonzero(errs[shot]), state.dem_explanations,
            fired_primitives, obs[shot], pre_obs[shot], state.predecoder
        )
        print(block, flush=True)

def sim(task: TaskArgs):
    '''
        Runs one task on the CPU engine.

        Returns:
            dict: the task's counts (`LER_COUNTS`) and predecoder statistics
    '''
    worker = _worker
    inst, predecoder = worker.inst, worker.predecoder
    start = time.perf_counter()
    dets, obs, errs = sample_task(worker.dem, task, worker.debug)
    sampled = time.perf_counter()

    if predecoder is not None:
        complex_mask, pre_obs, residual_weight, failures = predecode_chunk(
            predecoder, inst, dets, obs, worker.debug)
    else:
        # Without a predecoder, every shot with detection events needs the decoder
        complex_mask, pre_obs, failures = dets.any(axis=1), np.zeros_like(obs), []
        residual_weight = inst.layout.tracked_detectors(dets).sum(axis=1)
    predecoded = time.perf_counter()

    # Paired, the decoder runs on every shot with detection events
    decode_mask = dets.any(axis=1) if worker.paired else complex_mask
    dec_obs = decode_chunk(worker.decoder, dets, decode_mask, inst.num_observables)
    decoded = time.perf_counter()
    dump_failures(worker, failures, task.first_shot + np.arange(len(dets)), errs, obs, pre_obs)

    return {**tally_ler(complex_mask, pre_obs, dec_obs, obs, predecoder is not None),
            **(tally_paired(complex_mask, pre_obs, dec_obs, obs) if worker.paired else {}),
            **shot_stats(inst.layout.tracked_detectors(dets), obs, complex_mask, residual_weight),
            **phase_seconds(sampled - start, predecoded - sampled, decoded - predecoded)}

def sample_worker(task: TaskArgs):
    return sample_task(_worker.dem, task, _worker.debug)

def decode_worker(dets: np.ndarray):
    return _worker.decoder.decode_batch(dets)

class GpuEngine:
    '''
        Runs a point's tasks on the GPU engine, a batch at a time. CPU workers
        sample the shots; the batched hardware Arqade predecoder runs on the
        GPU through the "arqade" CUDA-Q QEC decoder; and the shots it can't
        resolve are decoded either by CUDA-Q QEC on the GPU or by the CPU
        decoders in the workers.

        Parameters:
            inst (CodeInstance): the code instance
            circuit (stim.Circuit): the noisy circuit to sample from
            predecoder_name (str): "Arqade" (hardware) or "None"
            decoder_name (str): one of `DECODERS`
            decoder_impl (str): "cpu" or "cudaq"
            options (dict): the run's GPU engine options
            num_workers (int): CPU worker processes
            num_stages_removed (int): stages to remove from the end of the
                predecoder's pipeline (see `CodeInstance.load_pipeline`)
            paired (bool): whether the decoder also runs on the shots the
                predecoder resolves (see `WorkerState.paired`)
    '''
    def __init__(self, inst: CodeInstance, circuit: stim.Circuit, predecoder_name: str,
                 decoder_name: str, decoder_impl: str, options: dict, num_workers: int,
                 num_stages_removed: int = 0, paired: bool = False):
        import cudaq_qec as qec
        import arqade.gpu.cudaq_decoder # registers the "arqade" decoder

        self.inst = inst
        self.decoder_impl = decoder_impl
        self.num_workers = num_workers
        self.has_predecoder = predecoder_name == "Arqade"
        self.debug = DEBUG_PREDECODER and self.has_predecoder
        self.paired = paired
        if paired and not self.has_predecoder:
            raise ValueError("a paired comparison needs a predecoder")

        # The CPU workers sample shots and run the CPU decoders. They are
        # forked, although this process may already hold a CUDA context (from
        # an earlier point): the workers never use CUDA, which is what makes
        # forking safe. "spawn" and "forkserver" avoid inheriting the context,
        # but each of their workers re-ran this script's imports before the
        # next one could start, which took about 170 s for 32 workers on a GPU
        # node, against well under a second with "fork".
        #
        # Collecting garbage first frees the CUDA objects of earlier points
        # (e.g. CUDA graphs in reference cycles) here, rather than leaving
        # them for a worker's garbage collector, which fails to free them.
        gc.collect()
        self.pool = make_pool(num_workers, init_worker,
                              (inst, circuit, None,
                               decoder_name if decoder_impl == "cpu" else None, self.debug),
                              start_method="fork")

        dem = circuit.detector_error_model()
        H, priors, O = dem_matrices(dem)
        if decoder_impl == "cudaq":
            global_decoder, global_params = cudaq_decoder_config(decoder_name, inst.distance,
                                                                 priors)
            global_params["cuda_device_id"] = options["device"]
            # Large decoding graphs need smaller batches to fit in GPU memory
            if options.get("bp_batch_size"):
                global_params["bp_batch_size"] = options["bp_batch_size"]
        else:
            global_decoder, global_params = None, None

        # The CUDA-Q decoder on its own: without a predecoder, or paired, when
        # it decodes every shot itself rather than behind the predecoder
        self.decoder = (qec.get_decoder(global_decoder, H,
                                        O=np.ascontiguousarray(O.toarray(), dtype=np.uint8),
                                        **global_params)
                        if global_decoder is not None and (paired or not self.has_predecoder)
                        else None)
        if self.has_predecoder:
            behind = global_decoder if not paired else None
            self.gpu = qec.get_decoder("arqade", H, O=O, code_name=inst.code_name,
                                       instance=",".join(map(str, inst.instance.params)),
                                       array_module=options["array_module"],
                                       cuda_device_id=options["device"],
                                       cuda_graph_shots=options["cuda_graph_shots"],
                                       num_stages_removed=num_stages_removed,
                                       global_decoder=behind,
                                       global_decoder_params=global_params if behind else None)
        else:
            self.gpu = self.decoder

        # The compiled predecoder, which labels its fire counts
        self.tables = self.gpu.predecoder.tables if self.has_predecoder else None

        # Shots the predecoder gets wrong are re-run through the CPU predecoder
        # to find the primitives it fired (they are rare, so this is cheap)
        self.debug_state = WorkerState(
            inst, circuit, dem,
            inst.load_predecoder("Arqade", True, debug=True, num_stages_removed=num_stages_removed),
            None, True
        ) if self.debug else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.terminate()
        self.pool.join()
        return False

    def _decode(self, dets: np.ndarray, mask: np.ndarray):
        '''
            The decoder's predictions on the shots `mask` selects (zero on the
            others), with CUDA-Q QEC or the CPU decoders in the workers.
        '''
        dec_obs = np.zeros((len(dets), self.inst.num_observables), dtype=np.uint8)
        needs_decoder = np.flatnonzero(mask)
        if not needs_decoder.size:
            return dec_obs
        if self.decoder_impl == "cudaq":
            decoded = self.decoder.decode_batch(dets[needs_decoder])
            dec_obs[needs_decoder] = np.asarray(decoded.result) > 0.5
        else:
            parts = np.array_split(dets[needs_decoder], min(self.num_workers, needs_decoder.size))
            dec_obs[needs_decoder] = np.concatenate(self.pool.map(decode_worker, parts))
        return dec_obs

    def _sample(self, batch: list):
        return self.pool.map_async(sample_worker, [task for _, task in batch])

    def process_batches(self, batches: list):
        '''
            Runs batches of tasks, sampling each batch in the CPU workers while
            the GPU works on the one before it.

            Parameters:
                batches (list[list]): batches of (task index, TaskArgs) pairs

            Yields:
                (task indices, counts and statistics): one pair per batch. The
                    batched predecoder's fire counts are only known for a whole
                    batch, so a batch's tasks are checkpointed together.
        '''
        yield from overlap_batches(batches, self._sample, self._process_samples)

    def _process_samples(self, batch: list, samples: list, sampling_seconds: float):
        '''
            Predecodes and decodes a batch's samples.

            Parameters:
                sampling_seconds (float): how long the batch's samples were
                    waited for, i.e. the sampling not hidden behind the
                    previous batch's GPU work
        '''
        dets = np.concatenate([s[0] for s in samples])
        obs = np.concatenate([s[1] for s in samples])
        sampled = time.perf_counter()
        extra = {}

        if self.has_predecoder:
            # With a CUDA-Q decoder behind it, the "arqade" decoder also
            # decodes the shots it couldn't resolve, so its time counts as
            # predecoding
            decoded = self.gpu.decode_batch(dets)
            predictions = (np.asarray(decoded.result) > 0.5).astype(np.uint8)
            complex_mask = ~np.asarray(decoded.batch_opt_results["predecoded"], dtype=bool)
            residual_weight = np.asarray(decoded.batch_opt_results["residual_weight"])
            extra["fire_counts"] = np.asarray(decoded.batch_opt_results["fire_counts"]).tolist()
            pre_obs = predictions
            predecoded = time.perf_counter()
            if self.paired:
                # The decoder alone, on every shot with detection events
                dec_obs = self._decode(dets, dets.any(axis=1))
                extra.update(tally_paired(complex_mask, pre_obs, dec_obs, obs))
            elif self.decoder_impl == "cudaq":
                dec_obs = predictions
            else:
                dec_obs = self._decode(dets, complex_mask)
        else:
            # Without a predecoder, every shot with detection events needs the decoder
            complex_mask, pre_obs = dets.any(axis=1), np.zeros_like(obs)
            residual_weight = self.inst.layout.tracked_detectors(dets).sum(axis=1)
            predecoded = time.perf_counter()
            dec_obs = self._decode(dets, complex_mask)

        if self.debug:
            self._dump_failures(batch, samples, dets, obs, complex_mask, pre_obs)

        decoded_time = time.perf_counter()

        stats = {**tally_ler(complex_mask, pre_obs, dec_obs, obs, self.has_predecoder),
                 **shot_stats(self.inst.layout.tracked_detectors(dets), obs, complex_mask,
                              residual_weight),
                 **phase_seconds(sampling_seconds, predecoded - sampled, decoded_time - predecoded),
                 **extra}
        return [index for index, _ in batch], stats

    def _dump_failures(self, batch, samples, dets, obs, complex_mask, pre_obs):
        wrong = np.flatnonzero(~complex_mask & np.any(pre_obs != obs, axis=1))
        if not wrong.size:
            return
        shot_ids = np.concatenate([task.first_shot + np.arange(task.num_shots)
                                   for _, task in batch])
        errs = np.concatenate([s[2] for s in samples])
        _, cpu_pre_obs, _, failures = predecode_chunk(self.debug_state.predecoder, self.inst,
                                                   dets[wrong], obs[wrong], True)
        dump_failures(self.debug_state, failures, shot_ids[wrong], errs[wrong], obs[wrong],
                      cpu_pre_obs)

def resolve_decoder_impl(engine: str, decoder_name: str, decoder_impl: str):
    '''
        The decoder implementation a run uses ("cpu" or "cudaq"), given the
        requested one (`DECODER_IMPLS`).
    '''
    if engine == "cpu":
        if decoder_impl == "cudaq":
            raise ConfigError("CUDA-Q QEC decoders (--decoder_impl cudaq) need --engine gpu")
        return "cpu"
    if decoder_impl == "auto":
        # PyMatching on the CPU is faster than CUDA-Q QEC's PyMatching
        return "cpu" if decoder_name == "mwpm" else "cudaq"
    return decoder_impl

def run_ler(config, parts: tuple, point_subdir: str = "", num_stages_removed: int = 0,
            extra_settings: dict | None = None, paired: bool = False,
            result_stem: str = "ler", stop=None, extra_results=None):
    '''
        Runs an LER experiment: every (instance, error rate) point of
        `config`, writing each point's results to
        `<output_dir>/<code_name>/<parts...>/[[n,k,d]]/e=<p>/<point_subdir>/<result_stem>_<sim_id>.json`.

        Parameters:
            config (SimConfig): the run's settings. Its options are
                "predecoder", "hardware" and "decoder", and `ENGINE_OPTION_KEYS`.
            parts (tuple[str]): the experiment's subdirectories above the
                instance, e.g. the decoder, predecoder and noise model
            point_subdir (str): a subdirectory of each point's directory, or ""
            num_stages_removed (int): stages to remove from the end of hardware
                Arqade's pipeline (see `CodeInstance.load_pipeline`)
            extra_settings (dict | None): more of what determines a point's
                results, recorded with them (a results file or checkpoint
                is only reused by a run with the same settings)
            paired (bool): whether the decoder also runs on the shots the
                predecoder resolves, adding the counts of `tally_paired`
                (`PAIRED_COUNTS`) to the statistics
            result_stem (str): the results file's name, before the sim ID
            stop (Callable[[dict], bool] | None): given a point's summed
                statistics so far, whether it has run enough; its results then
                count the shots run so far (see `runner.run_tasks`)
            extra_results (Callable[[dict, int], dict] | None): more results,
                given a point's summed statistics and the number of shots run
    '''
    options = config.options
    engine = options["engine"]
    predecoder_name = options["predecoder"]
    hardware = options["hardware"]
    decoder_name = options["decoder"]
    decoder_impl = resolve_decoder_impl(engine, decoder_name, options["decoder_impl"])
    num_workers = config.num_workers or cpu_count()

    if engine == "gpu" and (predecoder_name == "Pinball"
                            or (predecoder_name == "Arqade" and not hardware)):
        raise ConfigError("the GPU engine runs only hardware Arqade or no predecoder; "
                          "use --engine cpu for Pinball or software Arqade")

    settings = {"predecoder": predecoder_name, "hardware": hardware, "decoder": decoder_name,
                "decoder_impl": decoder_impl, **(extra_settings or {})}
    description = (f"predecoder: {predecoder_name}, hardware: {hardware}, "
                   f"decoder: {decoder_name} ({decoder_impl}), engine: {engine}")
    inst, l1 = None, None
    for point in points(config, parts, settings, result_stem, point_subdir, description,
                        num_workers):
        # The CPU engine's workers run the CPU predecoder, built once per
        # instance. Depending on hardware or software predecoding, Arqade
        # orders its checks by pipeline stages or only by check class.
        if engine == "cpu" and point.inst is not inst:
            l1 = point.inst.load_predecoder(predecoder_name, hardware, debug=DEBUG_PREDECODER,
                                            num_stages_removed=num_stages_removed)
        inst = point.inst

        # The compiled predecoder labels the fire counts, which only the GPU
        # engine's batched predecoder records
        tables = None
        if engine == "cpu":
            progress = run_tasks(sim, point.task_args, num_workers, point.progress,
                                 point.checkpoint.save, config.checkpoint_interval_s,
                                 initializer=init_worker,
                                 initargs=(inst, point.circuit, l1, decoder_name,
                                           DEBUG_PREDECODER and l1 is not None, paired),
                                 stop=stop)
        else:
            with GpuEngine(inst, point.circuit, predecoder_name, decoder_name, decoder_impl,
                           options, num_workers, num_stages_removed, paired) as gpu:
                progress = run_batches(gpu.process_batches, point.task_args, point.task_shots,
                                       options["chunk_shots"], point.progress,
                                       point.checkpoint.save, config.checkpoint_interval_s,
                                       stop)
                tables = gpu.tables

        stats = {**dict.fromkeys(LER_COUNTS + (PAIRED_COUNTS if paired else ()), 0),
                 **progress.stats}
        num_l1_errors, num_l2_errors = stats["num_l1_errors"], stats["num_l2_errors"]
        num_l1_shots, num_l2_shots = stats["num_l1_shots"], stats["num_l2_shots"]
        # The shots run: all of them, unless `stop` ended the point early
        num_shots = num_l1_shots + num_l2_shots
        logical_error_rate = (num_l1_errors + num_l2_errors) / num_shots

        results = {
            "logical_error_rate": logical_error_rate,
            "num_shots": num_shots,
            "num_l1_errors": num_l1_errors,
            "num_l2_errors": num_l2_errors,
            "num_l1_shots": num_l1_shots,
            "num_l2_shots": num_l2_shots,
            "num_undetectable_errors": stats.get("num_undetectable_errors", 0),
            "engine": engine,
        }

        # Predecoder statistics: a summary in the results file, and the full
        # arrays (histograms, fire counts) in a separate detail file
        if predecoder_name != "None":
            results["predecoder"], detail = summarize(stats, num_shots, tables)
            point.detail_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(point.detail_file, **detail)

        if extra_results is not None:
            results.update(extra_results(stats, num_shots))

        print(f"# Shots = {num_shots}, Logical Error Rate = {logical_error_rate}, " +
              f"Coverage (%) = {(num_l1_shots / num_shots) * 100}, " +
              f"# Total L1 errors = {num_l1_errors}, # Total L2 errors = {num_l2_errors}, " +
              f"# Total L1 shots = {num_l1_shots}, # Total L2 shots: {num_l2_shots}\n")

        point.finish(results)

def add_engine_arguments(parser):
    '''
        Adds the engine options (`ENGINE_OPTION_KEYS`) to an experiment's
        argument parser.
    '''
    parser.add_argument("--engine", choices=ENGINES, default="cpu",
                        help="Simulate on the CPU, or with the predecoder (and BP decoders) "
                             "on a GPU")
    parser.add_argument("--decoder_impl", choices=DECODER_IMPLS, default="auto",
                        help="Implementation of the decoder: the CPU libraries or CUDA-Q QEC "
                             "(GPU engine only); auto uses CUDA-Q QEC for the BP decoders on "
                             "the GPU engine")
    parser.add_argument("--chunk_shots", type=int, default=DEFAULT_GPU_BATCH_SHOTS,
                        help="GPU engine: shots predecoded at a time")
    parser.add_argument("--device", type=int, default=0, help="GPU engine: the GPU to use")
    parser.add_argument("--array_module", choices=["cupy", "numpy"], default="cupy",
                        help="GPU engine: run the batched predecoder on the GPU (cupy) or, "
                             "for testing, the CPU (numpy)")
    parser.add_argument("--cuda_graph_shots", type=int, default=None,
                        help="GPU engine with cupy: shots per replay of the predecoder's CUDA "
                             "graph (default: the predecoder's own); 0 runs it without a graph")
    parser.add_argument("--bp_batch_size", type=int, default=None,
                        help="GPU engine with CUDA-Q QEC BP decoders: shots BP decodes at once "
                             "(default: the decoder's own, `RELAY_BP_BATCH_SIZE` or "
                             "`BPOSD_BP_BATCH_SIZE`). Large decoding graphs need smaller batches "
                             "to fit in GPU memory; the batch size changes speed, not results")
