'''
    The decoder_latency experiment: the distribution of the decoder's latency
    per shot, timed one shot at a time on the CPU. The decoder runs (and is
    timed) on every shot, so one run measures latency both without the
    predecoder (every shot) and with it (only the shots the predecoder passes
    on), on the same syndromes.

    Results go to
    `<output_dir>/<code_name>/<decoder>/<predecoder>/<noise_model>/[[n,k,d]]/e=<p>/latency_<sim_id>.json`.
'''

import time
from dataclasses import dataclass
from os import cpu_count

import numpy as np
import stim

from arqade.errors import ArqadeError
from arqade.predecoders import L1Predecoder
from arqade.sim.cli import ConfigError, make_parser, parse_config
from arqade.sim.constants import NS_PER_US
from arqade.sim.decoders import DECODERS, DecoderHandle, bp_iteration_budget, build_decoder
from arqade.sim.instance import PREDECODERS, CodeInstance
from arqade.sim.points import points
from arqade.sim.runner import Interrupted, run_tasks
from arqade.sim.sampling import StimSampler, TaskArgs, sample_task

# Number of untimed decodes each worker performs before measuring, so one-time
# costs (lazy initialization, cold caches) don't pollute the distribution
NUM_WARMUP_SHOTS = 100

# BP-OSD's OSD latencies (see sim) are histogrammed in bins this wide (ns),
# fine enough that each bin's lower edge is effectively the exact latency
OSD_BIN_WIDTH_NS = 1

# The latency group statistics that are histograms (sparse: the lower edge of
# a bin, or a number of BP iterations, as a string, maps to a count)
HISTOGRAMS = ("histogram", "bp_iterations", "bp_iterations_unconverged", "osd_latency")

def new_latency_group():
    '''
        Decoder latency statistics of a group of shots. "histogram" maps the
        lower edge of a latency bin (ns) to the number of shots whose decoder
        latency fell in that bin. "bp_iterations" maps a number of BP
        iterations to the number of shots that took that many, and
        "bp_iterations_unconverged" does the same for only the shots where BP
        did not converge (for BP-OSD, the shots on which OSD also ran). Both
        stay empty for MWPM. For BP-OSD, "osd_latency" maps the lower edge of
        an OSD_BIN_WIDTH_NS-wide bin to the number of OSD shots whose OSD step
        took that long; it stays empty for the other decoders. Histogram keys
        are strings, as JSON (and so checkpoints) requires.
    '''
    return {"num_shots": 0, "total_latency_ns": 0, "total_bp_iterations": 0,
            "total_osd_latency_ns": 0, **{key: {} for key in HISTOGRAMS}}

def count(histogram: dict, value: int):
    key = str(value)
    histogram[key] = histogram.get(key, 0) + 1

@dataclass
class WorkerState:
    '''
        What a worker process needs, built once per process by `init_worker`.
    '''
    inst: CodeInstance
    dem: stim.DetectorErrorModel
    predecoder: L1Predecoder | None
    decoder: DecoderHandle
    # BP-OSD only: runs its BP stage alone on a shot's detection events,
    # returning its iterations and convergence
    bp_only: object
    bin_width_ns: int

# This worker process's state (see `init_worker`)
_worker: WorkerState | None = None

def build_bp_only(decoder: DecoderHandle):
    '''
        For BP-OSD, a function that runs its BP stage alone: ldpc runs BP and
        OSD in one call, so OSD can't be timed on its own. Instead, BP alone
        is run (and timed) with BP-OSD's settings, which reproduces BP-OSD's
        BP stage, and OSD's latency is the difference. None for the other
        decoders.
    '''
    if decoder.name != "bposd":
        return None
    from ldpc.bp_decoder import BpDecoder

    stimbposd = decoder.impl
    bposd = stimbposd._bposd
    bp = BpDecoder(pcm=stimbposd._matrices.check_matrix,
                   error_channel=list(stimbposd._matrices.priors),
                   max_iter=bposd.max_iter, bp_method=bposd.bp_method,
                   ms_scaling_factor=bposd.ms_scaling_factor,
                   schedule=bposd.schedule)
    def bp_only(dets):
        bp.decode(dets)
        return bp.iter, bool(bp.converge)
    return bp_only

def init_worker(inst: CodeInstance, circuit: stim.Circuit, predecoder: L1Predecoder | None,
                decoder_name: str, bin_width_ns: int):
    global _worker
    dem = circuit.detector_error_model()
    # The decoder cannot be pickled by the multiprocessing library, so it is
    # built within each worker, configured as in the logical_error_rate
    # experiment, so latencies correspond to the decoders whose LERs were
    # measured there
    decoder = build_decoder(decoder_name, dem, inst.distance)
    _worker = WorkerState(inst, dem, predecoder, decoder, build_bp_only(decoder), bin_width_ns)

    # Warm up the decoder on shots that are not recorded
    dets, _, _ = StimSampler(dem).sample(NUM_WARMUP_SHOTS)
    for shot in dets:
        decoder.decode(shot)
        if _worker.bp_only is not None:
            _worker.bp_only(shot)

def mispredicts(preds, obs):
    '''
        Whether a shot fails: any logical observable flip predicted incorrectly.
    '''
    return bool(np.any(preds != obs))

def sim(task: TaskArgs):
    '''
        Runs one task: times the decoder on each of its shots.

        Returns:
            dict: the task's statistics (see `Progress.stats` for how they add)
    '''
    worker = _worker
    inst, predecoder, decoder, bp_only = (worker.inst, worker.predecoder, worker.decoder,
                                          worker.bp_only)
    bin_width_ns = worker.bin_width_ns

    # Decoder latencies are kept separately for the shots the predecoder
    # handled ("l1") and passed to the decoder ("l2"); without a predecoder,
    # every shot is "l2". The predecoder's own (constant) latency is not
    # included: it is added when the results are graphed. Latencies are also
    # broken down by syndrome weight (number of detection events).
    stats = {
        "num_shots": 0,
        "l1_errors": 0, # predecoder failures on the shots it handled
        "l2_errors": 0, # decoder failures on the shots passed to it
        "decoder_errors": 0, # decoder failures on every shot
        # BP-OSD shots on which BP alone did not reproduce BP-OSD's BP stage,
        # so their OSD latency is less certain (expected to stay 0)
        "osd_bp_mismatches": 0,
        "min_latency_ns": None,
        "max_latency_ns": None,
        "l1": new_latency_group(),
        "l2": new_latency_group(),
        "by_weight": {},
    }

    # Sampling happens outside the timed region. The shots are uint8, which
    # relay-bp requires and the other decoders accept.
    dets, obs, _ = sample_task(worker.dem, task)
    for shot in range(len(dets)):
        det_ids = np.flatnonzero(dets[shot])
        weight = len(det_ids)

        # The predecoder never passes all-zero syndromes to the decoder.
        # Without a predecoder, every shot goes to the decoder.
        complex_batch = predecoder is None
        if predecoder is not None and weight > 0:
            syndromes = inst.layout.to_rounds(dets[shot])
            l1_preds, complex_batch = predecoder.decode_batch(syndromes)
        elif predecoder is not None:
            # On an all-zero syndrome the predecoder predicts no flips
            l1_preds = np.zeros_like(obs[shot])

        # Only the decoder is timed
        start = time.perf_counter_ns()
        l2_preds = decoder.decode(dets[shot])
        latency_ns = time.perf_counter_ns() - start

        # Read the BP iterations of this decode outside the timed region
        if decoder.bp_info is not None:
            info = decoder.bp_info()
            bp_iterations, bp_converged = info.iterations, info.converged

        # When BP-OSD's BP stage does not converge, OSD runs. Its latency is
        # the shot's latency less that of BP alone on the same shot, which is
        # timed now, outside the decoder's timed region.
        osd_latency_ns = None
        if bp_only is not None and not bp_converged:
            start = time.perf_counter_ns()
            bp_only_iterations, bp_only_converged = bp_only(dets[shot])
            bp_latency_ns = time.perf_counter_ns() - start
            if (bp_only_iterations, bp_only_converged) != (bp_iterations, bp_converged):
                stats["osd_bp_mismatches"] += 1
            # Timing noise can make the difference slightly negative
            osd_latency_ns = max(latency_ns - bp_latency_ns, 0)

        # As in the logical_error_rate experiment, a flipped observable on an
        # all-zero syndrome (an undetectable error) is a failure
        decoder_failed = mispredicts(l2_preds, obs[shot])
        stats["decoder_errors"] += decoder_failed
        if complex_batch:
            stats["l2_errors"] += decoder_failed
        elif mispredicts(l1_preds, obs[shot]):
            stats["l1_errors"] += 1

        if stats["min_latency_ns"] is None or latency_ns < stats["min_latency_ns"]:
            stats["min_latency_ns"] = latency_ns
        if stats["max_latency_ns"] is None or latency_ns > stats["max_latency_ns"]:
            stats["max_latency_ns"] = latency_ns

        bin_ns = (latency_ns // bin_width_ns) * bin_width_ns
        group = "l2" if complex_batch else "l1"
        by_weight = stats["by_weight"].setdefault(
            str(weight), {"l1": new_latency_group(), "l2": new_latency_group()})
        for latency_group in (stats[group], by_weight[group]):
            latency_group["num_shots"] += 1
            latency_group["total_latency_ns"] += latency_ns
            count(latency_group["histogram"], bin_ns)
            if decoder.bp_info is not None:
                latency_group["total_bp_iterations"] += bp_iterations
                count(latency_group["bp_iterations"], bp_iterations)
                if not bp_converged:
                    count(latency_group["bp_iterations_unconverged"], bp_iterations)
            if osd_latency_ns is not None:
                latency_group["total_osd_latency_ns"] += osd_latency_ns
                count(latency_group["osd_latency"],
                      (osd_latency_ns // OSD_BIN_WIDTH_NS) * OSD_BIN_WIDTH_NS)

    stats["num_shots"] += len(dets)
    return stats

def summarize(stats: dict, max_bp_iterations: int | None):
    '''
        A point's results, from its summed statistics. Histograms are sorted
        numerically for readability.
    '''
    def sorted_group(group):
        return {**group, **{key: dict(sorted(group[key].items(), key=lambda kv: int(kv[0])))
                            for key in HISTOGRAMS}}

    num_shots = stats["num_shots"]
    l1, l2 = sorted_group(stats["l1"]), sorted_group(stats["l2"])
    by_weight = {w: {g: sorted_group(groups[g]) for g in ("l1", "l2")}
                 for w, groups in sorted(stats["by_weight"].items(), key=lambda kv: int(kv[0]))}
    num_l1_errors, num_l2_errors = stats["l1_errors"], stats["l2_errors"]

    return {
        "num_shots": num_shots,
        "num_l1_errors": num_l1_errors,
        "num_l2_errors": num_l2_errors,
        "num_decoder_errors": stats["decoder_errors"],
        # With the predecoder, and with the decoder alone
        "logical_error_rate": (num_l1_errors + num_l2_errors) / num_shots if num_shots else 0,
        "decoder_logical_error_rate": stats["decoder_errors"] / num_shots if num_shots else 0,
        # Decoder latency over every shot
        "mean_latency_ns": ((l1["total_latency_ns"] + l2["total_latency_ns"]) / num_shots
                            if num_shots else 0),
        "min_latency_ns": stats["min_latency_ns"],
        "max_latency_ns": stats["max_latency_ns"],
        # BP iterations per shot over every shot (None for MWPM)
        "mean_bp_iterations": ((l1["total_bp_iterations"] + l2["total_bp_iterations"]) / num_shots
                               if num_shots and max_bp_iterations is not None else None),
        "max_bp_iterations": max_bp_iterations,
        # For BP-OSD: OSD latencies are histogrammed in bins this wide, and
        # the OSD shots on which BP alone did not match BP-OSD's BP stage
        "osd_bin_width_ns": OSD_BIN_WIDTH_NS,
        "osd_bp_mismatches": stats["osd_bp_mismatches"],
        "l1": l1,
        "l2": l2,
        "by_syndrome_weight": by_weight,
    }

def print_summary(results: dict, num_shots: int):
    print(f"# Shots = {num_shots}, Mean decoder latency = {results['mean_latency_ns'] / NS_PER_US:.3f} us, " +
          f"Max decoder latency = {(results['max_latency_ns'] or 0) / NS_PER_US:.3f} us, " +
          f"Logical Error Rate = {results['logical_error_rate']} " +
          f"(decoder alone: {results['decoder_logical_error_rate']}), " +
          f"Coverage (%) = {(results['l1']['num_shots'] / num_shots) * 100}, " +
          f"# Total L1 errors = {results['num_l1_errors']}, # Total L2 errors = {results['num_l2_errors']}, " +
          f"# Total L1 shots = {results['l1']['num_shots']}, # Total L2 shots: {results['l2']['num_shots']}")
    if results["max_bp_iterations"] is not None:
        l2_shots = results["l2"]["num_shots"]
        print(f"Mean BP iterations = {results['mean_bp_iterations']:.2f} " +
              f"(L2 shots: {results['l2']['total_bp_iterations'] / l2_shots if l2_shots else 0:.2f}), " +
              f"Max BP iterations allowed = {results['max_bp_iterations']}")
    num_osd_shots = sum(sum(results[g]["osd_latency"].values()) for g in ("l1", "l2"))
    if num_osd_shots:
        total_osd_ns = sum(results[g]["total_osd_latency_ns"] for g in ("l1", "l2"))
        print(f"# OSD shots = {num_osd_shots} ({num_osd_shots / num_shots * 100:.3g}%), " +
              f"Mean OSD latency = {total_osd_ns / num_osd_shots / NS_PER_US:.3f} us")
        if results["osd_bp_mismatches"]:
            print(f"[WARNING] On {results['osd_bp_mismatches']} OSD shots, BP alone did " +
                  "not reproduce BP-OSD's BP stage, so their OSD latencies are less certain.")
    print()

def run_simulation(config):
    options = config.options
    predecoder_name, hardware, decoder_name = (options["predecoder"], options["hardware"],
                                               options["decoder"])
    bin_width_ns = options["bin_width_ns"]
    if bin_width_ns <= 0:
        raise ConfigError("histogram bin width must be positive")
    num_workers = config.num_workers or cpu_count()

    # The predecoder's latency is added when graphing, so results don't
    # depend on it and one run serves every predecoder latency. Decoders
    # running concurrently contend for shared resources (caches, memory
    # bandwidth, SMT siblings), which inflates the measured latency, so the
    # number of workers is part of what determines the results.
    settings = {"predecoder": predecoder_name, "hardware": hardware, "decoder": decoder_name,
                "bin_width_ns": bin_width_ns, "num_threads": num_workers}
    description = (f"predecoder: {predecoder_name}, hardware: {hardware}, "
                   f"decoder: {decoder_name}, bin_width_ns: {bin_width_ns}")
    inst, predecoder = None, None
    for point in points(config, (decoder_name, predecoder_name, config.noise_model), settings,
                        "latency", description=description, num_workers=num_workers):
        if point.inst is not inst:
            # Depending on hardware or software predecoding, Arqade orders
            # its checks by pipeline stages or only by check class
            predecoder = point.inst.load_predecoder(predecoder_name, hardware)
        inst = point.inst

        progress = run_tasks(sim, point.task_args, num_workers, point.progress,
                             point.checkpoint.save, config.checkpoint_interval_s,
                             initializer=init_worker,
                             initargs=(inst, point.circuit, predecoder, decoder_name,
                                       bin_width_ns))

        results = summarize(progress.stats, bp_iteration_budget(decoder_name, inst.distance))
        results["predecoder"] = predecoder_name
        # Graphing of patches sharing a decoder needs how many rounds a shot
        # (window) spans
        results["syndrome_rounds"] = inst.syndrome_rounds
        results["bin_width_ns"] = bin_width_ns
        results["num_threads"] = num_workers

        print_summary(results, config.num_shots)
        point.finish(results)

def parse_simulation_args():
    parser = make_parser(default_output_dir="stats/")
    parser.add_argument("-l1", "--predecoder",
                        help="Predecoder to simulate. The decoder alone is measured on " +
                             "the same shots, so None is only needed without a predecoder.",
                        choices=PREDECODERS, default="Arqade")
    parser.add_argument("-hw", "--hardware",
                        help="Whether to simulate hardware or software predecoding (for Arqade only)",
                        action="store_true",
                        default=True)
    parser.add_argument("-l2", "--decoder", help="Decoder to simulate", choices=DECODERS,
                        default="mwpm")
    parser.add_argument("-b", "--bin_width_ns", help="Width (ns) of the latency histogram bins",
                        type=int, default=100)
    return parse_config(parser, option_keys=("predecoder", "hardware", "decoder"),
                        optional_keys=("bin_width_ns",))

def main():
    run_simulation(parse_simulation_args())

if __name__ == "__main__":
    try:
        main()
    except Interrupted as interruption:
        # The run's progress was checkpointed; rerunning the same command resumes it
        raise SystemExit(f"[INTERRUPTED] {interruption}")
    except ArqadeError as error:
        # Arqade's own errors report a bad request or bad data on disk, not a
        # crash, so they are shown without a traceback
        raise SystemExit(f"[ERROR] {error}")
