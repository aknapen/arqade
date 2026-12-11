'''
    The compare_logical_error_rate experiment: the LER of a predecoder followed
    by a decoder (setup A) against the decoder alone (setup B), on the same
    shots. The decoder runs on every shot with detection events, so each
    shot's outcome is known for both setups, and the LERs are compared from
    those paired outcomes (`paired_logical_error_stats`). Runs on the LER
    engines (`arqade.sim.ler`); a point can stop early, once both setups have
    failed `--max_errors` shots.

    Results go to
    `<output_dir>/<code_name>/<decoder>/<predecoder>/<noise_model>/[[n,k,d]]/e=<p>/ler_comp_<sim_id>.json`.
'''

import numpy as np

from arqade.errors import ArqadeError
from arqade.sim.cli import ConfigError, make_parser, parse_config
from arqade.sim.decoders import DECODERS
from arqade.sim.ler import ENGINE_OPTION_KEYS, add_engine_arguments, run_ler
from arqade.sim.runner import Interrupted

# Predecoders that can be compared against the decoder alone
PREDECODERS = ("Arqade", "Pinball")

def paired_logical_error_stats(n_both, n_l1_only, n_l2_only, n_shots, n_l1_shots,
                               prior=1.0, margin=1.2, cred=0.95,
                               ndraw=200_000, seed=0):
    """Compare predecoder+decoder (A) vs decoder-only (B) LERs from paired counts.

    2x2 outcome table over the shared shots:
        n_both    = n11  both setups fail        (concordant failure)
        n_l1_only = n10  only predecoder+decoder fails   (A only)
        n_l2_only = n01  only decoder-only fails          (B only)
        n00       = n_shots - n11 - n10 - n01   both succeed

    Posterior: Dirichlet on the four cell probabilities with a flat prior
    (`prior`=1.0 per cell; use 0.5 for Jeffreys). The shared p11 cell couples
    LER_A and LER_B, so the ratio interval reflects the pairing correlation.

    Returns point LERs, the LER_A/LER_B ratio and the difference LER_A-LER_B
    each with a credible interval, and the posterior probability the ratio lies
    within `margin` (the equivalence quantity).
    """
    n11, n10, n01 = int(n_both), int(n_l1_only), int(n_l2_only)
    n00 = n_shots - n11 - n10 - n01
    if n00 < 0:
        raise ValueError(f"cells ({n11},{n10},{n01}) exceed n_shots={n_shots}")

    rng = np.random.default_rng(seed)
    d = rng.dirichlet([n00 + prior, n10 + prior, n01 + prior, n11 + prior], ndraw)
    ler_A = d[:, 1] + d[:, 3]          # p10 + p11
    ler_B = d[:, 2] + d[:, 3]          # p01 + p11
    ratio = ler_A / ler_B
    diff = ler_A - ler_B

    lo, hi = (1 - cred) / 2, (1 + cred) / 2
    def ci(x): return [float(v) for v in np.quantile(x, [lo, hi])]

    r_ci = ci(ratio)
    return {
        "n_shots": int(n_shots),
        "n_l1_shots": int(n_l1_shots),
        "coverage": float(100 * (n_l1_shots / n_shots)),
        "cells": {"n11_both": n11, "n10_A_only": n10, "n01_B_only": n01},
        "discordant": n10 + n01,
        "ler_A_point": (n10 + n11) / n_shots,
        "ler_B_point": (n01 + n11) / n_shots,
        "ratio_median": float(np.median(ratio)),
        "ratio_ci": r_ci,
        "diff_median": float(np.median(diff)),
        "diff_ci": ci(diff),
        "margin": margin,
        "P_ratio_within_margin": float(np.mean((ratio > 1 / margin) & (ratio < margin))),
        "equivalent": bool(r_ci[0] > 1 / margin and r_ci[1] < margin),
    }

def setup_errors(stats: dict):
    '''
        The shots setup A (predecoder+decoder) and setup B (decoder alone)
        failed, each including those both failed.
    '''
    both = stats.get("num_errors_both", 0)
    return (stats.get("num_errors_hierarchy_only", 0) + both,
            stats.get("num_errors_decoder_only", 0) + both)

def run_simulation(config):
    options = config.options
    predecoder, decoder = options["predecoder"], options["decoder"]
    max_errors = options["max_errors"]
    if predecoder not in PREDECODERS:
        raise ConfigError(f"predecoder must be one of {PREDECODERS}, got {predecoder!r}")
    if max_errors is not None and max_errors < 1:
        raise ConfigError("--max_errors must be at least 1")

    def enough_errors(stats):
        # Both LERs (and so their ratio) are estimated from enough errors
        return max_errors is not None and min(setup_errors(stats)) >= max_errors

    def comparison(stats, num_shots):
        results = paired_logical_error_stats(stats["num_errors_both"],
                                             stats["num_errors_hierarchy_only"],
                                             stats["num_errors_decoder_only"], num_shots,
                                             stats["num_l1_shots"])
        # Results are only written once a point is finished
        results["complete"] = True
        results["stopped_on"] = "max_errors" if enough_errors(stats) else "num_shots"
        results["num_shots_requested"] = config.num_shots
        results["max_errors"] = max_errors
        print(f"# Trials where both fail = {stats['num_errors_both']}, "
              f"# Trials where {predecoder}+L2 fails = {stats['num_errors_hierarchy_only']}, "
              f"# Trials where L2-only fails = {stats['num_errors_decoder_only']}, "
              f"stopped on: {results['stopped_on']}")
        return results

    # The stopping criterion changes what a point's results hold, so it is
    # part of its settings
    run_ler(config, (decoder, predecoder, config.noise_model), paired=True,
            result_stem="ler_comp", stop=enough_errors, extra_results=comparison,
            extra_settings={"max_errors": max_errors})

def parse_simulation_args():
    parser = make_parser(default_output_dir="stats/compare_ler/")
    parser.add_argument("-l1", "--predecoder", help="Predecoder to compare against the decoder alone",
                        choices=PREDECODERS, default="Arqade")
    parser.add_argument("-hw", "--hardware",
                        help="Whether to simulate hardware or software predecoding (for Arqade only)",
                        action="store_true",
                        default=True)
    parser.add_argument("-l2", "--decoder", help="Decoder to simulate",
                        choices=DECODERS, default="mwpm")
    parser.add_argument("--max_errors", type=int, default=None,
                        help="Stop a point early once predecoder+L2 and L2-only have each "
                             "failed at least this many shots")
    add_engine_arguments(parser)

    return parse_config(parser, option_keys=("predecoder", "hardware", "decoder"),
                        optional_keys=ENGINE_OPTION_KEYS + ("max_errors",))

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
