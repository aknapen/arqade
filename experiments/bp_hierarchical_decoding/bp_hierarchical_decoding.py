'''
    The bp_hierarchical_decoding experiment: how BP-OSD fares on the shots
    hardware Arqade can't resolve ("complex") when given their original
    syndrome ("unmodified") or the syndrome Arqade leaves ("modified"). BP-OSD
    also decodes every shot Arqade resolves ("trivial"), to see how it would
    have fared without the predecoder. Runs on the CPU (stimbposd) or GPU
    (CUDA-Q QEC) engine (`arqade.sim.bp_stats`).

    Results go to
    `<output_dir>/<code_name>/<noise_model>/[[n,k,d]]/e=<p>/results_<sim_id>.json`.
'''

import numpy as np

from arqade.errors import ArqadeError
from arqade.sim.bp_stats import ENGINE_OPTION_KEYS, add_engine_arguments, run_bp_experiment
from arqade.sim.cli import make_parser, parse_config
from arqade.sim.runner import Interrupted

def _wrong(predictions, obs):
    # A shot fails if any of its logical observables is predicted incorrectly
    return np.any(predictions != obs, axis=1)

def tally(shots):
    '''
        A batch's statistics (`arqade.sim.bp_stats.BpShots`).
    '''
    complex_mask = shots.complex_mask
    trivial = ~complex_mask

    # Shots Arqade resolves keep its prediction (on a shot without detection
    # events, it predicts no flips, so a flipped observable there is an
    # undetectable logical error). The others take BP-OSD's prediction from
    # their original syndrome ("unmodified"), or Arqade's partial correction
    # combined with BP-OSD's prediction from the syndrome it leaves
    # ("modified"): the residual syndrome is what remains after the
    # primitives Arqade fired, whose observable flips are part of the
    # correction.
    trivial_errors = int((_wrong(shots.pre_obs, shots.obs) & trivial).sum())
    modified_obs = shots.residual_obs ^ shots.pre_obs
    return {
        "num_trivial_shots": int(trivial.sum()),
        "num_complex_shots": int(complex_mask.sum()),
        "logical_errors_unmodified":
            trivial_errors + int((_wrong(shots.dec_obs, shots.obs) & complex_mask).sum()),
        "logical_errors_modified":
            trivial_errors + int((_wrong(modified_obs, shots.obs) & complex_mask).sum()),
        "bp_iterations_trivial": shots.histogram(shots.iterations, trivial),
        "num_converged_trivial": int((shots.converged & trivial).sum()),
        "bp_iterations_complex_unmodified": shots.histogram(shots.iterations, complex_mask),
        "num_converged_complex_unmodified": int((shots.converged & complex_mask).sum()),
        "bp_iterations_complex_modified": shots.histogram(shots.residual_iterations,
                                                          complex_mask),
        "num_converged_complex_modified": int((shots.residual_converged & complex_mask).sum()),
    }

def summarize(stats: dict, num_shots: int, max_iterations: int):
    '''
        A point's results, from its summed statistics.
    '''
    num_trivial_shots = stats["num_trivial_shots"]
    num_complex_shots = stats["num_complex_shots"]
    num_trivial_converged = stats["num_converged_trivial"]
    num_complex_converged = {kind: stats[f"num_converged_complex_{kind}"]
                             for kind in ("unmodified", "modified")}

    trivial_convergence_rate = (100 * num_trivial_converged / num_trivial_shots
                                if num_trivial_shots else -1)
    complex_convergence_rate = {
        kind: 100 * converged / num_complex_shots if num_complex_shots else -1
        for kind, converged in num_complex_converged.items()
    }
    total_convergence_rate = {
        kind: (num_trivial_converged + converged) / (num_trivial_shots + num_complex_shots)
        for kind, converged in num_complex_converged.items()
    }

    l2_osd_calls = num_shots - (num_trivial_converged + num_complex_converged["unmodified"])
    post_l1_osd_calls = num_complex_shots - num_complex_converged["unmodified"]

    results = {
        "logical_error_rate": {
            kind: stats[f"logical_errors_{kind}"] / num_shots
            for kind in ("unmodified", "modified")
        },
        "convergence_rate": {
            "trivial": trivial_convergence_rate,
            "complex": complex_convergence_rate,
            "total": total_convergence_rate
        },
        "osd_call_reduction": (100 * (l2_osd_calls - post_l1_osd_calls) / l2_osd_calls
                               if l2_osd_calls else 0),
        "bp_iteration_distribution": {
            "trivial": stats["bp_iterations_trivial"],
            "complex": {
                "unmodified": stats["bp_iterations_complex_unmodified"],
                "modified": stats["bp_iterations_complex_modified"]
            }
        },
        "max_bp_iters": max_iterations,
    }

    rates, dists = results["convergence_rate"], results["bp_iteration_distribution"]
    print(f"Convergence Rate (Trivial): {rates['trivial']}")
    print(f"Convergence Rate (Complex, Unmodified): {rates['complex']['unmodified']}")
    print(f"Convergence Rate (Complex, Modified): {rates['complex']['modified']}")
    print(f"Convergence Rate (Total, Unmodified): {rates['total']['unmodified']}")
    print(f"Convergence Rate (Total, Modified): {rates['total']['modified']}")
    print(f"OSD Usage Reduction due to L1: {results['osd_call_reduction']}")
    print(f"Trivial BP Iteration Distribution:\n{dists['trivial']}")
    print(f"Complex BP Iteration Distribution (Unmodified):\n{dists['complex']['unmodified']}")
    print(f"Complex BP Iteration Distribution (Modified):\n{dists['complex']['modified']}")
    print(f"Logical Error Rate (Unmodified): {results['logical_error_rate']['unmodified']}")
    print(f"Logical Error Rate (Modified): {results['logical_error_rate']['modified']}")
    print()
    return results

def run_simulation(config):
    run_bp_experiment(config, (config.noise_model,), "results", tally, summarize,
                      decode_residuals=True)

def parse_simulation_args():
    parser = make_parser(default_output_dir="stats/")
    add_engine_arguments(parser)
    return parse_config(parser, optional_keys=ENGINE_OPTION_KEYS)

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
