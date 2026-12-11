'''
    The osd_reduction experiment: how often BP-OSD still needs OSD (BP does
    not converge) once hardware Arqade has resolved the shots it can. BP-OSD
    decodes every shot with detection events, and its BP iterations and
    convergence are recorded separately for the shots Arqade resolves
    ("trivial", including shots without detection events) and the rest
    ("complex"). Runs on the CPU (stimbposd) or GPU (CUDA-Q QEC) engine
    (`arqade.sim.bp_stats`).

    Results go to
    `<output_dir>/<code_name>/<noise_model>/[[n,k,d]]/e=<p>/results_<sim_id>.json`.
'''

from arqade.errors import ArqadeError
from arqade.sim.bp_stats import ENGINE_OPTION_KEYS, add_engine_arguments, run_bp_experiment
from arqade.sim.cli import make_parser, parse_config
from arqade.sim.runner import Interrupted

# Deliberately 10x the latency-derived BP budget used in the other experiments:
# this experiment measures how often OSD is still needed, so BP is given the
# best chance of converging on its own before OSD runs
BP_ITER_BUDGET_SCALE = 10

def tally(shots):
    '''
        A batch's statistics (`arqade.sim.bp_stats.BpShots`).
    '''
    complex_mask = shots.complex_mask
    trivial = ~complex_mask
    return {
        "num_trivial_shots": int(trivial.sum()),
        "num_complex_shots": int(complex_mask.sum()),
        "num_converged_trivial": int((shots.converged & trivial).sum()),
        "num_converged_complex": int((shots.converged & complex_mask).sum()),
        "bp_iterations_trivial": shots.histogram(shots.iterations, trivial),
        "bp_iterations_complex": shots.histogram(shots.iterations, complex_mask),
    }

def summarize(stats: dict, num_shots: int, max_iterations: int):
    '''
        A point's results, from its summed statistics.
    '''
    num_trivial_shots = stats["num_trivial_shots"]
    num_complex_shots = stats["num_complex_shots"]
    num_trivial_converged = stats["num_converged_trivial"]
    num_complex_converged = stats["num_converged_complex"]

    trivial_convergence_rate = (100 * num_trivial_converged / num_trivial_shots
                                if num_trivial_shots else -1)
    complex_convergence_rate = (100 * num_complex_converged / num_complex_shots
                                if num_complex_shots else -1)
    total_convergence_rate = (100 * (num_trivial_converged + num_complex_converged)
                              / (num_trivial_shots + num_complex_shots))

    # Shots on which OSD runs without the predecoder, and with it
    l2_osd_calls = num_shots - (num_trivial_converged + num_complex_converged)
    post_l1_osd_calls = num_complex_shots - num_complex_converged

    results = {
        "max_bp_iters": max_iterations,
        "shot_distribution": {
            "trivial": num_trivial_shots,
            "complex": num_complex_shots,
            "total": num_shots
        },
        "convergence_distribution": {
            "trivial": num_trivial_converged,
            "complex": num_complex_converged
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
            "complex": stats["bp_iterations_complex"]
        }
    }

    print(f"Convergence Rate (Trivial): {results['convergence_rate']['trivial']}")
    print(f"Convergence Rate (Complex): {results['convergence_rate']['complex']}")
    print(f"Convergence Rate (Total): {results['convergence_rate']['total']}")
    print(f"OSD Usage Reduction due to L1: {results['osd_call_reduction']}")
    print(f"Trivial BP Iteration Distribution:\n{results['bp_iteration_distribution']['trivial']}")
    print(f"Complex BP Iteration Distribution:\n{results['bp_iteration_distribution']['complex']}")
    print()
    return results

def run_simulation(config):
    run_bp_experiment(config, (config.noise_model,), "results", tally, summarize,
                      bp_iters_scale=BP_ITER_BUDGET_SCALE)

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
