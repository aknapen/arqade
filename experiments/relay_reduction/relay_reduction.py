'''
    The relay_reduction experiment: how many extra Relay-BP ensembles ("relay
    legs", beyond the `RELAY_STOP_NCONV` a shot needs at least) are still run
    once hardware Arqade has resolved the shots it can. Relay-BP (the relay/
    fork of relay-bp, which reports its iterations and ensembles) decodes
    every shot with detection events, on the CPU engine (`arqade.sim.bp_stats`).

    Results go to
    `<output_dir>/<code_name>/<decoder>/<noise_model>/[[n,k,d]]/e=<p>/results_<sim_id>.json`.
'''

from arqade.errors import ArqadeError
from arqade.sim.bp_stats import run_bp_experiment
from arqade.sim.cli import make_parser, parse_config
from arqade.sim.decoders import RELAY_STOP_NCONV
from arqade.sim.runner import Interrupted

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
        "num_relay_legs_trivial": shots.relay_leg_histogram(trivial),
        "num_relay_legs_complex": shots.relay_leg_histogram(complex_mask),
    }

def extra_relay_legs(histogram: list):
    '''
        The ensembles run beyond the `RELAY_STOP_NCONV` every shot needs, over
        the shots of a relay-leg histogram.
    '''
    return sum((legs - RELAY_STOP_NCONV) * count for legs, count in enumerate(histogram)
               if legs > RELAY_STOP_NCONV)

def summarize(stats: dict, num_shots: int, max_iterations: int):
    '''
        A point's results, from its summed statistics.
    '''
    num_trivial_shots = stats["num_trivial_shots"]
    num_complex_shots = stats["num_complex_shots"]
    num_trivial_converged = stats["num_converged_trivial"]
    num_complex_converged = stats["num_converged_complex"]
    trivial_extra_relay_legs = extra_relay_legs(stats["num_relay_legs_trivial"])
    complex_extra_relay_legs = extra_relay_legs(stats["num_relay_legs_complex"])

    trivial_convergence_rate = (100 * num_trivial_converged / num_trivial_shots
                                if num_trivial_shots else -1)
    complex_convergence_rate = (100 * num_complex_converged / num_complex_shots
                                if num_complex_shots else -1)
    total_convergence_rate = (100 * (num_trivial_converged + num_complex_converged)
                              / (num_trivial_shots + num_complex_shots))

    # Extra ensembles without the predecoder, and with it
    l2_extra_relay_legs = trivial_extra_relay_legs + complex_extra_relay_legs
    post_l1_extra_relay_legs = complex_extra_relay_legs

    results = {
        "convergence_rate": {
            "trivial": trivial_convergence_rate,
            "complex": complex_convergence_rate,
            "total": total_convergence_rate
        },
        "relay_reduction": (100 * (l2_extra_relay_legs - post_l1_extra_relay_legs)
                            / l2_extra_relay_legs if l2_extra_relay_legs else 0),
        "relay_leg_distribution": {
            "trivial": stats["num_relay_legs_trivial"],
            "complex": stats["num_relay_legs_complex"]
        },
        "bp_iteration_distribution": {
            "trivial": stats["bp_iterations_trivial"],
            "complex": stats["bp_iterations_complex"]
        },
        "max_bp_iters": max_iterations,
    }

    print(f"Convergence Rate (Trivial): {results['convergence_rate']['trivial']}")
    print(f"Convergence Rate (Complex): {results['convergence_rate']['complex']}")
    print(f"Convergence Rate (Total): {results['convergence_rate']['total']}")
    print(f"Extra Relay Legs (Trivial): {trivial_extra_relay_legs}")
    print(f"Extra Relay Legs (Complex): {complex_extra_relay_legs}")
    print(f"Relay Reduction due to L1: {results['relay_reduction']}")
    print()
    return results

def run_simulation(config):
    decoder = config.options["decoder"]
    run_bp_experiment(config, (decoder, config.noise_model), "results", tally, summarize,
                      decoder=decoder)

def parse_simulation_args():
    parser = make_parser(default_output_dir="stats/")
    parser.add_argument("-l2", "--decoder", help="Type of RelayBP decoder to simulate with",
                        choices=["relaybp5"], default="relaybp5")
    config = parse_config(parser, option_keys=("decoder",))
    # Relay-BP runs on the CPU engine only
    config.options["engine"] = "cpu"
    return config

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
