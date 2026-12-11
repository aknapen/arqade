'''
    The remove_stages experiment: the LER of hardware Arqade with the last r
    stages of its pipeline removed (its trailing subset stages are always
    kept), followed by a decoder, on the CPU or GPU engine (`arqade.sim.ler`).

    Results go to
    `<output_dir>/<code_name>/<decoder>/<noise_model>/[[n,k,d]]/e=<p>/r=<r>/ler_<sim_id>.json`.
'''

from arqade.errors import ArqadeError
from arqade.sim.cli import make_parser, parse_config
from arqade.sim.decoders import DECODERS
from arqade.sim.ler import ENGINE_OPTION_KEYS, add_engine_arguments, run_ler
from arqade.sim.runner import Interrupted

def run_simulation(config):
    options = config.options
    r = options["num_stages_removed"]
    run_ler(config, (options["decoder"], config.noise_model), point_subdir=f"r={r}",
            num_stages_removed=r, extra_settings={"num_stages_removed": r})

def parse_simulation_args():
    parser = make_parser(default_output_dir="stats/")
    parser.add_argument("-r", "--num_stages_removed", type=int, default=0,
                        help="Number of pipeline stages to remove from the tail of Arqade's "
                             "pipeline (its trailing subset stages are always kept)")
    parser.add_argument("-l2", "--decoder", help="Decoder to simulate", choices=DECODERS,
                        default="mwpm")
    add_engine_arguments(parser)

    config = parse_config(parser, option_keys=("num_stages_removed", "decoder"),
                          optional_keys=ENGINE_OPTION_KEYS)
    # Stages are only removed from hardware Arqade
    config.options.update(predecoder="Arqade", hardware=True)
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
