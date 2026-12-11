'''
    The logical error rate experiment: the LER of a predecoder (or none)
    followed by a decoder, on the CPU or GPU engine (`arqade.sim.ler`).
'''

from arqade.errors import ArqadeError
from arqade.sim.cli import make_parser, parse_config
from arqade.sim.decoders import DECODERS
from arqade.sim.instance import PREDECODERS
from arqade.sim.ler import ENGINE_OPTION_KEYS, add_engine_arguments, run_ler
from arqade.sim.runner import Interrupted

def run_simulation(config):
    options = config.options
    run_ler(config, (options["decoder"], options["predecoder"], config.noise_model))

def parse_simulation_args():
    parser = make_parser(default_output_dir="stats/")
    parser.add_argument("-l1", "--predecoder", help="Predecoder to simulate",
                        choices=PREDECODERS, default="Arqade")
    parser.add_argument("-hw", "--hardware",
                        help="Whether to simulate hardware or software predecoding (for Arqade only)",
                        action="store_true",
                        default=True)
    parser.add_argument("-l2", "--decoder", help="Decoder to simulate",
                        choices=DECODERS, default="mwpm")
    add_engine_arguments(parser)

    return parse_config(parser, option_keys=("predecoder", "hardware", "decoder"),
                        optional_keys=ENGINE_OPTION_KEYS)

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
