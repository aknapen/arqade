'''
    Argument parsing shared by the experiment scripts: the options every
    experiment takes, read either from the command line or from a JSON
    argument file (-f).
'''

import argparse
import json
from dataclasses import dataclass, field

from arqade.codes import registry
from arqade.errors import ArqadeError
from arqade.sim.noise import noise_model_names

# Keys every JSON argument file must have, besides the experiment's own options
COMMON_JSON_KEYS = ("code_name", "code_instances", "error_rates", "noise_model",
                    "num_shots", "output_dir", "sim_id")

DEFAULT_INSTANCES = ("9,1,3",)
DEFAULT_ERROR_RATES = (0.01, 0.005, 0.001, 0.0005, 0.0001)
DEFAULT_CHECKPOINT_INTERVAL_S = 600

class ConfigError(ArqadeError):
    '''
        Raised when simulation arguments are missing or invalid.
    '''

@dataclass
class SimConfig:
    '''
        The settings of one experiment run.

        Attributes:
            code_name (str): name of the code in the registry
            instances (list[registry.Instance]): code instances to simulate
            error_rates (list[float]): physical error rates to simulate
            noise_model (str): a name from `noise_model_names()`
            num_shots (int): shots per (instance, error rate)
            output_dir (str): root of the experiment's output directory
            sim_id (int): distinguishes runs whose results are pooled
            seed (int | None): base seed for reproducible shots; None for a
                fresh random seed in every task
            resume (bool): whether to skip points whose results already exist
                and resume points from their checkpoints
            checkpoint_interval_s (float): seconds between checkpoints
            num_workers (int | None): worker processes; None for one per CPU
            options (dict): the experiment's own settings, by name
    '''
    code_name: str
    instances: list
    error_rates: list
    noise_model: str
    num_shots: int
    output_dir: str
    sim_id: int
    seed: int | None = None
    resume: bool = True
    checkpoint_interval_s: float = DEFAULT_CHECKPOINT_INTERVAL_S
    num_workers: int | None = None
    options: dict = field(default_factory=dict)

def make_parser(default_code: str = "surface_code", code_help: str = "QEC code to simulate",
                default_output_dir: str = "stats/"):
    '''
        Returns an argument parser with the options every experiment takes.
        Experiments add their own options to it before calling `parse_config`.
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--arg_file", help="Path to JSON file containing simulation arguments")
    # -c and -i come from the code registry, so the accepted codes
    # cannot drift from the codes that actually exist
    registry.add_code_arguments(parser, default_code=default_code, code_help=code_help)
    parser.add_argument("-e", "--error_rates", help="Physical error rates to simulate",
                        nargs="*", type=float)
    parser.add_argument("-m", "--noise_model", help="Noise model to use for generating errors",
                        choices=noise_model_names(), default="si1000")
    parser.add_argument("-n", "--num_shots", help="Number of Stim circuit shots to simulate",
                        type=int, default=100000)
    parser.add_argument("-o", "--output_dir", help="Output statistics directory",
                        default=default_output_dir)
    parser.add_argument("-s", "--sim_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None,
                        help="Base seed for reproducible shots (default: random)")
    parser.add_argument("--no_resume", action="store_true",
                        help="Start every point over, instead of skipping points that "
                             "already have results and resuming from checkpoints")
    parser.add_argument("--checkpoint_interval", type=float,
                        default=DEFAULT_CHECKPOINT_INTERVAL_S,
                        help="Seconds between checkpoints of a point's progress")
    parser.add_argument("-t", "--num_workers", type=int, default=None,
                        help="Number of worker processes (default: one per CPU)")
    return parser

def parse_config(parser: argparse.ArgumentParser, option_keys=(), optional_keys=(),
                 default_instances=DEFAULT_INSTANCES,
                 default_error_rates=DEFAULT_ERROR_RATES):
    '''
        Parses the command line, or the JSON argument file it names with -f.

        Parameters:
            parser (argparse.ArgumentParser): from `make_parser`, with the
                experiment's own options added
            option_keys (iterable[str]): names of the experiment's own options;
                each is read from the parsed argument of the same name, or from
                the same key in the argument file, where it is required
            optional_keys (iterable[str]): names of more of the experiment's
                options, which an argument file may leave out; those take the
                parser's default
            default_instances (iterable): instances when -i is not given
            default_error_rates (iterable[float]): error rates when -e is not given

        Returns:
            SimConfig: the run's settings
    '''
    args = parser.parse_args()
    option_keys = tuple(option_keys)
    optional_keys = tuple(optional_keys)

    if args.arg_file:
        with open(args.arg_file, "r") as f:
            sim_args = json.load(f)

        missing = [k for k in COMMON_JSON_KEYS + option_keys if k not in sim_args]
        if missing:
            raise ConfigError(f"{args.arg_file} is missing simulation arguments: "
                              f"{', '.join(missing)}")

        code, instances = registry.resolve_all(
            sim_args["code_name"], [tuple(i) for i in sim_args["code_instances"]]
        )
        config = SimConfig(code.name, instances, [float(e) for e in sim_args["error_rates"]],
                           sim_args["noise_model"], int(sim_args["num_shots"]),
                           sim_args["output_dir"], int(sim_args["sim_id"]),
                           sim_args.get("seed"), sim_args.get("resume", True),
                           float(sim_args.get("checkpoint_interval",
                                              DEFAULT_CHECKPOINT_INTERVAL_S)),
                           sim_args.get("num_workers"),
                           {**{k: sim_args[k] for k in option_keys},
                            **{k: sim_args.get(k, parser.get_default(k)) for k in optional_keys}})
    else:
        code, instances = registry.parse_code_selection(args, default_instances)
        config = SimConfig(code.name, instances, list(args.error_rates or default_error_rates),
                           args.noise_model, args.num_shots, args.output_dir, args.sim_id,
                           args.seed, not args.no_resume, args.checkpoint_interval,
                           args.num_workers,
                           {k: getattr(args, k) for k in option_keys + optional_keys})

    if config.noise_model not in noise_model_names():
        raise ConfigError(f"noise model must be one of {noise_model_names()}, "
                          f"got {config.noise_model!r}")
    if any(e < 0 for e in config.error_rates):
        raise ConfigError("negative physical error rate specified")
    if config.checkpoint_interval_s <= 0:
        raise ConfigError("checkpoint interval must be positive")
    if config.num_workers is not None and config.num_workers < 1:
        raise ConfigError("number of workers must be at least 1")

    return config
