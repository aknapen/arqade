'''
    The points of an experiment run: every (code instance, error rate) pair of
    its settings, with each point's seeded tasks, checkpoint and results file.
'''

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stim

from arqade.sim.checkpoint import Checkpoint, Progress, results_match, write_results
from arqade.sim.instance import CodeInstance
from arqade.sim.noise import apply_noise
from arqade.sim.runner import (checkpoint_path, detail_path, error_rate_key, results_dir,
                               split_tasks, task_seed)
from arqade.sim.sampling import TaskArgs

@dataclass
class Point:
    '''
        One unfinished (instance, error rate) point.

        Attributes:
            inst (CodeInstance): the code instance (the same object for every
                point of an instance)
            error_rate (float): the physical error rate
            circuit (stim.Circuit): the circuit with the point's noise applied
            task_shots (list[int]): shots per task
            task_args (list[TaskArgs]): every task, seeded by what identifies it,
                so a resumed run, or another engine, samples exactly what an
                uninterrupted run would
            settings (dict): everything that determines the point's results
            progress (Progress): the tasks finished so far (from a checkpoint)
            checkpoint (Checkpoint): where its progress is saved
            outfile (Path): its results file
            detail_file (Path): where detailed statistics (arrays too large for
                the results file) go, if the experiment has any
    '''
    inst: CodeInstance
    error_rate: float
    circuit: stim.Circuit
    task_shots: list
    task_args: list
    settings: dict
    progress: Progress
    checkpoint: Checkpoint
    outfile: Path
    detail_file: Path

    def finish(self, results: dict, indent=None):
        '''
            Writes the point's results, with its settings, and removes its
            checkpoint.
        '''
        write_results(self.outfile, results, self.settings, indent=indent)
        self.checkpoint.remove()

def points(config, parts: tuple, settings: dict, result_stem: str, point_subdir: str = "",
           description: str = "", num_workers: int | None = None):
    '''
        Yields the run's unfinished points, instance by instance. A point whose
        results file was written under the same settings is skipped (unless
        the run doesn't resume), and a point with a checkpoint resumes from it.

        Results go to
        `<output_dir>/<code_name>/<parts...>/[[n,k,d]]/e=<p>/<point_subdir>/<result_stem>_<sim_id>.json`;
        checkpoints and detail files go to the same layout under
        `<output_dir>/checkpoints/` and `<output_dir>/predecoder_detail/`.

        Parameters:
            config (SimConfig): the run's settings
            parts (tuple[str]): the experiment's subdirectories above the
                instance, e.g. the decoder and noise model
            settings (dict): the experiment's own settings that determine its
                results, recorded with them alongside the common ones
            result_stem (str): the results file's name, before the sim ID
            point_subdir (str): a subdirectory of each point's directory, or ""
            description (str): the experiment's settings, for the message
                printed at the start of each point
            num_workers (int | None): worker processes, for that message

        Yields:
            Point: each point to run
    '''
    for instance in config.instances:
        # Validate the instance and confirm its predecoder was built before
        # any work starts
        inst = CodeInstance.load(config.code_name, instance)

        for e in config.error_rates:
            name = str(Path(point_subdir, f"{result_stem}_{config.sim_id}.json"))
            outfile = results_dir(config, inst.instance, e, *parts) / name
            outfile.parent.mkdir(parents=True, exist_ok=True)

            task_shots = split_tasks(config.num_shots)
            point_settings = {
                "code_name": config.code_name, "instance": str(inst.instance),
                "error_rate": e, "noise_model": config.noise_model,
                "num_shots": config.num_shots, "num_tasks": len(task_shots),
                **settings, "seed": config.seed, "sim_id": config.sim_id,
            }
            # A build of a circuit other than the published one (e.g. with
            # routing qubits reset only) gives other results
            if inst.circuit_variant is not None:
                point_settings["circuit_variant"] = inst.circuit_variant
            # Hardware Arqade runs window masks when the instance has them
            # (`CodeInstance.resolve_window_masks`), which changes its
            # results only for circuits repeating every few rounds; recording
            # that keeps them from resuming or reusing unmasked results
            if (settings.get("predecoder", "Arqade") == "Arqade" and settings.get("hardware", True)
                    and inst.window_period > 1):
                point_settings["window_period"] = inst.window_period

            if config.resume and results_match(outfile, point_settings):
                print(f"Results for {inst.instance} at error_rate {e} already in {outfile}; "
                      f"skipping\n")
                continue

            checkpoint = Checkpoint(checkpoint_path(config, inst.instance, e, *parts, name=name),
                                    point_settings)
            progress = checkpoint.load() if config.resume else Progress()

            print(f"Code name: {config.code_name}, code parameters: {inst.instance}, " +
                  f"error_rate: {e}, syndrome_rounds: {inst.syndrome_rounds}, " +
                  f"num_shots: {config.num_shots}, num_threads: {num_workers}, " +
                  (f"{description}, " if description else "") +
                  f"output_dir: {config.output_dir}")
            if progress.completed:
                print(f"Resuming from {checkpoint.path}: {len(progress.completed)}/"
                      f"{len(task_shots)} tasks already done")

            first_shots = np.cumsum([0] + task_shots[:-1])
            task_args = [
                TaskArgs(int(first), num_shots,
                         task_seed(config.seed, *inst.instance.params, error_rate_key(e),
                                   config.sim_id, i))
                for i, (first, num_shots) in enumerate(zip(first_shots, task_shots))
            ]

            yield Point(inst, e, apply_noise(inst.circuit, config.noise_model, e), task_shots,
                        task_args, point_settings, progress, checkpoint, outfile,
                        detail_path(config, inst.instance, e, *parts,
                                    name=str(Path(name).with_suffix(".npz"))))
