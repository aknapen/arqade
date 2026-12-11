'''
    Sampling shots from a detector error model.
'''

from dataclasses import dataclass

import numpy as np
import stim

from arqade.sim.runner import chunk_sizes

CHUNK_SHOTS = 1024 # Number of shots sampled from the error model at a time

@dataclass
class TaskArgs:
    first_shot: int # index of the task's first shot within its point (for debugging output)
    num_shots: int
    seed: int | None

class StimSampler:
    '''
        Samples shots from a detector error model with stim.

        Parameters:
            dem (stim.DetectorErrorModel): the error model to sample from
            seed (int | None): seed for reproducible shots; None draws one from
                the operating system
            return_errors (bool): whether `sample` also returns which error
                mechanisms fired in each shot (for debugging)
    '''
    def __init__(self, dem: stim.DetectorErrorModel, seed: int | None = None,
                 return_errors: bool = False):
        self.sampler = dem.compile_sampler(seed=seed)
        self.return_errors = return_errors

    def sample(self, num_shots: int):
        '''
            Returns:
                tuple[np.ndarray, np.ndarray, np.ndarray | None]: the shots'
                    detectors (num_shots, num_detectors), observable flips
                    (num_shots, num_observables), and, with `return_errors`,
                    the error mechanisms that fired (num_shots, num_errors),
                    each as uint8; None otherwise. Error mechanism `k` is the
                    k-th error instruction of the flattened error model.
        '''
        dets, obs, errs = self.sampler.sample(num_shots, return_errors=self.return_errors)
        return (dets.astype(np.uint8), obs.astype(np.uint8),
                errs.astype(np.uint8) if errs is not None else None)

def sample_task(dem: stim.DetectorErrorModel, task: TaskArgs, return_errors: bool = False):
    '''
        Samples a task's shots. Every engine samples a task this way, so a
        seeded task gets the same shots on any of them.

        Returns:
            tuple: the shots' detectors, observable flips, and (with
                `return_errors`) error mechanisms, as for `StimSampler.sample`
    '''
    sampler = StimSampler(dem, task.seed, return_errors=return_errors)
    chunks = [sampler.sample(n) for n in chunk_sizes(task.num_shots, CHUNK_SHOTS)]
    return (np.concatenate([c[0] for c in chunks]), np.concatenate([c[1] for c in chunks]),
            np.concatenate([c[2] for c in chunks]) if return_errors else None)
