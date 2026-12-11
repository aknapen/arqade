'''
    The noise models experiments can apply to a code's stored (noiseless)
    syndrome measurement circuit. The models themselves, and how to add one,
    are in `arqade.noise_models`.
'''

import stim

from arqade.noise_models import make_noise_model, names as noise_model_names

__all__ = ["make_noise_model", "noise_model_names", "apply_noise"]

def apply_noise(circuit: stim.Circuit, name: str, error_rate: float):
    '''
        Returns `circuit` with any existing noise replaced by the named noise
        model at `error_rate`. One noiseless circuit is stored per code
        instance, and noise is added here for each simulated error rate.
    '''
    return make_noise_model(name, error_rate).noisy_circuit(circuit.without_noise())
