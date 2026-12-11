'''
    Directional codes, with their published syndrome measurement circuits.

    Every instance's circuit lives under `instances/`:

        instances/<word>/n<n>_k<k>_d<d>/
            basisX.stim      X-basis memory experiment, d SM rounds
            instance.json    where it came from: the word, the lattice vectors
                             v1 and v2 that define the instance, the layout
                             number, and the published file

    `word` is the directional word that schedules the circuit (NEEEN,
    NNEENN, NNEEENN or NNEEEENN, of check weight 5 to 8). Only X-basis
    memory experiments were published. The circuits were published at six
    physical error rates (p = 10^-2 to 10^-3) under SI1000 noise and are
    otherwise identical, so the p = 1e-3 copy is stored; its noise is replaced
    by the noise model an experiment asks for.

    The circuits are compiled to ISWAP and single-qubit rotations. ISWAPs
    exchange their qubits' states, so the data qubits are tracked tick by
    tick (see `arqade.codes.stim_circuit_code`); the data qubits are the
    qubits measured only at the end, together with the last round's checks.
    Since the rotations keep changing each qubit's Pauli frame, a check's
    type cannot be read off the Paulis that measure it: the parity check
    matrices are read off the detectors instead (`checks_from_detectors`),
    and detectors are matched to checks by their support alone. Detectors are
    placed in SM rounds by the measurement layer they read.
'''

import json
import re
from dataclasses import dataclass
from pathlib import Path

import stim
from qldpc.objects import Pauli

from arqade.codes.stim_circuit_code import (MEMORY_FILE, StimCircuitCode,
                                            checks_from_detectors, measurement_rounds,
                                            observable_supports)

__all__ = ["INSTANCES_DIR", "InstanceInfo", "DirectionalCode", "instances", "find_instance",
           "load_circuit", "get_code_and_circuits"]

INSTANCES_DIR = Path(__file__).resolve().parent / "instances"

_INSTANCE_DIR = re.compile(r"^n(\d+)_k(\d+)_d(\d+)$")


@dataclass(frozen=True, order=True)
class InstanceInfo:
    '''
        One published directional code instance.

        Attributes:
            n (int): number of data qubits
            k (int): number of logical qubits
            d (int): code distance, and the number of SM rounds its circuit runs
            word (str): the directional word scheduling the circuit
    '''
    n: int
    k: int
    d: int
    word: str

    @property
    def params(self):
        return (self.n, self.k, self.d)

    @property
    def directory(self):
        return INSTANCES_DIR / self.word / f"n{self.n}_k{self.k}_d{self.d}"

    @property
    def errors(self):
        '''The types of Pauli error the instance has circuits for.'''
        return [error for error, name in MEMORY_FILE.items() if (self.directory / name).is_file()]

    @property
    def metadata(self):
        '''The instance's `instance.json`: lattice vectors, layout and source file.'''
        with open(self.directory / "instance.json") as f:
            return json.load(f)

    def __str__(self):
        return f"directional code [[{self.n},{self.k},{self.d}]] ({self.word})"


def instances():
    '''
        The published instances, found by scanning `INSTANCES_DIR`.

        Returns:
            list[InstanceInfo]: sorted by n, k, d
    '''
    found = []
    for directory in INSTANCES_DIR.glob("*/n*_k*_d*"):
        match = _INSTANCE_DIR.match(directory.name)
        if match and directory.is_dir():
            found.append(InstanceInfo(*(int(g) for g in match.groups()), directory.parent.name))
    return sorted(found)


def find_instance(params: tuple[int, int, int]):
    '''
        The instance with these [[n,k,d]] parameters.

        Raises:
            NotImplementedError: if there is no such instance
    '''
    available = instances()
    for info in available:
        if info.params == tuple(params):
            return info
    n, k, d = params
    listing = ", ".join(f"[[{i.n},{i.k},{i.d}]]" for i in available)
    raise NotImplementedError(f"no directional code [[{n},{k},{d}]]. Available: {listing}")


def load_circuit(info: InstanceInfo, error: Pauli):
    '''
        An instance's syndrome measurement circuit, as stored (with its own
        noise).

        Parameters:
            info (InstanceInfo): the instance
            error (Pauli): the type of Pauli error the circuit models, i.e.
                Pauli.Z for the X-basis memory experiment (the only one
                published)

        Raises:
            FileNotFoundError: if that circuit was not published
    '''
    path = info.directory / MEMORY_FILE[error]
    if not path.is_file():
        raise FileNotFoundError(f"{info}: no {MEMORY_FILE[error]} was published")
    return stim.Circuit.from_file(path)


class DirectionalCode(StimCircuitCode):
    '''
        A published directional code instance, and the circuit it describes
        (see `StimCircuitCode`). Only the X-type logical operators are known,
        since only the X-basis memory experiment was published.

        Attributes:
            info (InstanceInfo): which instance this is
    '''
    # The circuits' rotations keep changing the Pauli frame
    _match_by_support = True

    def __init__(self, info: InstanceInfo, circuits: dict[Pauli, stim.Circuit] | None = None):
        '''
            Parameters:
                info (InstanceInfo): the instance
                circuits (dict[Pauli, stim.Circuit] | None): the instance's
                    circuits, e.g. with noise applied, keyed by the type of
                    Pauli error each models. Defaults to the stored circuit.
        '''
        self.info = info
        stored = load_circuit(info, Pauli.Z).without_noise()
        hx, hz = checks_from_detectors(stored, info.n, Pauli.X)
        logical_x = observable_supports(stored, info.n)
        if len(logical_x) != info.k:
            raise ValueError(f"{info}: the circuit has {len(logical_x)} observables")
        super().__init__(str(info), hx, hz, {Pauli.X: logical_x},
                         circuits if circuits is not None else {Pauli.Z: stored})

    def _detector_rounds(self, circuit: stim.Circuit):
        return measurement_rounds(circuit, self.num_qubits)


def get_code_and_circuits(params: tuple[int, int, int], p: float, noise_model: str):
    '''
        Loads a published instance and applies a noise model to its circuit.

        Parameters:
            params (tuple[int,int,int]): (n, k, d)
            p (float): physical error rate
            noise_model (str): a name `arqade.noise_models.make_noise_model`
                               accepts

        Returns:
            (tuple): the `DirectionalCode` and its noisy circuits, keyed by the
                     type of Pauli error each models (only Pauli.Z: the X-basis
                     memory experiment)
    '''
    from arqade.noise_models import make_noise_model

    info = find_instance(params)
    model = make_noise_model(noise_model, p)
    circuits = {error: model.noisy_circuit(load_circuit(info, error).without_noise())
                for error in info.errors}
    return DirectionalCode(info, circuits), circuits
