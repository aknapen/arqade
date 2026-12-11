'''
    Vine codes, with their published syndrome measurement circuits.

    Every instance's circuits live under `instances/`:

        instances/<group>/n<n>_k<k>_d<d>/
            basisX.stim    X-basis memory experiment
            basisZ.stim    Z-basis memory experiment (not for every instance)
            published_basisX.stim
                           the published circuit `basisX.stim` was made from,
                           where it is not the published circuit itself

    `group` is the vine sequence that builds the instance (1S2W4S3, 1S2WW4S3
    or 1SENES3). Most circuits are as published: both bases, 5 (d = 3, 5) or
    7 (d = 7) SM rounds, and uniform noise at p = 1e-3. The two circuits drawn
    in the paper's figures, 1S2W4S3 [[435,6,10]] (Fig. 5d) and 1SENES3
    [[83,4,5]] (Fig. 11, with reduced routing), were published as X-basis
    memory experiments of two SM rounds without noise; their `basisX.stim`
    repeats those rounds to run d rounds (`repeat_figure_circuits`, which also
    says how). Stored noise is replaced by the noise model an experiment asks
    for.

    The circuits move qubits with CXSWAP, CZSWAP and SWAP gates, so the data
    qubits are tracked tick by tick (see `arqade.codes.stim_circuit_code`).
    Nothing but the circuits is stored: the parity check matrices are read off
    the first round of check measurements of the X-basis circuit, and the
    logical operators off each circuit's observables. A round measures all of
    its checks together, so detectors are placed in SM rounds by the
    measurement layer they read.
'''

import re
from dataclasses import dataclass
from pathlib import Path

import stim
from qldpc.objects import Pauli

from arqade.codes.stim_circuit_code import (MEMORY_FILE, StimCircuitCode,
                                            derive_checks, measurement_rounds,
                                            observable_supports, repeat_rounds)

__all__ = ["INSTANCES_DIR", "InstanceInfo", "VineCode", "instances", "find_instance",
           "load_circuit", "get_code_and_circuits", "repeat_figure_circuits"]

INSTANCES_DIR = Path(__file__).resolve().parent / "instances"

_INSTANCE_DIR = re.compile(r"^n(\d+)_k(\d+)_d(\d+)$")

# The published circuit an instance's X-basis circuit was made from, if it was
PUBLISHED_FILE = "published_basisX.stim"


@dataclass(frozen=True, order=True)
class InstanceInfo:
    '''
        One published vine code instance.

        Attributes:
            n (int): number of data qubits
            k (int): number of logical qubits
            d (int): code distance
            group (str): the vine sequence building it, or the paper figure
                         its circuit is drawn in
    '''
    n: int
    k: int
    d: int
    group: str

    @property
    def params(self):
        return (self.n, self.k, self.d)

    @property
    def directory(self):
        return INSTANCES_DIR / self.group / f"n{self.n}_k{self.k}_d{self.d}"

    @property
    def errors(self):
        '''The types of Pauli error the instance has circuits for.'''
        return [error for error, name in MEMORY_FILE.items() if (self.directory / name).is_file()]

    def __str__(self):
        return f"vine code [[{self.n},{self.k},{self.d}]] ({self.group})"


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
    raise NotImplementedError(f"no vine code [[{n},{k},{d}]]. Available: {listing}")


def load_circuit(info: InstanceInfo, error: Pauli):
    '''
        An instance's syndrome measurement circuit, as stored (with its own
        noise, if any).

        Parameters:
            info (InstanceInfo): the instance
            error (Pauli): the type of Pauli error the circuit models, i.e.
                Pauli.Z for the X-basis memory experiment and Pauli.X for the
                Z-basis one

        Raises:
            FileNotFoundError: if that circuit was not published
    '''
    path = info.directory / MEMORY_FILE[error]
    if not path.is_file():
        raise FileNotFoundError(f"{info}: no {MEMORY_FILE[error]} was published")
    return stim.Circuit.from_file(path)


class VineCode(StimCircuitCode):
    '''
        A published vine code instance, and the circuits it describes (see
        `StimCircuitCode`).

        Attributes:
            info (InstanceInfo): which instance this is
    '''
    def __init__(self, info: InstanceInfo, circuits: dict[Pauli, stim.Circuit] | None = None):
        '''
            Parameters:
                info (InstanceInfo): the instance
                circuits (dict[Pauli, stim.Circuit] | None): the instance's
                    circuits, e.g. with noise applied, keyed by the type of
                    Pauli error each models. Defaults to the stored circuits.
        '''
        self.info = info
        stored = {error: load_circuit(info, error) for error in info.errors}
        hx, hz = derive_checks(stored[Pauli.Z], info.n)
        logical_ops = {Pauli.X: observable_supports(stored[Pauli.Z], info.n)}
        if Pauli.X in stored:
            logical_ops[Pauli.Z] = observable_supports(stored[Pauli.X], info.n)
        if len(logical_ops[Pauli.X]) != info.k:
            raise ValueError(f"{info}: the circuit has {len(logical_ops[Pauli.X])} observables")
        super().__init__(str(info), hx, hz, logical_ops,
                         circuits if circuits is not None else stored)

    def _detector_rounds(self, circuit: stim.Circuit):
        return measurement_rounds(circuit, self.num_qubits)


def get_code_and_circuits(params: tuple[int, int, int], p: float, noise_model: str):
    '''
        Loads a published instance and applies a noise model to its circuits.

        Parameters:
            params (tuple[int,int,int]): (n, k, d)
            p (float): physical error rate
            noise_model (str): a name `arqade.noise_models.make_noise_model`
                               accepts

        Returns:
            (tuple): the `VineCode` and its noisy circuits, keyed by the type
                     of Pauli error each models (only Pauli.Z for instances
                     published as an X-basis memory experiment alone)
    '''
    from arqade.noise_models import make_noise_model

    info = find_instance(params)
    model = make_noise_model(noise_model, p)
    circuits = {error: model.noisy_circuit(load_circuit(info, error).without_noise())
                for error in info.errors}
    return VineCode(info, circuits), circuits


def repeat_figure_circuits(write: bool = True):
    '''
        Makes each figure instance's `basisX.stim` from its published
        two-round circuit (`published_basisX.stim`), repeated to run d SM
        rounds with `arqade.codes.stim_circuit_code.repeat_rounds`: the two
        published rounds are repeated as they are and the detectors rebuilt.

        The published Fig. 5d circuit (1S2W4S3 [[435,6,10]]) ends its two
        rounds with data qubit 14 parked on routing qubit 837, which it swaps
        with at the end of the second round; every repeated pair of rounds
        starts by swapping them back. The Fig. 11 circuit (1SENES3 [[83,4,5]])
        needs nothing of the sort.

        Parameters:
            write (bool): write the circuits to the instances' directories

        Returns:
            dict[InstanceInfo, stim.Circuit]: the repeated circuits
    '''
    repeated = {}
    for info in instances():
        published = info.directory / PUBLISHED_FILE
        if published.is_file():
            circuit = repeat_rounds(stim.Circuit.from_file(published), info.n, info.d)
            repeated[info] = circuit
            if write:
                circuit.to_file(info.directory / MEMORY_FILE[Pauli.Z])
    return repeated
