'''
    Directional tile codes (arXiv:2606.19482), with the syndrome
    measurement circuits published alongside the paper.

    Every instance's circuits and matrices live under `instances/`:

        instances/<connectivity>/<word>/n<n>_k<k>_d<d>/
            basisX.stim, basisZ.stim    X- and Z-basis memory experiments
            hx.npy, hz.npy              parity check matrices
            logical_x.npy, logical_z.npy  logical operators (one per row)

    `connectivity` is the hardware the circuits target ("square" or "hex")
    and `word` is the directional word that schedules them. The circuits run
    d rounds of syndrome measurement. Their stored noise (uniform, p = 1e-3)
    is replaced by the noise model an experiment asks for.

    [[n,k,d]] alone does not identify an instance: [[52,10,3]] exists for
    both connectivities. So each connectivity is its own registered code:
    "directional_tile_code" is the square instances and
    "directional_tile_code_hex" the hex ones.

    The circuits shuttle qubits with CXSWAP and SWAPCX gates: a check qubit
    accumulates a data qubit's parity and trades places with it, and routing
    qubits trade places with data qubits to move them along. The role of each
    qubit (data, check or routing) therefore moves between qubit IDs during
    the circuit, so the data qubits are tracked tick by tick
    (`DirectionalTileCode.data_qubit_ids`), in the circuits as the noise
    model leaves them (see `arqade.codes.stim_circuit_code`). Detectors are
    placed in SM rounds by their coordinates (x, y, round, ...), since the
    circuits measure different checks in different ticks. A stabilizer takes
    the slot of its row in hx or hz.

    Routing qubits are prepared in |0> or |+> so that a CXSWAP acts on them as
    a SWAP. The published circuits then measure them (`MR`, `MRX`), and each
    measurement is a flag detector, often in the same moment that re-prepares
    the qubit in the other basis. Noise models split such a moment into two
    ticks, during which every other qubit idles. The paper allows resetting
    the routing qubits instead, so `ROUTING` chooses the circuits the module
    serves:

        Routing.ORIGINAL     the published circuits
        Routing.RESET_ONLY   routing qubits reset rather than measured
                             (`remove_routing_flags`): no flag detectors, and
                             every moment stays one tick (the default)
'''

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import stim
from qldpc.objects import Pauli

from arqade.codes.stim_circuit_code import (MEMORY_FILE, StimCircuitCode,
                                            remove_routing_flags)

__all__ = ["CONNECTIVITIES", "INSTANCES_DIR", "Routing", "ROUTING", "InstanceInfo",
           "DirectionalTileCode", "instances", "find_instance", "load_circuit",
           "get_code_and_circuits"]

INSTANCES_DIR = Path(__file__).resolve().parent / "instances"
CONNECTIVITIES = ("square", "hex")


class Routing(str, Enum):
    '''What the circuits do with routing qubits after each routing step.'''
    ORIGINAL = "original"  # measure them, as published (flag detectors)
    RESET_ONLY = "reset_only"  # reset them (no flag detectors)


# The routing every circuit of this module is loaded with, unless a function
# is given another. Builds record the routing of their circuits (see
# `DirectionalTileCode.circuit_variant`), so set this before building.
ROUTING = Routing.RESET_ONLY

_INSTANCE_DIR = re.compile(r"^n(\d+)_k(\d+)_d(\d+)$")


@dataclass(frozen=True, order=True)
class InstanceInfo:
    '''
        One published directional tile code instance.

        Attributes:
            connectivity (str): "square" or "hex"
            n (int): number of data qubits
            k (int): number of logical qubits
            d (int): code distance, and the number of SM rounds its circuits run
            word (str): the directional word scheduling the circuits
    '''
    connectivity: str
    n: int
    k: int
    d: int
    word: str

    @property
    def params(self):
        return (self.n, self.k, self.d)

    @property
    def directory(self):
        return INSTANCES_DIR / self.connectivity / self.word / f"n{self.n}_k{self.k}_d{self.d}"

    def __str__(self):
        return f"{self.connectivity} [[{self.n},{self.k},{self.d}]] ({self.word})"


def instances(connectivity: str | None = None):
    '''
        The published instances, found by scanning `INSTANCES_DIR`.

        Parameters:
            connectivity (str | None): only this connectivity's instances, or
                                       every instance if None

        Returns:
            list[InstanceInfo]: sorted by connectivity, then n, k, d
    '''
    if connectivity is not None and connectivity not in CONNECTIVITIES:
        raise ValueError(f"connectivity must be one of {CONNECTIVITIES}, got {connectivity!r}")
    found = []
    for directory in INSTANCES_DIR.glob("*/*/n*_k*_d*"):
        match = _INSTANCE_DIR.match(directory.name)
        conn, word = directory.parent.parent.name, directory.parent.name
        if match and directory.is_dir() and connectivity in (None, conn):
            found.append(InstanceInfo(conn, *(int(g) for g in match.groups()), word))
    return sorted(found)


def find_instance(params: tuple[int, int, int], connectivity: str = "square"):
    '''
        The instance with these [[n,k,d]] parameters on this connectivity.

        Parameters:
            params (tuple[int,int,int]): (n, k, d)
            connectivity (str): "square" or "hex"

        Raises:
            NotImplementedError: if there is no such instance
    '''
    available = instances(connectivity)
    for info in available:
        if info.params == tuple(params):
            return info
    n, k, d = params
    listing = ", ".join(f"[[{i.n},{i.k},{i.d}]]" for i in available)
    raise NotImplementedError(f"no {connectivity} directional tile code [[{n},{k},{d}]]. "
                              f"Available: {listing}")


def load_circuit(info: InstanceInfo, error: Pauli, routing: Routing | str | None = None):
    '''
        An instance's syndrome measurement circuit, with its stored noise.

        Parameters:
            info (InstanceInfo): the instance
            error (Pauli): the type of Pauli error the circuit models, i.e.
                Pauli.Z for the X-basis memory experiment and Pauli.X for the
                Z-basis one
            routing (Routing | str | None): what the circuit does with routing
                qubits; None takes `ROUTING`
    '''
    circuit = stim.Circuit.from_file(info.directory / MEMORY_FILE[error])
    if _routing(routing) is Routing.RESET_ONLY:
        circuit = remove_routing_flags(circuit)
    return circuit


def _routing(routing: Routing | str | None):
    # Read at call time, so that setting `ROUTING` takes effect
    return Routing(ROUTING if routing is None else routing)


class DirectionalTileCode(StimCircuitCode):
    '''
        A published directional tile code instance, and the circuits it
        describes (see `StimCircuitCode`). Its matrices are the stored ones,
        and its detectors are placed in SM rounds by their third coordinate.

        Attributes:
            info (InstanceInfo): which instance this is
            routing (Routing): what its circuits do with routing qubits
    '''
    def __init__(self, info: InstanceInfo, circuits: dict[Pauli, stim.Circuit] | None = None,
                 routing: Routing | str | None = None):
        '''
            Parameters:
                info (InstanceInfo): the instance
                circuits (dict[Pauli, stim.Circuit] | None): the instance's
                    circuits, e.g. with noise applied, keyed by the type of
                    Pauli error each models. Defaults to the stored circuits
                    with `routing`.
                routing (Routing | str | None): what the circuits do with
                    routing qubits; None takes `ROUTING`
        '''
        self.info = info
        self.routing = _routing(routing)
        load = lambda name: np.load(info.directory / f"{name}.npy").astype(np.uint8)
        logical_ops = {Pauli.X: load("logical_x"), Pauli.Z: load("logical_z")}
        hx, hz = load("hx"), load("hz")
        if (hx.shape[1], len(logical_ops[Pauli.X])) != (info.n, info.k):
            raise ValueError(f"{info}: the stored matrices describe "
                             f"[[{hx.shape[1]},{len(logical_ops[Pauli.X])}]]")
        if circuits is None:
            circuits = {error: load_circuit(info, error, self.routing) for error in MEMORY_FILE}
        super().__init__(str(info), hx, hz, logical_ops, circuits)

    @property
    def circuit_variant(self):
        '''How the circuits differ from the published ones (recorded by
        builds, and with their results), or None if they do not.'''
        return None if self.routing is Routing.ORIGINAL else self.routing.value

    def _detector_rounds(self, circuit: stim.Circuit):
        '''The circuits measure different checks in different ticks, so
        detectors carry their round as their third coordinate.'''
        coords = circuit.get_detector_coordinates()
        return [int(coords[det][2]) for det in range(circuit.num_detectors)]


def get_code_and_circuits(params: tuple[int, int, int], p: float, noise_model: str,
                          connectivity: str = "square", routing: Routing | str | None = None):
    '''
        Loads a published instance and applies a noise model to its circuits.

        Parameters:
            params (tuple[int,int,int]): (n, k, d)
            p (float): physical error rate
            noise_model (str): a name `arqade.noise_models.make_noise_model`
                               accepts
            connectivity (str): "square" or "hex"
            routing (Routing | str | None): what the circuits do with routing
                qubits; None takes `ROUTING`

        Returns:
            (tuple): the `DirectionalTileCode` and its noisy circuits, keyed by
                     the type of Pauli error each models
    '''
    from arqade.noise_models import make_noise_model

    info = find_instance(params, connectivity)
    routing = _routing(routing)
    model = make_noise_model(noise_model, p)
    circuits = {error: model.noisy_circuit(load_circuit(info, error, routing).without_noise())
                for error in MEMORY_FILE}
    return DirectionalTileCode(info, circuits, routing), circuits
