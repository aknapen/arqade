'''
    A code for testing circuit layouts (tests/test_circuit_layouts.py): the
    rotated surface code as Stim's generated memory circuits measure it, which
    declare the detectors of both bases, in an order of their own. Their
    detectors are placed by analyzing the circuits (`CircuitLayout`) rather
    than by the regular convention, and only one basis's are tracked.

    It is registered at runtime as a plugin code, with its predecoders built
    into a temporary directory.
'''

import numpy as np
import stim
from qldpc.objects import Pauli

from arqade.circuit_layout import CircuitLayout
from arqade.noise_models import make_noise_model

# Memory experiment that models each type of Pauli error: Z errors are caught
# by the X checks of the X-basis memory experiment, and vice versa
_MEMORY_BASIS = {Pauli.Z: "x", Pauli.X: "z"}

class Code:
    def __init__(self, layouts: dict[Pauli, CircuitLayout]):
        '''
            Parameters:
                layouts (dict[Pauli, CircuitLayout]): the layout of the circuit
                    modeling each type of Pauli error, describing the
                    detectors of both bases
        '''
        self.layouts = layouts
        self.data_qubit_ids = layouts[Pauli.Z].data_qubits()
        self.num_qubits = len(self.data_qubit_ids)
        self.num_checks_x = layouts[Pauli.Z].with_bases({Pauli.X}).num_slots
        self.num_checks_z = layouts[Pauli.X].with_bases({Pauli.Z}).num_slots
        # Each circuit's observable is the logical operator of its memory
        # basis, as a 0/1 vector over the data qubits
        column_of = {q: i for i, q in enumerate(self.data_qubit_ids)}
        self.logical_ops = {}
        for basis, error in [(Pauli.X, Pauli.Z), (Pauli.Z, Pauli.X)]:
            op = np.zeros((1, self.num_qubits), dtype=np.uint8)
            op[0, [column_of[q] for q in layouts[error].observable_qubits(0)]] = 1
            self.logical_ops[basis] = op

    def get_logical_ops(self, basis: Pauli):
        return self.logical_ops[basis]

    def circuit_layout(self, basis: Pauli) -> CircuitLayout:
        return self.layouts[basis]

def memory_circuit(memory: str, d: int) -> stim.Circuit:
    '''
        Stim's rotated surface code memory circuit (d rounds), flattened, with
        a TICK before the final data qubit measurement: Stim measures the data
        qubits in the tick of the last ancilla measurement, and the layout
        tells syndrome measurement rounds apart by their ticks.
    '''
    circuit = stim.Circuit.generated(f"surface_code:rotated_memory_{memory}",
                                     distance=d, rounds=d).flattened()
    final = max(i for i, op in enumerate(circuit) if op.name in ("M", "MX"))
    out = stim.Circuit()
    for i, op in enumerate(circuit):
        if i == final:
            out.append("TICK")
        out.append(op)
    return out

def get_code_and_circuits(params: tuple[int, int, int], p, noise_model):
    _, _, d = params
    model = make_noise_model(noise_model, p)
    circuits, layouts = {}, {}
    for error, memory in _MEMORY_BASIS.items():
        circuits[error] = model.noisy_circuit(memory_circuit(memory, d))
        layouts[error] = CircuitLayout(circuits[error])
    return Code(layouts), circuits
