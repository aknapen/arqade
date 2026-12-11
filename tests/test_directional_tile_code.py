'''
    Tests for the directional tile codes, which load the circuits published
    with arXiv:2606.19482 (arqade/codes/directional_tile_code/instances), and
    for `CircuitLayout.placed`, which places their detectors.

    Their circuits move data qubits between qubit IDs (CXSWAP, SWAPCX) and
    measure different checks in different ticks, so the tests check that each
    detector is placed with the stabilizer it checks and the SM round it
    belongs to, for the stored circuits and for noisy ones whose moments the
    noise model split.
'''

import pickle

import numpy as np
import pytest
import stim
from qldpc.objects import Pauli

from arqade.circuit_layout import CircuitLayout, LayoutError
from arqade.codes import registry
from arqade.codes.directional_tile_code import directional_tile_code as dtc
from arqade.codes.stim_circuit_code import remove_routing_flags, routing_flags
from arqade.sim.noise import make_noise_model

# The registered code each connectivity's instances belong to
CODE_OF = {"square": "directional_tile_code", "hex": "directional_tile_code_hex"}
ALL = dtc.instances()


# --------------------------------------------------------------------------
# The instances on disk and the registry
# --------------------------------------------------------------------------

@pytest.mark.parametrize("connectivity", dtc.CONNECTIVITIES)
def test_the_registry_lists_exactly_the_instances_on_disk(connectivity):
    on_disk = {registry.Instance(*info.params) for info in dtc.instances(connectivity)}
    assert on_disk
    assert registry.spec(CODE_OF[connectivity]).instances.members == on_disk


def test_no_two_instances_of_a_registered_code_share_n_k_d():
    for connectivity in dtc.CONNECTIVITIES:
        params = [info.params for info in dtc.instances(connectivity)]
        assert len(params) == len(set(params)), connectivity


def test_an_n_k_d_published_for_both_connectivities_loads_each():
    '''[[52,10,3]] is published for both, which is why they are separate codes.'''
    square, _ = registry.spec(CODE_OF["square"]).get_code_and_circuits(
        registry.Instance(52, 10, 3), 1e-3, "si1000")
    hexagonal, _ = registry.spec(CODE_OF["hex"]).get_code_and_circuits(
        registry.Instance(52, 10, 3), 1e-3, "si1000")
    assert (square.info.connectivity, hexagonal.info.connectivity) == ("square", "hex")
    assert square.info.word != hexagonal.info.word


def test_an_unpublished_instance_is_refused():
    with pytest.raises(NotImplementedError, match="Available"):
        dtc.find_instance((53, 10, 3), "square")
    with pytest.raises(ValueError, match="connectivity"):
        dtc.instances("triangular")


# --------------------------------------------------------------------------
# Each instance's circuits agree with its matrices
# --------------------------------------------------------------------------

@pytest.mark.parametrize("info", ALL, ids=str)
def test_the_stored_circuits_measure_the_stored_code(info):
    '''
        Every detector that checks data qubits checks a row of hx or hz, the
        memory basis's stabilizers are checked in rounds 0..d, the other
        basis's in rounds 1..d-1, and each observable reads a logical operator.
    '''
    code = dtc.DirectionalTileCode(info)
    assert (code.num_qubits, code.k) == (info.n, info.k)

    for error, basis, other, checks in [(Pauli.Z, Pauli.X, Pauli.Z, code.hx),
                                        (Pauli.X, Pauli.Z, Pauli.X, code.hz)]:
        layout = code.circuit_layout(error)
        memory = layout.with_bases({basis})
        assert memory.num_slots == len(checks)
        assert memory.rounds() == list(range(info.d + 1))
        for r in memory.rounds():
            slots = [d.slot for d in memory.detectors_in_round(r)]
            assert slots == list(range(len(checks)))
        assert layout.with_bases({other}).rounds() == list(range(1, info.d))

        # Slot i of the memory basis is row i of its check matrix
        for d in memory.detectors(tracked=True):
            assert d.support == frozenset(np.flatnonzero(checks[d.slot]))

        # Each observable, as columns, is the corresponding logical operator
        logicals = code.get_logical_ops(basis)
        assert layout.num_observables == len(logicals) == info.k
        homes, columns = code._roles[error], code._columns[error]
        for i, logical in enumerate(logicals):
            read = sorted(columns[homes[-1][q]] for q in layout.observable_qubits(i))
            assert read == list(np.flatnonzero(logical))


def test_data_qubits_follow_the_swaps():
    code = dtc.DirectionalTileCode(dtc.find_instance((24, 4, 3)))
    by_tick = code.data_qubit_ids
    assert all(len(qubits) == code.num_qubits for qubits in by_tick.values())
    # Data starts where it is prepared, moves, and is measured where it ends up
    assert by_tick[0] != by_tick[5]
    circuit = code.circuits[Pauli.Z]
    final = [op for op in circuit.flattened() if stim.gate_data(op.name).produces_measurements][-1]
    assert sorted(t.value for t in final.targets_copy()) == by_tick[circuit.num_ticks]


@pytest.mark.parametrize("noise_model", ["si1000", "uniform_circuit"])
def test_the_layout_follows_ticks_the_noise_model_inserts(noise_model):
    '''
        The published square [[52,10,3]] circuits reuse qubits within a tick,
        which the noise models split into extra ticks; the data qubits and
        layout are those of the noisy circuits.
    '''
    info = dtc.find_instance((52, 10, 3), "square")
    stored = dtc.load_circuit(info, Pauli.Z, dtc.Routing.ORIGINAL)
    code, circuits = dtc.get_code_and_circuits(info.params, 1e-3, noise_model,
                                               routing=dtc.Routing.ORIGINAL)
    noisy = circuits[Pauli.Z]
    assert noisy.num_ticks > stored.num_ticks
    assert noisy.num_detectors == stored.num_detectors
    assert max(code.data_qubit_ids) == noisy.num_ticks

    layout = code.circuit_layout(Pauli.Z).with_bases({Pauli.X})
    assert layout.num_slots == code.num_checks_x
    assert layout.rounds() == list(range(info.d + 1))
    # The error model can be built (the noise model left the circuit valid)
    assert noisy.detector_error_model().num_detectors == stored.num_detectors


# --------------------------------------------------------------------------
# Routing qubits reset rather than measured
# --------------------------------------------------------------------------

def test_circuits_reset_routing_qubits_by_default():
    assert dtc.ROUTING is dtc.Routing.RESET_ONLY
    info = dtc.find_instance((52, 10, 3), "square")
    code = dtc.DirectionalTileCode(info)
    assert code.circuit_variant == "reset_only"
    assert not routing_flags(code.circuits[Pauli.Z]).any()


def test_the_module_flag_selects_the_published_circuits(monkeypatch):
    info = dtc.find_instance((24, 4, 3), "square")
    published = stim.Circuit.from_file(info.directory / "basisX.stim")
    monkeypatch.setattr(dtc, "ROUTING", dtc.Routing.ORIGINAL)
    assert dtc.load_circuit(info, Pauli.Z) == published
    code, _ = dtc.get_code_and_circuits(info.params, 1e-3, "si1000")
    assert code.circuit_variant is None
    assert routing_flags(code.circuits[Pauli.Z]).sum() == 66


@pytest.mark.parametrize("params, connectivity", [((52, 10, 3), "square"),
                                                  ((52, 10, 3), "hex"),
                                                  ((24, 4, 3), "square")], ids=str)
def test_reset_only_circuits_drop_the_flags_and_the_extra_ticks(params, connectivity):
    '''
        Without the routing measurements no moment uses a qubit twice, so the
        noise model inserts no ticks; every other detector is kept, in
        order, and the circuits stay deterministic.
    '''
    info = dtc.find_instance(params, connectivity)
    for error in (Pauli.Z, Pauli.X):
        published = dtc.load_circuit(info, error, "original").without_noise()
        reset_only = dtc.load_circuit(info, error, "reset_only").without_noise()
        flags = routing_flags(published)
        assert flags.any()
        assert reset_only.num_detectors == (~flags).sum()
        assert reset_only.num_observables == published.num_observables
        coords = published.get_detector_coordinates()
        assert list(reset_only.get_detector_coordinates().values()) == \
            [coords[d] for d in np.flatnonzero(~flags)]
        assert make_noise_model("si1000", 1e-3).noisy_circuit(reset_only).num_ticks == \
            published.num_ticks
        assert not reset_only.compile_detector_sampler().sample(64).any()

    code, circuits = dtc.get_code_and_circuits(params, 1e-3, "si1000", connectivity)
    layout = code.circuit_layout(Pauli.Z).with_bases({Pauli.X})
    assert layout.rounds() == list(range(info.d + 1))
    assert circuits[Pauli.Z].detector_error_model().num_detectors == \
        circuits[Pauli.Z].num_detectors


def test_a_routing_measurement_becomes_its_reset_or_is_dropped():
    '''
        Qubit 3 (routing) is measured and reset each round; in the second
        round the same moment re-prepares it in the X basis, so its
        measurement is dropped. The check qubit's detectors are renumbered.
    '''
    circuit = stim.Circuit('''
        R 0 1 2 3
        TICK
        CX 0 2 1 2
        TICK
        MR 2 3
        DETECTOR(0, 0, 0) rec[-2]
        DETECTOR(1, 0, 0) rec[-1]
        TICK
        CX 0 2 1 2
        TICK
        MR 2 3
        RX 3
        DETECTOR(0, 0, 1) rec[-2] rec[-4]
        DETECTOR(1, 0, 1) rec[-1]
        TICK
        M 0 1
        DETECTOR(0, 0, 2) rec[-1] rec[-2] rec[-4]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ''')
    assert routing_flags(circuit).tolist() == [False, True, False, True, False]
    assert remove_routing_flags(circuit) == stim.Circuit('''
        R 0 1 2 3
        TICK
        CX 0 2 1 2
        TICK
        MR 2
        R 3
        DETECTOR(0, 0, 0) rec[-1]
        TICK
        CX 0 2 1 2
        TICK
        MR 2
        RX 3
        DETECTOR(0, 0, 1) rec[-1] rec[-2]
        TICK
        M 0 1
        DETECTOR(0, 0, 2) rec[-1] rec[-2] rec[-3]
        OBSERVABLE_INCLUDE(0) rec[-1]
    ''')


def test_a_flag_measurement_that_feeds_other_detectors_is_refused():
    circuit = stim.Circuit('''
        R 0
        TICK
        MR 0
        DETECTOR rec[-1]
        TICK
        M 0
        DETECTOR rec[-1] rec[-2]
    ''')
    with pytest.raises(ValueError):
        remove_routing_flags(circuit)


# --------------------------------------------------------------------------
# CircuitLayout.placed
# --------------------------------------------------------------------------

# Two rounds of one Z check (qubit 2) on data qubits 0 and 1, plus a detector
# that checks ancilla 3 stays reset
_CIRCUIT = stim.Circuit('''
    R 0 1 2 3
    TICK
    CX 0 2 1 2
    TICK
    MR 2 3
    DETECTOR(0, 0, 0) rec[-2]
    DETECTOR(1, 0, 0) rec[-1]
    TICK
    CX 0 2 1 2
    TICK
    MR 2
    DETECTOR(0, 0, 1) rec[-1] rec[-3]
    TICK
    M 0 1
    DETECTOR(0, 0, 2) rec[-1] rec[-2] rec[-3]
''')
_STABILIZERS = [(Pauli.X, frozenset({0})), (Pauli.Z, frozenset({0, 1}))]
_PLACEMENT = [(0, 1), None, (1, 1), (2, 1)]


def placed():
    return CircuitLayout.placed(_CIRCUIT, _STABILIZERS, _PLACEMENT, [0, 1])


def test_a_placed_layout_puts_each_detector_where_it_is_told():
    layout = placed()
    assert [layout.locate(d) for d in range(4)] == [(0, 0), None, (1, 0), (2, 0)]
    # Slots are numbered over the tracked stabilizers only
    assert layout.num_slots == 1
    assert layout.detector(0).stabilizer == _STABILIZERS[1]
    assert layout.detector(1).basis is None and not layout.detector(1).tracked


def test_a_detector_that_checks_no_stabilizer_cannot_be_tracked():
    with pytest.raises(LayoutError, match="no stabilizer"):
        placed().with_detectors([0, 1])


def test_selecting_detectors_keeps_the_placement():
    layout = placed().with_detectors([2, 3])
    assert [layout.locate(d) for d in range(4)] == [None, None, (1, 0), (2, 0)]
    assert placed().with_bases({Pauli.Z}).num_slots == 1


def test_a_placed_layout_survives_pickling():
    # As multiprocessing workers receive it
    layout = pickle.loads(pickle.dumps(placed()))
    assert layout.locate(3) == (2, 0)
    assert layout.with_detectors(None).locate(1) is None


def test_a_placement_must_cover_every_detector():
    with pytest.raises(LayoutError, match="placed"):
        CircuitLayout.placed(_CIRCUIT, _STABILIZERS, _PLACEMENT[:-1], [0, 1])


def test_two_detectors_of_one_stabilizer_in_one_round_are_refused():
    with pytest.raises(LayoutError, match="same stabilizer"):
        CircuitLayout.placed(_CIRCUIT, _STABILIZERS, [(0, 1), None, (0, 1), (2, 1)], [0, 1])


def test_a_layout_without_a_placement_selects_detectors():
    layout = CircuitLayout.regular(_CIRCUIT, 2, [0, 1])
    assert not hasattr(layout, "_placement")
    assert layout.with_detectors([0, 1]).locate(1) == (0, 1)
