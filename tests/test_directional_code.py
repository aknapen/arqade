'''
    Tests for the directional codes, which load their published circuits
    (arqade/codes/directional_code/instances).

    The circuits are compiled to ISWAP and single-qubit rotations and measure
    the last round's checks together with the data, so the tests check that
    the data qubits, checks and logical operators read off them form the code
    the instance's directory names, and that each detector is placed with the
    check it reads and its SM round.
'''

import numpy as np
import pytest
import stim
from qldpc.objects import Pauli

from arqade.codes import registry
from arqade.codes.directional_code import directional_code as dc
from arqade.codes.stim_circuit_code import checks_from_detectors, final_readout_size

ALL = dc.instances()

# [[n,k,d]] of each word's published instances
PUBLISHED = {
    "NEEEN": {(36, 4, 4), (72, 4, 6), (144, 4, 8)},
    "NNEENN": {(32, 6, 4), (48, 6, 4), (96, 6, 6), (128, 6, 8), (192, 6, 8)},
    "NNEEENN": {(48, 12, 4), (72, 12, 4), (144, 12, 6), (192, 12, 8), (288, 12, 8)},
    "NNEEEENN": {(64, 18, 4), (96, 18, 4), (192, 18, 6), (256, 18, 8), (384, 18, 8)},
}


def _rank(matrix):
    '''Rank over GF(2).'''
    m, rank = matrix.copy().astype(np.uint8) % 2, 0
    for column in range(m.shape[1]):
        pivots = np.flatnonzero(m[rank:, column]) + rank
        if not pivots.size:
            continue
        m[[rank, pivots[0]]] = m[[pivots[0], rank]]
        others = np.flatnonzero(m[:, column])
        m[others[others != rank]] ^= m[rank]
        rank += 1
        if rank == len(m):
            break
    return rank


# --------------------------------------------------------------------------
# The instances on disk and the registry
# --------------------------------------------------------------------------

def test_the_instances_on_disk_are_the_published_ones():
    on_disk = {}
    for info in ALL:
        on_disk.setdefault(info.word, set()).add(info.params)
    assert on_disk == PUBLISHED


def test_the_registry_lists_exactly_the_instances_on_disk():
    on_disk = {registry.Instance(*info.params) for info in ALL}
    assert len(on_disk) == len(ALL)
    assert registry.spec("directional_code").instances.members == on_disk


def test_only_the_x_basis_is_available():
    spec = registry.spec("directional_code")
    for info in ALL:
        assert info.errors == [Pauli.Z]
        assert spec.bases_of(registry.Instance(*info.params)) == {"X"}
    with pytest.raises(registry.UnsupportedBasis, match="no Z-basis"):
        spec.get_code_and_circuits(registry.Instance(36, 4, 4), 1e-3, "si1000", bases=["Z"])


def test_each_instance_records_where_it_came_from():
    for info in ALL:
        metadata = info.metadata
        assert metadata["word"] == info.word
        assert metadata["rounds"] == info.d
        assert len(metadata["v1"]) == len(metadata["v2"]) == 2


# --------------------------------------------------------------------------
# Each instance's circuit describes the code its directory names
# --------------------------------------------------------------------------

@pytest.mark.parametrize("info", ALL, ids=str)
def test_the_circuit_measures_an_n_k_code(info):
    '''
        The data qubits are those measured only at the end; the checks read
        off the detectors commute, are distinct, and leave k logical qubits;
        the observables read independent X logical operators of weight at
        least d.
    '''
    code = dc.DirectionalCode(info)
    assert final_readout_size(code.circuits[Pauli.Z]) == info.n
    assert (code.num_qubits, code.k) == (info.n, info.k)
    assert code.num_checks_x == code.num_checks_z == info.n // 2
    assert not (code.hx.astype(int) @ code.hz.T.astype(int) % 2).any()
    assert info.n - _rank(code.hx) - _rank(code.hz) == info.k
    supports = [frozenset(np.flatnonzero(row)) for row in np.vstack([code.hx, code.hz])]
    assert len(set(supports)) == len(supports)

    lx = code.get_logical_ops(Pauli.X)
    assert not (lx.astype(int) @ code.hz.T % 2).any()
    assert _rank(np.vstack([code.hx, lx])) == _rank(code.hx) + info.k
    assert lx.sum(axis=1).min() >= info.d
    with pytest.raises(ValueError, match="no Z-type logical"):
        code.get_logical_ops(Pauli.Z)


@pytest.mark.parametrize("info", ALL, ids=str)
def test_each_detector_is_placed_with_its_check_and_round(info):
    '''
        X checks are read in every round 0..d (d SM rounds, then the final
        data measurements), Z checks in rounds 1..d-1, each once per round,
        and every detector checks data.
    '''
    code = dc.DirectionalCode(info)
    layout = code.circuit_layout(Pauli.Z)
    assert all(layout.locate(d) is not None for d in range(layout.num_detectors))
    for basis, checks, rounds in [(Pauli.X, code.hx, range(info.d + 1)),
                                  (Pauli.Z, code.hz, range(1, info.d))]:
        part = layout.with_bases({basis})
        assert part.rounds() == list(rounds)
        for r in part.rounds():
            assert [d.slot for d in part.detectors_in_round(r)] == list(range(len(checks)))
        for d in part.detectors(tracked=True):
            assert d.support == frozenset(np.flatnonzero(checks[d.slot]))


def test_the_layout_of_noisy_circuits_keeps_the_stored_placement():
    info = dc.find_instance((36, 4, 4))
    stored = dc.DirectionalCode(info).circuit_layout(Pauli.Z)
    code, circuits = dc.get_code_and_circuits(info.params, 1e-3, "si1000")
    noisy = code.circuit_layout(Pauli.Z)
    assert max(code.data_qubit_ids) == circuits[Pauli.Z].num_ticks
    assert all(len(qubits) == info.n for qubits in code.data_qubit_ids.values())
    assert ([noisy.locate(d) for d in range(noisy.num_detectors)] ==
            [stored.locate(d) for d in range(stored.num_detectors)])
    assert circuits[Pauli.Z].detector_error_model().num_detectors == noisy.num_detectors


def test_the_registry_builds_a_directional_code():
    code, circuits = registry.spec("directional_code").get_code_and_circuits(
        registry.Instance(36, 4, 4), 1e-3, "si1000", bases=["X"])
    assert isinstance(code, dc.DirectionalCode)
    assert set(circuits) == {Pauli.Z}


# --------------------------------------------------------------------------
# Reading checks off detectors
# --------------------------------------------------------------------------

# Data qubits 0..3 in |+>; an X check on (0, 1) through ancilla 4 and a Z
# check on (0, 1, 2, 3) through ancilla 5, two rounds, then the data measured
# with the last round's checks. (The published circuits, whose Pauli frames
# keep changing, are covered by the tests above.)
_CIRCUIT = stim.Circuit('''
    RX 0 1 2 3
    R 4 5
    TICK
    H 4
    TICK
    CX 4 0 4 1
    TICK
    H 4
    TICK
    CX 0 5 1 5 2 5 3 5
    TICK
    M 4 5
    DETECTOR rec[-2]
    TICK
    R 4 5
    TICK
    H 4
    TICK
    CX 4 0 4 1
    TICK
    H 4
    TICK
    CX 0 5 1 5 2 5 3 5
    TICK
    M 4 5
    MX 0 1 2 3
    DETECTOR rec[-6] rec[-8]
    DETECTOR rec[-5] rec[-7]
    DETECTOR rec[-6] rec[-4] rec[-3]
    OBSERVABLE_INCLUDE(0) rec[-4] rec[-2]
''')


def test_checks_from_detectors_types_checks_by_the_first_round():
    assert final_readout_size(_CIRCUIT) == 4
    hx, hz = checks_from_detectors(_CIRCUIT, 4, Pauli.X)
    assert hx.tolist() == [[1, 1, 0, 0]]
    assert hz.tolist() == [[1, 1, 1, 1]]
    # In a Z-basis memory experiment the first-round checks would be Z checks
    hx, hz = checks_from_detectors(_CIRCUIT, 4, Pauli.Z)
    assert hz.tolist() == [[1, 1, 0, 0]]
