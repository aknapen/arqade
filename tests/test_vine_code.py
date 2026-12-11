'''
    Tests for the vine codes, which load their published circuits
    (arqade/codes/vine_code/instances), and for the helpers in
    `arqade.codes.stim_circuit_code` that read a code off its circuits.

    Nothing but the circuits is stored, so the tests check that the checks
    and logical operators read off them form the code the instance's
    directory names, that both bases' circuits agree on it, and that each
    detector is placed with the stabilizer it checks and its SM round.
'''


import numpy as np
import pytest
import stim
from qldpc.objects import Pauli

from arqade.build_files import save_code
from arqade.codes import registry
from arqade.codes.stim_circuit_code import derive_checks, measurement_rounds, repeat_rounds
from arqade.sim.noise import apply_noise
from arqade.codes.vine_code import vine_code as vc
from arqade.sim.instance import CodeInstance

ALL = vc.instances()

# SM rounds each instance's circuits run: as published for the vine
# sequences, d for the figure circuits (published with 2, repeated to d)
ROUNDS = {(62, 6, 3): 5, (114, 6, 5): 5, (266, 6, 7): 7,
          (57, 9, 3): 5, (173, 9, 5): 5, (353, 9, 7): 7,
          (435, 6, 10): 10, (83, 4, 5): 5}

# Instances published as an X-basis memory experiment alone
X_BASIS_ONLY = {(435, 6, 10), (83, 4, 5)}
FIGURES = [info for info in vc.instances() if info.params in X_BASIS_ONLY]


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

def test_the_registry_lists_exactly_the_instances_on_disk():
    on_disk = {registry.Instance(*info.params) for info in ALL}
    assert on_disk == {registry.Instance(*params) for params in ROUNDS}
    assert registry.spec("vine_code").instances.members == on_disk


def test_no_two_instances_share_n_k_d():
    params = [info.params for info in ALL]
    assert len(params) == len(set(params))


def test_only_the_figure_circuits_lack_a_z_basis_circuit():
    for info in ALL:
        expected = [Pauli.Z] if info.params in X_BASIS_ONLY else [Pauli.Z, Pauli.X]
        assert info.errors == expected, info


def test_the_registry_declares_the_bases_on_disk():
    spec = registry.spec("vine_code")
    basis_of = {Pauli.Z: "X", Pauli.X: "Z"}
    for info in ALL:
        assert spec.bases_of(registry.Instance(*info.params)) == \
            {basis_of[error] for error in info.errors}, info


def test_an_unpublished_instance_is_refused():
    with pytest.raises(NotImplementedError, match="Available"):
        vc.find_instance((63, 6, 3))


# --------------------------------------------------------------------------
# Each instance's circuits describe the code its directory names
# --------------------------------------------------------------------------

@pytest.mark.parametrize("info", ALL, ids=str)
def test_the_circuits_measure_an_n_k_code(info):
    '''
        The checks commute, leave k logical qubits, and the observables read
        independent logical operators of weight at least d.
    '''
    code = vc.VineCode(info)
    assert (code.num_qubits, code.k) == (info.n, info.k)
    assert not (code.hx.astype(int) @ code.hz.T.astype(int) % 2).any()
    assert info.n - _rank(code.hx) - _rank(code.hz) == info.k

    lx = code.get_logical_ops(Pauli.X)
    assert not (lx.astype(int) @ code.hz.T % 2).any()
    assert _rank(np.vstack([code.hx, lx])) == _rank(code.hx) + info.k
    assert lx.sum(axis=1).min() >= info.d
    if Pauli.X in code.circuits:
        lz = code.get_logical_ops(Pauli.Z)
        assert not (lz.astype(int) @ code.hx.T % 2).any()
        assert lz.sum(axis=1).min() >= info.d
        # The two bases' logical operators pair up into k logical qubits
        assert _rank(lx.astype(int) @ lz.T % 2) == info.k


@pytest.mark.parametrize("info", [i for i in ALL if i.params not in X_BASIS_ONLY], ids=str)
def test_both_bases_circuits_measure_the_same_checks(info):
    code = vc.VineCode(info)
    hx, hz = derive_checks(code.circuits[Pauli.X], info.n)
    assert {tuple(row) for row in hx} == {tuple(row) for row in code.hx}
    assert {tuple(row) for row in hz} == {tuple(row) for row in code.hz}


@pytest.mark.parametrize("info", ALL, ids=str)
def test_each_detector_is_placed_with_its_check_and_round(info):
    '''
        The memory basis's checks are each checked once in every round
        0..R (R SM rounds, then the final data measurements), every other
        detector checks a qubit that routes data, and each observable reads
        its logical operator.
    '''
    code = vc.VineCode(info)
    for error in info.errors:
        basis, checks = (Pauli.X, code.hx) if error == Pauli.Z else (Pauli.Z, code.hz)
        layout = code.circuit_layout(error)
        memory = layout.with_bases({basis})
        assert memory.num_slots == len(checks)
        assert memory.rounds() == list(range(ROUNDS[info.params] + 1))
        for r in memory.rounds():
            assert [d.slot for d in memory.detectors_in_round(r)] == list(range(len(checks)))
        for d in memory.detectors(tracked=True):
            assert d.support == frozenset(np.flatnonzero(checks[d.slot]))
        untracked = [d for d in range(layout.num_detectors) if layout.locate(d) is None]
        assert len(untracked) + len(list(memory.detectors(tracked=True))) == layout.num_detectors

        homes, columns = code._roles[error], code._columns[error]
        for i, logical in enumerate(code.get_logical_ops(basis)):
            read = sorted(columns[homes[-1][q]] for q in layout.observable_qubits(i))
            assert read == list(np.flatnonzero(logical))


def test_an_x_basis_only_instance_has_no_z_circuit_or_z_logicals():
    info = vc.find_instance((83, 4, 5))
    code, circuits = vc.get_code_and_circuits(info.params, 1e-3, "si1000")
    assert list(circuits) == [Pauli.Z]
    with pytest.raises(FileNotFoundError, match="basisZ.stim"):
        vc.load_circuit(info, Pauli.X)
    with pytest.raises(ValueError, match="no Z-type logical"):
        code.get_logical_ops(Pauli.Z)


@pytest.mark.parametrize("params", [(62, 6, 3), (83, 4, 5)])
def test_the_layout_of_noisy_circuits_keeps_the_stored_rounds(params):
    info = vc.find_instance(params)
    stored = vc.VineCode(info).circuit_layout(Pauli.Z)
    code, circuits = vc.get_code_and_circuits(params, 1e-3, "si1000")
    noisy = code.circuit_layout(Pauli.Z)
    assert max(code.data_qubit_ids) == circuits[Pauli.Z].num_ticks
    assert ([noisy.locate(d) for d in range(noisy.num_detectors)] ==
            [stored.locate(d) for d in range(stored.num_detectors)])
    assert circuits[Pauli.Z].detector_error_model().num_detectors == noisy.num_detectors


def test_the_registry_builds_a_vine_code():
    code, circuits = registry.spec("vine_code").get_code_and_circuits(
        registry.Instance(57, 9, 3), 1e-3, "si1000")
    assert isinstance(code, vc.VineCode)
    assert set(circuits) == {Pauli.Z, Pauli.X}


def test_a_built_instance_gets_every_round_its_layout_places(tmp_path):
    '''
        [[57,9,3]] runs 5 SM rounds, not d = 3, so the simulator's syndrome
        buffer needs 6 rounds rather than d + 1.
    '''
    code = vc.VineCode(vc.find_instance((57, 9, 3)))
    layout = code.circuit_layout(Pauli.Z).with_bases({Pauli.X})
    directory = tmp_path / "vine_code" / "[[57,9,3]]"
    directory.mkdir(parents=True)
    save_code(directory, code.circuits[Pauli.Z], code.get_logical_ops(Pauli.X),
              code.num_checks_x, code.num_qubits, layout)
    inst = CodeInstance.load("vine_code", "57,9,3", tmp_path)
    assert inst.syndrome_rounds == ROUNDS[(57, 9, 3)] + 1


# --------------------------------------------------------------------------
# The figure circuits, repeated to d rounds
# --------------------------------------------------------------------------

def _detectors(circuit):
    '''Each detector, as the set of absolute measurement indices it reads.'''
    out, measured = [], 0
    for op in circuit.flattened():
        if stim.gate_data(op.name).produces_measurements:
            measured += len(op.targets_copy())
        elif op.name == "DETECTOR":
            out.append(frozenset(measured + t.value for t in op.targets_copy()))
    return out


def _operations(circuit):
    return [str(op) for op in circuit.flattened() if op.name not in ("DETECTOR", "TICK")]


@pytest.mark.parametrize("info", FIGURES, ids=str)
def test_repeating_the_published_rounds_once_gives_the_published_circuit(info):
    published = stim.Circuit.from_file(info.directory / vc.PUBLISHED_FILE)
    again = repeat_rounds(published, info.n, 2)
    assert _operations(again) == _operations(published)
    assert set(_detectors(again)) == set(_detectors(published))


@pytest.mark.parametrize("info", FIGURES, ids=str)
def test_the_stored_figure_circuits_are_the_published_ones_repeated(info):
    stored = vc.load_circuit(info, Pauli.Z)
    assert stored == vc.repeat_figure_circuits(write=False)[info]
    assert len(set(measurement_rounds(stored, info.n))) == info.d + 1


@pytest.mark.parametrize("info", FIGURES, ids=str)
@pytest.mark.parametrize("num_rounds", [1, 3, 4])
def test_repeated_circuits_have_deterministic_detectors(info, num_rounds):
    '''Stim refuses to build an error model for a non-deterministic detector
    or observable.'''
    published = stim.Circuit.from_file(info.directory / vc.PUBLISHED_FILE)
    circuit = repeat_rounds(published, info.n, num_rounds)
    dem = apply_noise(circuit, "si1000", 1e-3).detector_error_model()
    assert dem.num_observables == info.k


def test_the_fig_5d_data_qubit_parked_on_a_routing_qubit_is_swapped_back():
    info = vc.find_instance((435, 6, 10))
    published = stim.Circuit.from_file(info.directory / vc.PUBLISHED_FILE)
    swaps = lambda c: sum(1 for op in c.flattened() if op.name == "SWAP"
                          for pair in zip(*[iter(t.value for t in op.targets_copy())] * 2)
                          if set(pair) == {14, 837})
    assert swaps(published) == 1
    # One more per repeated pair of rounds
    assert swaps(repeat_rounds(published, info.n, 4)) == 2 + 1


# --------------------------------------------------------------------------
# Reading a code off a circuit
# --------------------------------------------------------------------------

# Data qubits 0..2, a Z check on (0, 1) read through ancilla 3 and an X check
# on 2 read through ancilla 4, which then trades places with data qubit 2
# (SWAP) and trades back in the second round; qubit 5 routes nothing and
# stays reset. Two rounds, then the data.
_CIRCUIT = stim.Circuit('''
    RX 0 1 2
    R 3 4 5
    TICK
    H 4
    TICK
    CX 0 3 1 3
    TICK
    CX 4 2
    TICK
    SWAP 4 2
    TICK
    H 2
    TICK
    M 3 2 5
    DETECTOR rec[-2]
    DETECTOR rec[-1]
    TICK
    R 3 2
    TICK
    H 2
    TICK
    CX 0 3 1 3
    TICK
    CX 2 4
    TICK
    SWAP 2 4
    TICK
    H 4
    TICK
    M 3 4
    DETECTOR rec[-1] rec[-4]
    TICK
    MX 0 1 2
    DETECTOR rec[-1] rec[-2] rec[-3]
    OBSERVABLE_INCLUDE(0) rec[-3] rec[-2] rec[-1]
''')


def test_derive_checks_reads_each_measured_check():
    hx, hz = derive_checks(_CIRCUIT, 3)
    assert hz.tolist() == [[1, 1, 0]]
    assert hx.tolist() == [[0, 0, 1]]


def test_derive_checks_refuses_a_random_measurement():
    # Ancilla 2 is measured in |+> in the first round, then checks data qubit 0
    circuit = stim.Circuit('RX 0 1\nR 2\nTICK\nH 2\nTICK\nM 2\nTICK\nR 2\nTICK\n'
                           'CX 2 0\nTICK\nM 2\nTICK\nMX 0 1')
    with pytest.raises(ValueError, match="random"):
        derive_checks(circuit, 2)


def test_measurement_rounds_counts_layers_and_puts_the_data_last():
    # Two rounds of checks, then the data measurements in a round of their own
    assert measurement_rounds(_CIRCUIT, 3) == [0, 0, 1, 2]
