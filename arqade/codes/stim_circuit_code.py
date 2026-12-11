'''
    Codes defined by published Stim syndrome measurement circuits.

    Some codes come as Stim circuits written alongside a paper rather than as
    circuits Arqade generates. Their circuits often move qubits around (e.g.
    with CXSWAP, SWAPCX, CZSWAP or SWAP gates), so the role of each qubit
    (data, check or routing) moves between qubit IDs during the circuit. This
    module holds what such codes share:

      * following qubit roles through the swapping gates (`track_roles`), so
        that the data qubits are known tick by tick;
      * resetting routing qubits instead of measuring them
        (`remove_routing_flags`), which deletes their flag detectors;
      * reading a code off its circuits: the checks the first round of
        measurements measures (`derive_checks`), the logical operators the
        observables read (`observable_supports`) and the SM round each
        detector belongs to (`measurement_rounds`);
      * `StimCircuitCode`, a code object whose circuit layouts place every
        detector by the stabilizer its detecting region checks.

    Throughout, column j of the parity check matrices and logical operators is
    the data qubit read by the j-th of the circuit's final data measurements,
    and circuits are keyed by the type of Pauli error they model: Pauli.Z for
    the X-basis memory experiment and Pauli.X for the Z-basis one.
'''

from functools import cached_property

import numpy as np
import stim
from qldpc.objects import Pauli

from arqade.circuit_layout import CircuitLayout, LayoutError

__all__ = ["MEMORY_FILE", "moments", "routing_flags", "remove_routing_flags",
           "track_roles", "final_readout_size",
           "derive_checks", "checks_from_detectors", "observable_supports",
           "measurement_rounds", "repeat_rounds", "StimCircuitCode"]

# The memory experiment that models each type of Pauli error: Z errors are
# caught by the X checks of the X-basis memory experiment, and vice versa.
MEMORY_FILE = {Pauli.Z: "basisX.stim", Pauli.X: "basisZ.stim"}

# Two-qubit gates that exchange their qubits' states (along with a CX or CZ on
# one side or the other), and so their roles
SWAPPING_GATES = {"SWAP", "CXSWAP", "SWAPCX", "CZSWAP", "SWAPCZ", "ISWAP", "ISWAP_DAG"}



def moments(circuit: stim.Circuit):
    '''The circuit's operations, split at its TICKs.'''
    split = [[]]
    for op in circuit.flattened():
        if op.name == "TICK":
            split.append([])
        else:
            split[-1].append(op)
    return split


# A resetting measurement, and the reset that leaves its qubit in the same state
_RESET_OF = {"MR": "R", "MRZ": "RZ", "MRX": "RX", "MRY": "RY"}


def routing_flags(circuit: stim.Circuit):
    '''
        Which of the circuit's detectors are routing flags: detectors whose
        detecting region is on a single qubit at every tick. They check that
        a qubit prepared only to be swapped along (e.g. a routing qubit in
        |0> or |+>, so that a CXSWAP acts as a SWAP) comes back in that
        state, and so check no stabilizer.

        Returns:
            np.ndarray: (num_detectors,) bool
    '''
    regions = circuit.without_noise().detecting_regions(targets=["D"])
    flags = np.zeros(circuit.num_detectors, dtype=bool)
    for target, region in regions.items():
        flags[target.val] = max((len(p.pauli_indices()) for p in region.values()), default=0) == 1
    return flags


def remove_routing_flags(circuit: stim.Circuit):
    '''
        The circuit with its routing qubits reset rather than measured: each
        routing flag's (`routing_flags`) resetting measurement becomes the
        reset it ends with, or is dropped where the same moment re-prepares
        the qubit anyway (e.g. `MR q` followed by `RX q`), and the flag
        detectors are deleted. Every other operation, tick and detector
        (with its coordinates) is kept, with its measurement records renumbered.

        A moment that measures a routing qubit and re-prepares it has two
        operations on that qubit, which a noise model splits into two ticks
        (while every other qubit idles); without the measurement, the moment
        stays one tick.

        Raises:
            ValueError: if a routing flag reads more than one measurement, or
                one that also feeds another detector or an observable, or one
                that does not reset its qubit
    '''
    flags = routing_flags(circuit)

    # The measurement record each flag reads, which must be its own
    flag_records, other_records = set(), set()
    num_records = detector = 0
    for op in circuit.flattened():
        gate = stim.gate_data(op.name)
        if gate.produces_measurements:
            if op.name == "MPP" or gate.is_two_qubit_gate:
                raise ValueError(f"cannot remove routing flags from a circuit with {op.name}")
            num_records += len(op.targets_copy())
        elif op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            records = {num_records + t.value for t in op.targets_copy()}
            if op.name == "DETECTOR" and flags[detector]:
                if len(records) != 1:
                    raise ValueError(f"routing flag D{detector} reads {len(records)} "
                                     f"measurements, not one")
                flag_records |= records
            else:
                other_records |= records
            detector += op.name == "DETECTOR"
    if flag_records & other_records:
        raise ValueError("a routing flag's measurement also feeds another detector or an "
                         "observable")

    out = stim.Circuit()
    old = new = detector = 0
    renumbered = {}
    for k, moment in enumerate(moments(circuit)):
        if k:
            out.append("TICK")
        for i, op in enumerate(moment):
            gate = stim.gate_data(op.name)
            if gate.produces_measurements:
                kept, reset = [], []
                for target in op.targets_copy():
                    if old in flag_records:
                        if op.name not in _RESET_OF:
                            raise ValueError(f"routing flag measurement {op.name} "
                                             f"{target.value} does not reset its qubit")
                        reprepared = {t.value for later in moment[i + 1:]
                                      if stim.gate_data(later.name).is_reset
                                      and not stim.gate_data(later.name).produces_measurements
                                      for t in later.targets_copy()}
                        if target.value not in reprepared:
                            reset.append(target)
                    else:
                        kept.append(target)
                        renumbered[old] = new
                        new += 1
                    old += 1
                if kept:
                    out.append(op.name, kept, op.gate_args_copy())
                if reset:
                    out.append(_RESET_OF[op.name], reset)
            elif op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
                is_flag = op.name == "DETECTOR" and flags[detector]
                detector += op.name == "DETECTOR"
                if not is_flag:
                    out.append(op.name, [stim.target_rec(renumbered[old + t.value] - new)
                                         for t in op.targets_copy()], op.gate_args_copy())
            else:
                out.append(op)
    return out


def _is_two_qubit_unitary(name: str):
    gate = stim.gate_data(name)
    return gate.is_two_qubit_gate and gate.is_unitary


def _follow(circuit: stim.Circuit):
    '''
        Follows each qubit's role through the circuit's swapping gates.

        Returns:
            (tuple): `homes`, where homes[t][q] is the qubit whose initial role
                qubit q holds just after tick t, and, for each measurement
                record, (qubit measured, its role, measurement layer). Layers
                are runs of measurements that no unitary two-qubit gate
                separates.
    '''
    role, homes, records = list(range(circuit.num_qubits)), [], []
    layer, measured_since_gate = 0, False
    for moment in moments(circuit):
        for op in moment:
            gate = stim.gate_data(op.name)
            if _is_two_qubit_unitary(op.name):
                layer += measured_since_gate
                measured_since_gate = False
            if op.name in SWAPPING_GATES:
                targets = [t.value for t in op.targets_copy()]
                for a, b in zip(targets[::2], targets[1::2]):
                    role[a], role[b] = role[b], role[a]
            elif _is_two_qubit_unitary(op.name) and op.name not in ("CX", "CZ"):
                # Any other gate that moves qubits would have to be tracked too
                raise ValueError(f"cannot follow qubit roles through {op.name}")
            if gate.produces_measurements:
                records += [(t.value, role[t.value], layer) for t in op.targets_copy()]
                measured_since_gate = True
        homes.append(list(role))
    return homes, records


def _data_records(records: list, num_data: int | None = None):
    '''
        The measurement records of the data qubits: the roles measured in the
        last measurement layer and never before (the other qubits measured
        then are checks measured every round).
    '''
    if not records:
        raise ValueError("the circuit measures nothing")
    last = records[-1][2]
    earlier = {role for _, role, layer in records if layer < last}
    final = [i for i, (_, role, layer) in enumerate(records)
             if layer == last and role not in earlier]
    if len({records[i][1] for i in final}) != len(final):
        raise ValueError("a data qubit is measured twice at the end of the circuit")
    if num_data is not None and len(final) != num_data:
        raise ValueError(f"expected the circuit to end by measuring its {num_data} data "
                         f"qubits, but it measures {len(final)} qubits for the first time there")
    return final


def track_roles(circuit: stim.Circuit, num_data: int):
    '''
        Follows each qubit's role through the circuit's swapping gates.

        Only the order of the swapping gates matters, so this works on the
        stored circuit and on any noisy version of it alike, but its ticks are
        those of the circuit it is given: noise models may split moments (e.g.
        to separate a qubit's reset from its measurement in the same tick).

        Parameters:
            circuit (stim.Circuit): the circuit
            num_data (int): number of data qubits: the qubits the circuit
                measures in its last measurement layer, and never before

        Returns:
            (tuple): `homes`, where homes[t][q] is the qubit whose initial role
                qubit q holds just after tick t (the moment ending at the t-th
                TICK, as stim numbers ticks), and the qubits of the final data
                measurement, in measurement order
    '''
    homes, records = _follow(circuit)
    return homes, [records[i][0] for i in _data_records(records, num_data)]


def final_readout_size(circuit: stim.Circuit):
    '''
        The number of data qubits of a memory experiment: the qubits it
        measures in its last measurement layer, and never before.
    '''
    return len(_data_records(_follow(circuit)[1]))


def _home_columns(circuit: stim.Circuit, num_data: int):
    '''Maps the qubit holding each data role at the start of the circuit to its column.'''
    homes, final = track_roles(circuit, num_data)
    return {homes[-1][q]: j for j, q in enumerate(final)}


def _measured_check(qubit: int, basis: str, before: stim.Circuit, column: dict[int, int],
                    num_qubits: int, num_data: int):
    '''
        The check a measurement reads, found by propagating the measured Pauli
        back through the unitary gates `before` it, to where every qubit that
        is not data (per `column`, position -> data column) is in |0>.

        Returns:
            (tuple): the check's type (Pauli.X, Pauli.Z, or None if it checks
                     no data qubit) and its support (frozenset of columns)

        Raises:
            ValueError: if the measurement is random, or reads a check that is
                        neither X- nor Z-type
    '''
    measured = stim.PauliString(num_qubits)
    measured[qubit] = basis
    at_start = measured.before(before)
    x, z = set(), set()
    for q in at_start.pauli_indices():
        pauli = "_XYZ"[at_start[q]]
        if q in column:
            if pauli in "XY":
                x.add(column[q])
            if pauli in "YZ":
                z.add(column[q])
        elif pauli != "Z":
            raise ValueError(f"the measurement of qubit {qubit} is random")
    if x and z:
        raise ValueError(f"qubit {qubit} measures a check of mixed type")
    if x:
        return Pauli.X, frozenset(x)
    return (Pauli.Z, frozenset(z)) if z else (None, frozenset())


def _measurement_basis(name: str):
    if name not in ("M", "MX", "MY", "MR", "MRX", "MRY"):
        raise ValueError(f"cannot read the measured check off {name}")
    return name[-1] if name[-1] in "XY" else "Z"


def derive_checks(circuit: stim.Circuit, num_data: int):
    '''
        The parity checks a memory experiment measures, read off its first
        round of measurements.

        Each measurement of the first round (every measurement before the
        first unitary gate that follows one) is propagated back through the
        unitary gates before it, to the start of the circuit. There it must be
        a product of Paulis on the data qubits and of Z on the other qubits,
        which start in |0>: the data part is the check it measures.
        Measurements of qubits that only route data check nothing.

        Parameters:
            circuit (stim.Circuit): the circuit (its noise is ignored)
            num_data (int): number of data qubits

        Returns:
            (tuple): hx and hz (np.ndarray of uint8), one check per row in the
                     order the circuit measures them

        Raises:
            ValueError: if a measurement of the first round is random, or
                        measures a check that is neither X- nor Z-type
    '''
    circuit = circuit.without_noise()
    column = _home_columns(circuit, num_data)
    before, checks = stim.Circuit(), {Pauli.X: [], Pauli.Z: []}
    measuring = False
    for op in circuit.flattened():
        gate = stim.gate_data(op.name)
        if gate.produces_measurements:
            measuring = True
            basis = _measurement_basis(op.name)
            for target in op.targets_copy():
                kind, support = _measured_check(target.value, basis, before, column,
                                                circuit.num_qubits, num_data)
                if kind is not None:
                    row = np.zeros(num_data, np.uint8)
                    row[list(support)] = 1
                    checks[kind].append(row)
        elif gate.is_unitary:
            if measuring:
                break
            before.append(op)
        elif op.name == "TICK":
            before.append(op)

    as_matrix = lambda rows: (np.array(rows, dtype=np.uint8) if rows
                              else np.zeros((0, num_data), np.uint8))
    return as_matrix(checks[Pauli.X]), as_matrix(checks[Pauli.Z])


def _detector_supports(circuit: stim.Circuit, num_data: int):
    '''
        The data columns each detector's detecting region touches, ignoring
        which Paulis it puts there (an empty set for a detector that checks
        no data qubit).
    '''
    homes, records = _follow(circuit)
    column = {records[i][1]: j for j, i in enumerate(_data_records(records, num_data))}
    regions = circuit.detecting_regions(targets=["D"])
    supports = []
    for det in range(circuit.num_detectors):
        support = set()
        for t, pauli_string in regions.get(stim.target_relative_detector_id(det), {}).items():
            roles = homes[min(t, len(homes) - 1)]
            support.update(column[roles[q]] for q in pauli_string.pauli_indices()
                           if roles[q] in column)
        supports.append(frozenset(support))
    return supports


def checks_from_detectors(circuit: stim.Circuit, num_data: int, memory: Pauli):
    '''
        The parity checks a memory experiment measures, read off its
        detectors, for circuits whose Pauli frames change as they run (e.g.
        compiled to ISWAP and single-qubit rotations), where a check's type
        cannot be read off the Paulis that measure it.

        A check's support is the set of data qubits its detectors' detecting
        regions touch. The checks with a detector in the first round of
        measurements are those of the memory basis (only they are
        deterministic there); every other check the detectors read is of the
        other basis.

        Parameters:
            circuit (stim.Circuit): the circuit
            num_data (int): number of data qubits
            memory (Pauli): the memory experiment's basis

        Returns:
            (tuple): hx and hz (np.ndarray of uint8): the memory basis's checks
                     in the order of their first-round detectors, the other
                     basis's in the order the detectors first read them

        Raises:
            ValueError: if a first-round detector's check is read again as
                        both types, i.e. supports do not identify checks
    '''
    _, records = _follow(circuit)
    supports = _detector_supports(circuit, num_data)
    measured, first_round = 0, []
    for op in circuit.flattened():
        if stim.gate_data(op.name).produces_measurements:
            measured += len(op.targets_copy())
        elif op.name == "DETECTOR":
            first_round.append(all(records[measured + t.value][2] == 0
                                   for t in op.targets_copy()))
    ordered = lambda pick: list(dict.fromkeys(s for s, f in zip(supports, first_round)
                                              if s and pick(f)))
    of_memory = ordered(lambda first: first)
    other = [s for s in ordered(lambda first: not first) if s not in set(of_memory)]
    as_matrix = lambda rows: np.array([[1 if j in row else 0 for j in range(num_data)]
                                       for row in rows], np.uint8).reshape(len(rows), num_data)
    if memory == Pauli.X:
        return as_matrix(of_memory), as_matrix(other)
    return as_matrix(other), as_matrix(of_memory)


def repeat_rounds(circuit: stim.Circuit, num_data: int, num_rounds: int):
    '''
        A memory experiment run for `num_rounds` SM rounds, made by repeating
        the rounds of a published one.

        The published circuit's rounds (each ending in a moment of check
        measurements) are taken as one period and repeated, cut short after
        `num_rounds`, and followed by its final data measurements and
        observables. Gates are copied as published, except that repeated
        periods do not reset the data qubits again. If a period leaves some
        qubits holding each other's roles (e.g. a data qubit parked on a
        routing qubit), each repeated period starts by swapping them back,
        which must be a pair of qubits the circuit already couples.

        Detectors are rebuilt: each measurement of a check of the memory basis
        is compared with the previous measurement of the same check (the first
        with nothing, as the data starts in the memory basis), and the final
        data measurements with the last measurement of each check. The
        published circuit's other detectors, if any, are dropped. Noise is
        dropped too.

        Parameters:
            circuit (stim.Circuit): the published memory experiment
            num_data (int): number of data qubits
            num_rounds (int): SM rounds to run (at least 1)

        Raises:
            ValueError: if the circuit's structure does not allow this
    '''
    if num_rounds < 1:
        raise ValueError("num_rounds must be at least 1")
    circuit = circuit.without_noise()
    homes, final = track_roles(circuit, num_data)
    column = {homes[-1][q]: j for j, q in enumerate(final)}   # data home -> column
    data_homes = set(column)

    split = moments(circuit)
    header = [op for op in split[0] if op.name == "QUBIT_COORDS"]
    split = [[op for op in moment if op.name not in ("QUBIT_COORDS", "DETECTOR")]
             for moment in split]
    measures = lambda moment: any(stim.gate_data(op.name).produces_measurements for op in moment)
    measuring = [t for t, moment in enumerate(split) if measures(moment)]
    if len(measuring) < 2:
        raise ValueError("the circuit has no round of check measurements")
    ends = measuring[:-1]
    starts = [0] + [end + 1 for end in ends[:-1]]
    rounds = [split[a:b + 1] for a, b in zip(starts, ends)]
    tail = split[ends[-1] + 1:]
    period = len(rounds)

    # The check each measurement of each published round reads
    identity = list(range(circuit.num_qubits))
    checks = []
    for start, moments_ in zip(starts, rounds):
        roles = homes[start - 1] if start else identity
        position_column = {q: column[role] for q, role in enumerate(roles) if role in column}
        before, read = stim.Circuit(), []
        for moment in moments_:
            for op in moment:
                gate = stim.gate_data(op.name)
                if gate.produces_measurements:
                    basis = _measurement_basis(op.name)
                    read += [_measured_check(t.value, basis, before, position_column,
                                             circuit.num_qubits, num_data)
                             for t in op.targets_copy()]
                elif gate.is_unitary:
                    before.append(op)
            before.append("TICK")
        checks.append(read)
    final_op = next(op for moment in tail for op in moment
                    if stim.gate_data(op.name).produces_measurements)
    memory = Pauli.X if _measurement_basis(final_op.name) == "X" else Pauli.Z

    # Qubits a period leaves holding each other's roles, swapped back at the
    # start of every repeated period
    after = homes[ends[-1]]
    displaced = [q for q in identity if after[q] != q]
    if any(after[after[q]] != q for q in displaced):
        raise ValueError("a period moves qubit roles in a cycle longer than a swap")
    coupled = {frozenset(pair) for moment in split for op in moment
               if _is_two_qubit_unitary(op.name)
               for pair in zip(*[iter(t.value for t in op.targets_copy())] * 2)}
    restore = sorted({tuple(sorted((q, after[q]))) for q in displaced})
    if any(frozenset(pair) not in coupled for pair in restore):
        raise ValueError(f"a period leaves qubits {restore} swapped, and the circuit does "
                         f"not couple them")

    out = stim.Circuit()
    for op in header:
        out.append(op)
    measured, last = 0, {}

    def emit(op):
        nonlocal measured
        out.append(op)
        if stim.gate_data(op.name).produces_measurements:
            measured += len(op.targets_copy())

    for r in range(num_rounds):
        j = r % period
        k = 0
        for t, moment in enumerate(rounds[j]):
            ops = moment
            if r >= period and j == 0 and t == 0:
                swapped = {q for pair in restore for q in pair}
                ops = []
                for op in moment:
                    if stim.gate_data(op.name).is_reset:
                        targets = [x for x in op.targets_copy() if x.value not in data_homes]
                        if {x.value for x in targets} & swapped:
                            raise ValueError("a qubit swapped back is reset in the same moment")
                        if targets:
                            ops.append(stim.CircuitInstruction(op.name, targets,
                                                               op.gate_args_copy()))
                    else:
                        ops.append(op)
                if restore:
                    ops.insert(0, stim.CircuitInstruction("SWAP", [q for pair in restore
                                                                   for q in pair]))
            new = []
            for op in ops:
                first = measured
                emit(op)
                if stim.gate_data(op.name).produces_measurements:
                    for i in range(first, measured):
                        new.append((i, checks[j][k]))
                        k += 1
            for i, (kind, support) in new:
                if kind != memory:
                    continue
                targets = [stim.target_rec(i - measured)]
                if support in last:
                    targets.append(stim.target_rec(last[support] - measured))
                out.append("DETECTOR", targets)
                last[support] = i
            out.append("TICK")

    # The final data measurements, on the qubits holding the data roles now
    cut = num_rounds % period
    if cut:
        now = homes[ends[cut - 1]]
        where = {role: q for q, role in enumerate(now)}
        move = {q: where[role] for q, role in enumerate(after)}
    else:
        move = {q: q for q in identity}
    first_data = None
    for t, moment in enumerate(tail):
        for op in moment:
            targets = [_moved_target(x, move) for x in op.targets_copy()]
            if stim.gate_data(op.name).produces_measurements and first_data is None:
                first_data = measured
            emit(stim.CircuitInstruction(op.name, targets, op.gate_args_copy()))
        if t < len(tail) - 1:
            out.append("TICK")
    if measured - first_data != num_data:
        raise ValueError("the circuit does not end by measuring exactly its data qubits")
    for support, i in last.items():
        out.append("DETECTOR", [stim.target_rec(i - measured)] +
                   [stim.target_rec(first_data + c - measured) for c in sorted(support)])
    return out


def _moved_target(target: stim.GateTarget, move: dict[int, int]):
    '''The target with its qubit (if it has one) moved per `move`.'''
    inverted = target.is_inverted_result_target
    if target.is_x_target:
        return stim.target_x(move[target.value], inverted)
    if target.is_y_target:
        return stim.target_y(move[target.value], inverted)
    if target.is_z_target:
        return stim.target_z(move[target.value], inverted)
    if target.is_qubit_target:
        q = move[target.value]
        return stim.target_inv(q) if inverted else stim.GateTarget(q)
    return target


def observable_supports(circuit: stim.Circuit, num_data: int):
    '''
        The logical operators a memory experiment's observables read: one row
        per observable, over the data qubits' columns.

        Raises:
            ValueError: if an observable includes a measurement other than the
                        final data measurements
    '''
    column = {record: j for j, record in enumerate(_data_records(_follow(circuit)[1], num_data))}
    logicals = np.zeros((circuit.num_observables, num_data), np.uint8)
    measured = 0
    for op in circuit.flattened():
        if stim.gate_data(op.name).produces_measurements:
            measured += len(op.targets_copy())
        elif op.name == "OBSERVABLE_INCLUDE":
            index = int(op.gate_args_copy()[0])
            for target in op.targets_copy():
                record = measured + target.value
                if record not in column:
                    raise ValueError(f"observable {index} reads measurement {record}, "
                                     f"which is not a final data measurement")
                logicals[index, column[record]] ^= 1
    return logicals


def measurement_rounds(circuit: stim.Circuit, num_data: int):
    '''
        The SM round of each detector, for circuits that measure all of a
        round's checks together.

        Measurements belong to the same round until a unitary two-qubit gate
        separates them, which noise models leave alone even when they split
        moments; the final data measurements (see `track_roles`) form a
        round of their own, after the others, even where the last round's
        checks are measured with them. A detector belongs to the round
        of its newest measurement.

        Returns:
            list[int]: the round of each detector
    '''
    _, records = _follow(circuit)
    data = set(_data_records(records, num_data))
    detector_records, measured = [], 0
    for op in circuit.flattened():
        if stim.gate_data(op.name).produces_measurements:
            measured += len(op.targets_copy())
        elif op.name == "DETECTOR":
            detector_records.append([measured + t.value for t in op.targets_copy()])

    # The data measurements come after every round of check measurements
    num_check_rounds = max((layer for i, (_, _, layer) in enumerate(records) if i not in data),
                           default=-1) + 1
    record_round = [num_check_rounds if i in data else layer
                    for i, (_, _, layer) in enumerate(records)]
    return [max((record_round[r] for r in rs), default=0) for rs in detector_records]


class StimCircuitCode:
    '''
        A code given by its published circuits.

        Data qubits move between qubit IDs, so which qubits hold data at each
        tick, and the layout of each circuit's detectors, are worked out for
        the exact circuits the code is constructed with: a noise model that
        splits moments changes the ticks.

        Subclasses say which SM round each detector belongs to
        (`_detector_rounds`), and may set `_match_by_support` for circuits
        whose Pauli frames change as they run, so that a detector's check is
        recognised by its support alone (which must then identify it).

        Attributes:
            circuits (dict[Pauli, stim.Circuit]): the circuits, keyed by the
                type of Pauli error each models
            hx, hz (np.ndarray): parity check matrices
            num_qubits (int): number of data qubits (n)
            num_checks_x, num_checks_z (int): number of X and Z checks
            k (int): number of logical qubits
            data_qubit_ids (dict[int, list[int]]): the qubits holding data just
                after each tick of the Z-error circuit
    '''
    _match_by_support = False

    def __init__(self, label: str, hx: np.ndarray, hz: np.ndarray,
                 logical_ops: dict[Pauli, np.ndarray], circuits: dict[Pauli, stim.Circuit]):
        '''
            Parameters:
                label (str): names the code in error messages
                hx, hz (np.ndarray): parity check matrices
                logical_ops (dict[Pauli, np.ndarray]): the logical operators
                    of each type known, one per row
                circuits (dict[Pauli, stim.Circuit]): the circuits, keyed by
                    the type of Pauli error each models; must include Pauli.Z
        '''
        if Pauli.Z not in circuits:
            raise ValueError(f"{label}: needs the X-basis memory circuit (keyed Pauli.Z)")
        self.label = label
        self.hx, self.hz = hx.astype(np.uint8), hz.astype(np.uint8)
        self._logical_ops = {basis: ops.astype(np.uint8) for basis, ops in logical_ops.items()}
        self.circuits = circuits

        self.num_qubits = self.hx.shape[1]
        self.num_checks_x, self.num_checks_z = len(self.hx), len(self.hz)
        self.k = len(next(iter(self._logical_ops.values())))

        # `_columns[e]` maps the qubit holding each data role at the start of
        # circuit e (its "home") to its column.
        self._roles, self._columns = {}, {}
        for error, circuit in self.circuits.items():
            homes, final = track_roles(circuit, self.num_qubits)
            self._roles[error] = homes
            self._columns[error] = {homes[-1][q]: j for j, q in enumerate(final)}

        self.data_qubit_ids = self._data_qubits_by_tick(Pauli.Z)

    def __str__(self):
        return self.label

    def _data_qubits_by_tick(self, error: Pauli):
        '''The qubits holding data just after each tick of circuit `error`.'''
        data = self._columns[error]
        return {t: sorted(q for q, home in enumerate(homes) if home in data)
                for t, homes in enumerate(self._roles[error])}

    def get_logical_ops(self, basis: Pauli):
        '''The logical operators of type `basis`, one per row, over the data qubits.'''
        if basis not in self._logical_ops:
            raise ValueError(f"{self.label}: no {basis}-type logical operators are known "
                             f"(no {basis}-basis memory circuit was published)")
        return self._logical_ops[basis]

    def circuit_layout(self, error: Pauli):
        '''
            The layout of the circuit modeling Pauli errors of type `error`,
            describing the detectors of both bases. Detectors that check
            ancilla or routing qubits staying in their reset state check no
            stabilizer and are never tracked.
        '''
        return self._layouts[error]

    @cached_property
    def _layouts(self):
        return {error: self._build_layout(error) for error in self.circuits}

    def _detector_rounds(self, circuit: stim.Circuit):
        '''The SM round of each of the circuit's detectors.'''
        raise NotImplementedError

    def _build_layout(self, error: Pauli):
        '''
            Places every detector of circuit `error` by its stabilizer and SM
            round.

            The stabilizer is found from the detector's detecting region, read
            on the data qubits it touches and mapped back to their columns, so
            that a stabilizer is recognised in every round wherever its data
            qubits are at the time. A stabilizer takes the slot of its row in
            hx or hz.

            Raises:
                LayoutError: if a detector checks something other than a row of
                             hx or hz, or a stabilizer is checked twice in a round
        '''
        circuit, homes, columns = self.circuits[error], self._roles[error], self._columns[error]
        stabilizers = ([(Pauli.X, frozenset(np.flatnonzero(row))) for row in self.hx] +
                       [(Pauli.Z, frozenset(np.flatnonzero(row))) for row in self.hz])
        index = {stabilizer: i for i, stabilizer in enumerate(stabilizers)}
        if len(index) != len(stabilizers):
            raise LayoutError(f"{self.label}: hx or hz has repeated rows")
        if self._match_by_support:
            index = {support: i for i, (_, support) in enumerate(stabilizers)}
            if len(index) != len(stabilizers):
                raise LayoutError(f"{self.label}: an X and a Z check share a support, so "
                                  f"detectors cannot be matched to checks by support")

        # As `CircuitLayout` does: from just before the first two-qubit gate to
        # just after the last, where the detecting regions sit on data qubits
        two_qubit = [t for t, moment in enumerate(moments(circuit))
                     if any(stim.gate_data(op.name).is_two_qubit_gate for op in moment)]
        ticks = range(max(two_qubit[0] - 1, 0), two_qubit[-1] + 2)
        regions = circuit.detecting_regions(targets=["D"], ticks=ticks)
        rounds = self._detector_rounds(circuit)
        letters = {1: Pauli.X, 2: Pauli.Y, 3: Pauli.Z}

        placement = []
        for det in range(circuit.num_detectors):
            paulis, support = set(), set()
            for t, pauli_string in regions.get(stim.target_relative_detector_id(det), {}).items():
                for q in pauli_string.pauli_indices():
                    if (column := columns.get(homes[t][q])) is not None:
                        paulis.add(letters[pauli_string[q]])
                        support.add(column)
            if not support:
                placement.append(None)
                continue
            stabilizer = (paulis.pop() if len(paulis) == 1 else None, frozenset(support))
            if self._match_by_support:
                stabilizer = stabilizer[1]
            if stabilizer not in index:
                raise LayoutError(f"{self.label}: detector {det} checks data qubits "
                                  f"{sorted(support)}"
                                  f"{'' if self._match_by_support else f' with {stabilizer[0]}'}, "
                                  f"which is no row of hx or hz")
            placement.append((int(rounds[det]), index[stabilizer]))

        return CircuitLayout.placed(circuit, stabilizers, placement,
                                    self._data_qubits_by_tick(error))
