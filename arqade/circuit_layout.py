'''
    Structural information about a syndrome measurement (SM) circuit, extracted
    once and queried by qubit, detector, or SM round.

    Everything here is derived from what the circuit does -- which qubits are
    measured when, and which errors each detector is sensitive to -- rather
    than from how it is annotated. In particular, detector coordinates and the
    order in which detectors are declared are never consulted, since different
    circuit authors follow different conventions for both.
'''
import copy
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import stim
from qldpc.objects import Pauli

from arqade.errors import ArqadeError


class LayoutError(ArqadeError):
    '''
        Raised when a circuit's detectors cannot be arranged into SM rounds
        with one syndrome slot per stabilizer.
    '''


@dataclass(frozen=True)
class DetectorInfo:
    '''
        Everything known about a single detector.

        Attributes:
            id (int): the detector's index in the circuit.
            basis (Pauli | None):
                the Pauli type of the detector's detecting region on the data
                qubits (e.g. Pauli.X for an X check, which Z errors flip), or
                None if the region is mixed or unknown.
            support (frozenset[int]):
                the data qubits in the detector's detecting region.
            tick (int): the tick of the newest measurement the detector uses.
            round (int | None): the SM round the detector belongs to, or None
                                if the detector is not tracked.
            slot (int | None):
                the detector's position within its SM round, or None if the
                detector is not tracked. Detectors of the same stabilizer share
                a slot in every round.
    '''
    id: int
    basis: Pauli | None
    support: frozenset
    tick: int
    round: int | None
    slot: int | None

    @property
    def stabilizer(self) -> tuple:
        '''
            Key identifying the stabilizer this detector checks. Detectors of
            the same stabilizer in different SM rounds share this key.
        '''
        return (self.basis, self.support)

    @property
    def tracked(self) -> bool:
        return self.round is not None


class CircuitLayout:
    '''
        Queryable description of a SM circuit's qubits, detectors, SM rounds
        and observables.

        Only tracked detectors are assigned an SM round and a slot; the rest
        are still described but are invisible to `locate`, `rounds` and
        `detectors_in_round`. Every detector is tracked by default, and
        `with_detectors` (or its shorthand `with_bases`) selects a different
        set.

        SM rounds are derived from timing: a detector belongs to the round in
        which its newest measurement happens, and detectors whose newest
        measurements happen in the same tick share a round. Slots are derived
        from stabilizer identity (basis plus data-qubit support), so a
        stabilizer occupies the same slot in every round regardless of the
        order its detectors are declared in.
    '''
    def __init__(self, circuit: stim.Circuit,
                 data_qubit_ids: list[int] | dict[int, list] | None = None):
        '''
            CircuitLayout class constructor.

            Parameters:
                circuit (stim.Circuit): the SM circuit to describe.
                data_qubit_ids (list[int] | dict[int, list] | None):
                    the qubit IDs of the code's data qubits, either as a flat
                    list or keyed by tick if data and check qubits swap during
                    the circuit. If None, the data qubits are taken to be the
                    qubits measured at the circuit's final measurement tick.
        '''
        self._parse(circuit, data_qubit_ids)
        self._classify_detectors(circuit)
        self._syndromes_per_round = None
        self._assign_rounds_and_slots(None)

    @classmethod
    def regular(cls, circuit: stim.Circuit, syndromes_per_round: int,
                data_qubit_ids: list[int] | dict[int, list] | None = None):
        '''
            Builds a layout under the convention that the circuit declares
            exactly `syndromes_per_round` detectors per SM round, in the same
            stabilizer order every round, so that detector `i` sits in round
            `i // syndromes_per_round` at slot `i % syndromes_per_round`.

            This skips detecting-region analysis entirely, so detector bases
            and supports are left unknown.
        '''
        layout = cls.__new__(cls)
        layout._parse(circuit, data_qubit_ids)
        layout._raw_detectors = [(None, frozenset())] * circuit.num_detectors
        layout._syndromes_per_round = syndromes_per_round
        layout._assign_rounds_and_slots(None)
        return layout

    @classmethod
    def placed(cls, circuit: stim.Circuit, stabilizers: list[tuple],
               placement: list[tuple[int, int] | None],
               data_qubit_ids: list[int] | dict[int, list] | None = None):
        '''
            Builds a layout from a placement worked out by the caller, for
            circuits whose SM rounds cannot be told apart by timing, e.g.
            those that measure different checks in different ticks.

            Parameters:
                circuit (stim.Circuit): the SM circuit to describe.
                stabilizers (list[tuple[Pauli, frozenset]]):
                    the (basis, data-qubit support) of each stabilizer the
                    circuit measures. The order sets the slots: tracked
                    stabilizers take slots in this order.
                placement (list[tuple[int, int] | None]):
                    for each detector, its (SM round, index into
                    `stabilizers`), or None for a detector that checks no
                    stabilizer (e.g. one checking that an ancilla stays in
                    its reset state). Those are never tracked.
                data_qubit_ids (list[int] | dict[int, list] | None):
                    as for the constructor.
        '''
        if len(placement) != circuit.num_detectors:
            raise LayoutError(f"{len(placement)} detectors placed, but the circuit "
                              f"has {circuit.num_detectors}")
        layout = cls.__new__(cls)
        layout._parse(circuit, data_qubit_ids)
        layout._raw_detectors = [(None, frozenset()) if p is None else stabilizers[p[1]]
                                 for p in placement]
        layout._syndromes_per_round = None
        layout._placement = list(placement)
        layout._assign_rounds_and_slots(None)
        return layout

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _parse(self, circuit: stim.Circuit, data_qubit_ids):
        '''
            Single pass over the flattened circuit recording when each
            measurement happens and on which qubits, which measurements each
            detector and observable uses, and which ticks contain two-qubit
            gates.
        '''
        measurements = []           # (qubits, tick) per measurement record
        detector_ticks = []         # tick of each detector's newest measurement
        observables: dict[int, set[int]] = {}
        two_qubit_ticks = []

        tick = 0
        for instr in circuit.flattened():
            name = instr.name
            if name == "TICK":
                tick += 1
                continue

            gate = stim.gate_data(name)
            if gate.produces_measurements:
                for group in instr.target_groups():
                    qubits = tuple(t.qubit_value for t in group
                                   if t.qubit_value is not None)
                    measurements.append((qubits, tick))
            if gate.is_two_qubit_gate:
                two_qubit_ticks.append(tick)

            if name == "DETECTOR":
                recs = [len(measurements) + t.value for t in instr.targets_copy()
                        if t.is_measurement_record_target]
                detector_ticks.append(max(measurements[m][1] for m in recs)
                                      if recs else tick)
            elif name == "OBSERVABLE_INCLUDE":
                obs = observables.setdefault(int(instr.gate_args_copy()[0]), set())
                for t in instr.targets_copy():
                    if t.is_measurement_record_target:
                        obs.update(measurements[len(measurements) + t.value][0])

        self.num_ticks = tick
        self._detector_ticks = detector_ticks
        self._observables = {i: frozenset(q) for i, q in observables.items()}
        # From just before the first two-qubit gate layer to just after the
        # last one, so that both the first and final rounds' detectors see
        # their stabilizer's full support
        self._two_qubit_window = ((max(min(two_qubit_ticks) - 1, 0),
                                   max(two_qubit_ticks) + 1)
                                  if two_qubit_ticks else (0, tick))

        all_qubits = set(range(circuit.num_qubits))
        if data_qubit_ids is None:
            last_tick = max(t for _, t in measurements)
            data_qubit_ids = sorted({q for qs, t in measurements
                                     if t == last_tick for q in qs})

        if isinstance(data_qubit_ids, dict):
            self._data_by_tick = {t: frozenset(qs) for t, qs in data_qubit_ids.items()}
            self._data_qubits = sorted(set().union(*self._data_by_tick.values()))
        else:
            self._data_by_tick = None
            self._data_qubits = list(data_qubit_ids)
        self._data_set = frozenset(self._data_qubits)
        self._ancilla_qubits = sorted(all_qubits - self._data_set)

    def _classify_detectors(self, circuit: stim.Circuit):
        '''
            Determines the basis and data-qubit support of every detector from
            its detecting region.

            Only ticks spanned by two-qubit gates (plus the tick on either side)
            are considered; outside this window the data qubits are in the
            prep/readout frame (e.g. before or after basis-change layers) and
            the region's Pauli type flips.
        '''
        first, last = self._two_qubit_window
        regions = circuit.detecting_regions(targets=["D"],
                                            ticks=range(first, last + 1))

        letters = {1: Pauli.X, 2: Pauli.Y, 3: Pauli.Z}
        self._raw_detectors = []
        for det in range(circuit.num_detectors):
            paulis, support = set(), set()
            for t, pauli_string in regions.get(stim.target_relative_detector_id(det),
                                               {}).items():
                for q in pauli_string.pauli_indices():
                    if self.is_data_qubit(q, t):
                        paulis.add(letters[pauli_string[q]])
                        support.add(q)

            basis = next(iter(paulis)) if len(paulis) == 1 else None
            self._raw_detectors.append((basis, frozenset(support)))

    def _assign_rounds_and_slots(self, tracked: Iterable[int] | None):
        '''
            Assigns an SM round and slot to every tracked detector.

            Rounds are the distinct newest-measurement ticks of *all* detectors,
            in time order, so round numbers mean the same thing whichever
            detectors are tracked (e.g. a basis whose first detectors only
            appear in the second round starts at round 1). Slots are the tracked
            stabilizers, in order of the lowest detector ID that checks each
            one. Regular layouts use the div/mod convention for both instead.

            Parameters:
                tracked (Iterable[int] | None):
                    IDs of the detectors to track, or None to track all.

            Raises:
                LayoutError: if a stabilizer has two detectors in one SM round.
        '''
        num_detectors = len(self._raw_detectors)
        # Only placed layouts have a placement
        placement = getattr(self, "_placement", None)
        if tracked is None:
            tracked = (range(num_detectors) if placement is None
                       else (i for i, p in enumerate(placement) if p is not None))
        self._tracked = frozenset(tracked)
        if unknown := sorted(d for d in self._tracked
                             if not 0 <= d < num_detectors):
            raise LayoutError(f"no such detectors: {unknown}")

        n = self._syndromes_per_round
        if placement is not None:
            if unplaced := sorted(i for i in self._tracked if placement[i] is None):
                raise LayoutError(f"detectors {unplaced} check no stabilizer, so they "
                                  f"cannot be tracked")
            stabilizers = sorted({placement[i][1] for i in self._tracked})
            slot_of = {s: slot for slot, s in enumerate(stabilizers)}
            self._num_slots = len(stabilizers)
            place = lambda i: (placement[i][0], slot_of[placement[i][1]])
        elif n is None:
            tick_to_round = {t: r for r, t in enumerate(sorted(set(self._detector_ticks)))}
            slot_of: dict[tuple, int] = {}
            for i in sorted(self._tracked):
                slot_of.setdefault(self._raw_detectors[i], len(slot_of))
            self._num_slots = len(slot_of)
            place = lambda i: (tick_to_round[self._detector_ticks[i]],
                               slot_of[self._raw_detectors[i]])
        else:
            self._num_slots = n
            place = lambda i: (i // n, i % n)

        self._detectors = []
        for i, (basis, support) in enumerate(self._raw_detectors):
            round, slot = place(i) if i in self._tracked else (None, None)
            self._detectors.append(DetectorInfo(i, basis, support,
                                                self._detector_ticks[i],
                                                round, slot))

        self._round_to_detectors: dict[int, list[DetectorInfo]] = {}
        for d in self._detectors:
            if d.tracked:
                self._round_to_detectors.setdefault(d.round, []).append(d)

        # Detector -> buffer position lookup for `to_syndrome_buffer`; -1 marks
        # untracked detectors
        self._buffer_rounds = np.array([-1 if d.round is None else d.round
                                        for d in self._detectors], dtype=np.int64)
        self._buffer_slots = np.array([-1 if d.slot is None else d.slot
                                       for d in self._detectors], dtype=np.int64)

        for r, dets in self._round_to_detectors.items():
            dets.sort(key=lambda d: d.slot)
            for a, b in zip(dets, dets[1:]):
                if a.slot == b.slot:
                    raise LayoutError(
                        f"detectors {a.id} and {b.id} check the same stabilizer "
                        f"(basis {a.basis}, support {sorted(a.support)}) in SM "
                        f"round {r}; the circuit's measurement timing does not "
                        f"separate them into distinct rounds"
                    )

    def with_detectors(self, detectors: Iterable[int] | None) -> "CircuitLayout":
        '''
            Returns a copy of this layout that tracks exactly `detectors`
            (None tracks every detector, or every one that checks a
            stabilizer in a `placed` layout). The circuit is not re-analyzed.
        '''
        layout = copy.copy(self)
        layout._assign_rounds_and_slots(detectors)
        return layout

    def with_bases(self, bases: Iterable[Pauli]) -> "CircuitLayout":
        '''
            Returns a copy of this layout that tracks exactly the detectors of
            `bases`.
        '''
        bases = set(bases)
        return self.with_detectors(d.id for d in self._detectors
                                   if d.basis in bases)

    # ------------------------------------------------------------------
    # Storing
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        '''
            This layout as plain JSON data, from which `from_dict` rebuilds it
            for the same circuit: the data qubits, the stabilizer each detector
            checks, how detectors are placed, and which are tracked. The rest
            is read off the circuit again; the detecting-region analysis that
            found each detector's stabilizer is not redone.
        '''
        placement = getattr(self, "_placement", None)
        stabilizers, index = [], {}
        if placement is not None:
            # Stabilizer indices are the caller's (they order the slots), so
            # they are kept; an index no detector uses holds null
            stabilizers = [None] * (max((p[1] for p in placement if p is not None),
                                        default=-1) + 1)
            for raw, p in zip(self._raw_detectors, placement):
                if p is not None:
                    stabilizers[p[1]] = _stabilizer_to_json(raw)
            detectors = {"placement": [None if p is None else [int(p[0]), int(p[1])]
                                       for p in placement]}
        else:
            per_detector = []
            for raw in self._raw_detectors:
                if raw not in index:
                    index[raw] = len(stabilizers)
                    stabilizers.append(_stabilizer_to_json(raw))
                per_detector.append(index[raw])
            detectors = {"detector_stabilizers": per_detector}

        if self._data_by_tick is None:
            data = {"data_qubits": [int(q) for q in self._data_qubits]}
        else:
            # Runs of consecutive ticks with the same data qubits
            runs = []
            for t in sorted(self._data_by_tick):
                qubits = self._data_by_tick[t]
                if runs and runs[-1][1] == t - 1 and runs[-1][2] == qubits:
                    runs[-1][1] = t
                else:
                    runs.append([t, t, qubits])
            data = {"data_qubits_by_tick": [{"ticks": [int(a), int(b)],
                                             "qubits": sorted(int(q) for q in qs)}
                                            for a, b, qs in runs]}
        return {
            **data,
            "syndromes_per_round": self._syndromes_per_round,
            "stabilizers": stabilizers,
            **detectors,
            "tracked": sorted(int(d) for d in self._tracked),
        }

    @classmethod
    def from_dict(cls, circuit: stim.Circuit, data: dict) -> "CircuitLayout":
        '''
            Rebuilds a layout stored with `to_dict` for `circuit`, the circuit
            it was made for.
        '''
        if "data_qubits_by_tick" in data:
            data_qubit_ids = {t: run["qubits"] for run in data["data_qubits_by_tick"]
                              for t in range(run["ticks"][0], run["ticks"][1] + 1)}
        else:
            data_qubit_ids = data["data_qubits"]
        stabilizers = [_stabilizer_from_json(s) for s in data["stabilizers"]]

        layout = cls.__new__(cls)
        layout._parse(circuit, data_qubit_ids)
        layout._syndromes_per_round = data["syndromes_per_round"]
        if "placement" in data:
            placement = [None if p is None else tuple(p) for p in data["placement"]]
            layout._raw_detectors = [(None, frozenset()) if p is None else stabilizers[p[1]]
                                     for p in placement]
            layout._placement = placement
        else:
            layout._raw_detectors = [stabilizers[i] for i in data["detector_stabilizers"]]
        if len(layout._raw_detectors) != circuit.num_detectors:
            raise LayoutError(f"the stored layout describes {len(layout._raw_detectors)} "
                              f"detectors, but the circuit has {circuit.num_detectors}")
        layout._assign_rounds_and_slots(data["tracked"])
        return layout

    # ------------------------------------------------------------------
    # Qubits
    # ------------------------------------------------------------------

    def data_qubits(self, tick: int | None = None) -> list[int]:
        '''
            The data qubits at `tick`, or across the whole circuit if `tick`
            is None.
        '''
        if tick is None or self._data_by_tick is None:
            return list(self._data_qubits)
        return sorted(self._data_by_tick[tick])

    def ancilla_qubits(self) -> list[int]:
        '''
            The qubits that are never data qubits.
        '''
        return list(self._ancilla_qubits)

    def is_data_qubit(self, qubit: int, tick: int | None = None) -> bool:
        '''
            Whether `qubit` holds data at `tick` (or at any point, if `tick` is
            None).
        '''
        if tick is None or self._data_by_tick is None:
            return qubit in self._data_set
        return qubit in self._data_by_tick[tick]

    # ------------------------------------------------------------------
    # Observables
    # ------------------------------------------------------------------

    @property
    def num_observables(self) -> int:
        return len(self._observables)

    def observable_qubits(self, index: int) -> list[int]:
        '''
            The qubits whose measurements make up observable `index`.
        '''
        return sorted(self._observables[index])

    # ------------------------------------------------------------------
    # Detectors
    # ------------------------------------------------------------------

    @property
    def num_detectors(self) -> int:
        return len(self._detectors)

    def detector(self, det: int) -> DetectorInfo:
        return self._detectors[det]

    def detectors(self, *, basis: Pauli | None = None, round: int | None = None,
                  tracked: bool | None = None) -> list[DetectorInfo]:
        '''
            The detectors matching every given filter, in ID order.

            Parameters:
                basis (Pauli | None): keep only detectors of this basis.
                round (int | None): keep only detectors in this SM round.
                tracked (bool | None): keep only tracked (True) or untracked
                                       (False) detectors.
        '''
        return [d for d in self._detectors
                if (basis is None or d.basis == basis)
                and (round is None or d.round == round)
                and (tracked is None or d.tracked == tracked)]

    def is_tracked(self, det: int) -> bool:
        return det in self._tracked

    def locate(self, det: int) -> tuple[int, int] | None:
        '''
            The (SM round, slot) of a detector, or None if it is not tracked.
        '''
        d = self._detectors[det]
        return (d.round, d.slot) if d.tracked else None

    # ------------------------------------------------------------------
    # SM rounds
    # ------------------------------------------------------------------

    @property
    def num_rounds(self) -> int:
        '''
            The number of SM rounds containing at least one tracked detector.
        '''
        return len(self._round_to_detectors)

    @property
    def num_slots(self) -> int:
        '''
            The number of syndromes per SM round: one per tracked stabilizer.
        '''
        return self._num_slots

    def rounds(self) -> list[int]:
        return sorted(self._round_to_detectors)

    def to_syndrome_buffer(self, detection_events: np.ndarray,
                           num_rounds: int | None = None) -> np.ndarray:
        '''
            Places one shot's detection events into a (SM round, slot) syndrome
            buffer, dropping untracked detectors.

            Parameters:
                detection_events (np.ndarray):
                    one shot's detector outcomes, indexed by detector ID (e.g. a
                    row of a Stim detector sample).
                num_rounds (int | None):
                    number of rounds in the buffer. If None, the buffer ends at
                    the last round containing a tracked detector.

            Returns:
                (np.ndarray): uint8 array of shape (num_rounds, num_slots).
        '''
        if num_rounds is None:
            num_rounds = max(self._round_to_detectors, default=-1) + 1
        buffer = np.zeros((num_rounds, self._num_slots), dtype=np.uint8)

        fired = np.flatnonzero(detection_events)
        fired = fired[self._buffer_rounds[fired] >= 0]
        buffer[self._buffer_rounds[fired], self._buffer_slots[fired]] ^= 1
        return buffer

    def detectors_in_round(self, round: int) -> list[DetectorInfo]:
        '''
            The tracked detectors of SM round `round`, in slot order. Rounds in
            which not every stabilizer is checked (e.g. the first round of a
            memory experiment) leave those slots out.
        '''
        return list(self._round_to_detectors.get(round, []))


def _stabilizer_to_json(raw: tuple) -> list | None:
    if raw is None:
        return None
    basis, support = raw
    return [None if basis is None else basis.name, sorted(int(q) for q in support)]


def _stabilizer_from_json(data: list | None) -> tuple:
    if data is None:
        return (None, frozenset())
    basis, support = data
    return (None if basis is None else Pauli[basis], frozenset(support))
