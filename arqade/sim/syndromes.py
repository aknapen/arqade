'''
    Where stim's detectors go in the per-round syndrome buffers the predecoders
    take, and the conversions between the two.
'''

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from arqade.errors import ArqadeError

class SyndromeLayoutError(ArqadeError):
    '''
        Raised when a layout places a detector outside the syndrome buffer, or
        two detectors in one place.
    '''

@dataclass(frozen=True, eq=False)
class SyndromeLayout:
    '''
        The (round, slot) of each detector in the syndrome buffer of a shot,
        which has `num_rounds` rounds of `num_slots` syndromes. A detector the
        predecoder does not track (e.g. one of the other basis) has none, and
        is left out of the buffer.

        Attributes:
            rounds (np.ndarray): (num_detectors,) each detector's round, or -1
                if it is not tracked
            slots (np.ndarray): (num_detectors,) each detector's slot within
                its round, or -1 if it is not tracked
            num_rounds (int): rounds per shot (R)
            num_slots (int): syndromes per round (N)
    '''
    rounds: np.ndarray
    slots: np.ndarray
    num_rounds: int
    num_slots: int

    def __post_init__(self):
        rounds, slots = np.asarray(self.rounds, np.int64), np.asarray(self.slots, np.int64)
        object.__setattr__(self, "rounds", rounds)
        object.__setattr__(self, "slots", slots)
        if rounds.shape != slots.shape or rounds.ndim != 1:
            raise SyndromeLayoutError("rounds and slots must be vectors of the same length")
        if np.any((rounds < 0) != (slots < 0)):
            raise SyndromeLayoutError("a detector must have both a round and a slot, or neither")
        tracked = rounds >= 0
        outside = np.flatnonzero(tracked & ((rounds >= self.num_rounds) |
                                            (slots >= self.num_slots)))
        if outside.size:
            raise SyndromeLayoutError(
                f"detectors {outside[:10].tolist()} are placed outside {self.num_rounds} rounds "
                f"of {self.num_slots} syndromes")
        columns = self.columns
        if len(np.unique(columns)) != len(columns):
            raise SyndromeLayoutError("two detectors are placed in the same syndrome")

    @classmethod
    def regular(cls, num_detectors: int, num_slots: int, num_rounds: int):
        '''
            The layout of circuits that declare `num_slots` detectors per
            round, in the same order every round: detector `j` is syndrome
            `j % num_slots` of round `j // num_slots`. Codes whose circuits
            have fewer than `num_rounds * num_slots` detectors leave the last
            syndromes empty.
        '''
        if num_detectors > num_rounds * num_slots:
            raise SyndromeLayoutError(f"{num_detectors} detectors do not fit in {num_rounds} "
                                      f"rounds of {num_slots} syndromes")
        j = np.arange(num_detectors)
        return cls(j // num_slots, j % num_slots, num_rounds, num_slots)

    @classmethod
    def from_circuit_layout(cls, layout, num_rounds: int):
        '''
            The layout a predecoder was built against
            (`arqade.circuit_layout.CircuitLayout`, saved with the build).
        '''
        located = [layout.locate(d) for d in range(layout.num_detectors)]
        rounds = [-1 if place is None else place[0] for place in located]
        slots = [-1 if place is None else place[1] for place in located]
        return cls(rounds, slots, num_rounds, layout.num_slots)

    @property
    def num_detectors(self):
        return len(self.rounds)

    @cached_property
    def tracked(self):
        '''(T,) the tracked detectors, in increasing order.'''
        return np.flatnonzero(self.rounds >= 0)

    @cached_property
    def columns(self):
        '''(T,) where each tracked detector goes in a flattened (R*N) buffer.'''
        return self.rounds[self.tracked] * self.num_slots + self.slots[self.tracked]

    @cached_property
    def is_regular(self):
        '''Whether detector j is simply syndrome j of the flattened buffer.'''
        return (len(self.tracked) == self.num_detectors and
                np.array_equal(self.columns, np.arange(self.num_detectors)))

    def locate(self, detector: int):
        '''
            Returns:
                tuple[int, int] | None: the detector's (round, slot), or None
                    if it is not tracked
        '''
        if self.rounds[detector] < 0:
            return None
        return int(self.rounds[detector]), int(self.slots[detector])

    def _check(self, dets: np.ndarray):
        if dets.shape[-1] != self.num_detectors:
            raise ValueError(f"expected {self.num_detectors} detectors per shot, "
                             f"got {dets.shape[-1]}")

    def to_rounds(self, dets: np.ndarray):
        '''
            Lays out detector vectors as rounds of syndromes.

            Parameters:
                dets (np.ndarray): one shot's detectors, shape (num_detectors,),
                    or a batch of shots, shape (num_shots, num_detectors)

            Returns:
                np.ndarray: a new uint8 array of shape (num_rounds, num_slots),
                    or (num_shots, num_rounds, num_slots) for a batch. It never
                    aliases `dets`, so callers may modify it.
        '''
        dets = np.asarray(dets)
        self._check(dets)
        buffer = np.zeros(dets.shape[:-1] + (self.num_rounds * self.num_slots,), dtype=np.uint8)
        if self.is_regular:
            buffer[..., :self.num_detectors] = dets
        else:
            buffer[..., self.columns] = dets[..., self.tracked]
        return buffer.reshape(dets.shape[:-1] + (self.num_rounds, self.num_slots))

    def to_detectors(self, rounds: np.ndarray, dets: np.ndarray):
        '''
            The detector vectors of syndrome buffers, e.g. the residual
            syndromes a predecoder leaves. Untracked detectors, which the
            buffers do not hold, keep their values in `dets`.

            Parameters:
                rounds (np.ndarray): buffers of shape (..., num_rounds,
                    num_slots) or (..., num_rounds * num_slots)
                dets (np.ndarray): the shots' detectors, (..., num_detectors)

            Returns:
                np.ndarray: a new uint8 array shaped like `dets`
        '''
        dets = np.asarray(dets)
        self._check(dets)
        flat = np.asarray(rounds).reshape(dets.shape[:-1] + (-1,))
        if self.is_regular:
            return flat[..., :self.num_detectors].astype(np.uint8)
        out = dets.astype(np.uint8)
        out[..., self.tracked] = flat[..., self.columns]
        return out

    def tracked_detectors(self, dets: np.ndarray):
        '''The detectors the predecoder sees: (..., T) of (..., num_detectors).'''
        dets = np.asarray(dets)
        self._check(dets)
        return dets if self.is_regular else dets[..., self.tracked]
