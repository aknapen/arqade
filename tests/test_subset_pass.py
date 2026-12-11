'''
    Tests for the subset pass at the end of `Arqade.decode_batch`.

    After the last decode window, the subset primitives run once more with the
    final round as the "previous" round of an otherwise empty window, so a
    subset primitive can still fire on syndromes no later window will see. In
    hardware mode these are the trailing subset stages of the pipeline (all of
    them, in order); in software mode, the primitives of the subset class. A
    predecoder without subset primitives skips the pass.

    The pipelines below are tiny hand-built ones: 3 syndromes per round, 2
    rounds, 2 observables.
'''

import numpy as np
import pytest

from arqade.arqade_builder import Primitive, SUBSET_CLASS
from arqade.predecoders import Arqade

NUM_SYNDROMES = 3
NUM_ROUNDS = 2
OBSERVABLES = np.zeros((2, 1), dtype=np.uint8)

# A measurement error on syndrome 0 (both rounds of a window)
TIME_LIKE = Primitive([(0, 0), (1, 0)], [], "time_like")

# Subset primitives on the previous round of a window. The superset runs
# first, so it consumes both syndromes before the smaller primitive can.
SUBSET_SUPERSET = Primitive([(0, 1), (0, 2)], [0], SUBSET_CLASS)
SUBSET_SMALL = Primitive([(0, 1)], [1], SUBSET_CLASS)

# A weight-1 primitive on the previous round that is NOT a subset primitive
NOT_SUBSET = Primitive([(0, 1)], [0], "hook_like")


def predecoder(hardware, primitives):
    return Arqade(3, NUM_ROUNDS, NUM_SYNDROMES, 1, OBSERVABLES, hardware,
                  primitives, debug=True)


def last_round_syndromes(*active):
    '''A batch whose only active syndromes are `active` in the final round.'''
    syndromes = np.zeros((NUM_ROUNDS, NUM_SYNDROMES), dtype=np.uint8)
    syndromes[-1, list(active)] = 1
    return syndromes


WITH_SUBSET = {
    "hardware": [[TIME_LIKE], [SUBSET_SUPERSET], [SUBSET_SMALL]],
    "software": {"time_like": [TIME_LIKE], SUBSET_CLASS: [SUBSET_SUPERSET, SUBSET_SMALL]},
}
WITHOUT_SUBSET = {
    "hardware": [[TIME_LIKE], [NOT_SUBSET]],
    "software": {"time_like": [TIME_LIKE], "hook_like": [NOT_SUBSET]},
}


@pytest.mark.parametrize("mode", ["hardware", "software"])
def test_every_subset_stage_runs_in_order(mode):
    '''
        Only the superset should fire: it runs first and clears both syndromes.
        Running just the last subset stage (the old behavior) or running them
        out of order would fire the smaller primitive and leave syndrome 2.
    '''
    l1 = predecoder(mode == "hardware", WITH_SUBSET[mode])
    observable_flips, complex_batch = l1.decode_batch(last_round_syndromes(1, 2))

    assert observable_flips.tolist() == [1, 0]
    assert not complex_batch
    assert l1.get_last_fired_primitives() == [(-1, SUBSET_SUPERSET)]


@pytest.mark.parametrize("mode", ["hardware", "software"])
def test_without_subset_primitives_the_pass_is_skipped(mode):
    '''
        The old pass ran the last stage (hardware) or every weight-1 primitive
        (software) regardless of class, and would have cleared syndrome 1 here.
    '''
    l1 = predecoder(mode == "hardware", WITHOUT_SUBSET[mode])
    syndromes = last_round_syndromes(1)
    observable_flips, complex_batch = l1.decode_batch(syndromes)

    assert observable_flips.tolist() == [0, 0]
    assert complex_batch
    assert syndromes[-1].tolist() == [0, 1, 0]
    assert l1.get_last_fired_primitives() == []


def test_hardware_mode_exposes_only_the_trailing_subset_stages():
    l1 = predecoder(True, WITH_SUBSET["hardware"])
    assert l1.subset_stage_primitives == [[SUBSET_SUPERSET], [SUBSET_SMALL]]
    assert predecoder(True, WITHOUT_SUBSET["hardware"]).subset_stages == []


def test_subset_pass_firings_map_to_the_final_round():
    l1 = predecoder(True, WITH_SUBSET["hardware"])
    assert sorted(l1.get_checked_syndromes(-1, SUBSET_SUPERSET)) == [
        (NUM_ROUNDS - 1, 1), (NUM_ROUNDS - 1, 2)
    ]
