'''
    Tests for window masks (`arqade.arqade_builder.window_masks`), which let
    each decode window of hardware Arqade run only the primitives that match
    real errors in it, for circuits that repeat only every few SM rounds.
'''

import numpy as np
import pytest
from qldpc.objects import Pauli

from arqade.arqade_builder import detect_window_period, primitive_windows
from arqade.build_predecoder import make_builder
from arqade.codes import registry
from arqade.gpu.batched import BatchedPredecoder, to_numpy
from arqade.gpu.tables import PredecoderTables
from arqade.predecoders import Arqade
from arqade.sim.syndromes import SyndromeLayout


class Built:
    '''A builder's primitives as a pipeline (one stage per class), and the masks.'''
    def __init__(self, code_name, instance):
        spec = registry.spec(code_name)
        self.distance = instance[2]
        self.code, circuits, self.builder = make_builder(spec, registry.Instance(*instance),
                                                         "si1000")
        self.circuit = circuits[Pauli.Z]
        # One stage per class: the masks don't depend on how a class is split
        # into stages, and the CPU kernel applies a stage's primitives in turn
        self.stages = [list(c) for c in self.builder.generate_primitives().values()]
        self.masks = self.builder.generate_window_masks(self.stages)
        layout = self.builder.layout
        self.rounds = max(instance[2] + 1, layout.rounds()[-1] + 1)
        self.syndromes = SyndromeLayout.from_circuit_layout(layout, self.rounds)
        self.dem = self.circuit.detector_error_model()

    def predecoder(self, masks=None, debug=False):
        return Arqade(self.distance, self.rounds, self.builder.num_syndromes_per_round, self.code.num_qubits,
                      self.code.get_logical_ops(Pauli.X), True, self.stages, debug=debug,
                      window_masks=masks)

    def samples(self, shots, seed=1):
        dets, obs = self.dem.compile_sampler(seed=seed).sample(shots)[:2]
        return dets.astype(np.uint8), obs.astype(np.uint8)


@pytest.fixture(scope="module")
def surface():
    return Built("surface_code", (9, 1, 3))


@pytest.fixture(scope="module")
def tile():
    # The directional tile codes' rounds alternate between a schedule and its
    # time reversal, so their circuits repeat every two SM rounds
    return Built("directional_tile_code", (24, 4, 3))


def test_a_circuit_repeating_every_round_has_period_one_and_masks_nothing(surface):
    assert surface.masks["period"] == 1
    assert all(classes == (0,) for stage in surface.masks["classes"] for classes in stage)


def test_masks_of_period_one_leave_the_predecoder_unchanged(surface):
    plain, masked = surface.predecoder(), surface.predecoder(surface.masks)
    dets, _ = surface.samples(300)
    for shot in np.flatnonzero(dets.any(axis=1)):
        a = plain.decode_batch(surface.syndromes.to_rounds(dets[shot]))
        b = masked.decode_batch(surface.syndromes.to_rounds(dets[shot]))
        assert (a[0] == b[0]).all() and a[1] == b[1]


def test_alternating_rounds_give_period_two(tile):
    assert tile.masks["period"] == 2
    classes = [c for stage in tile.masks["classes"] for c in stage]
    # Some primitives match only in windows of one class, and none in neither
    assert {(0,), (1,), (0, 1)} <= set(classes)
    assert all(classes)


def test_masks_are_parallel_to_the_pipeline_and_name_its_primitives(tile):
    assert [len(c) for c in tile.masks["classes"]] == [len(s) for s in tile.stages]
    assert tile.masks["keys"] == [[(p.syndromes, p.observables, p._class) for p in stage]
                                  for stage in tile.stages]


def test_each_primitive_is_enabled_exactly_where_it_matches_a_real_error(tile):
    windows = primitive_windows(tile.stages, tile.circuit, tile.builder.layout)
    period = tile.masks["period"]
    for stage, stage_windows, stage_classes in zip(tile.stages, windows, tile.masks["classes"]):
        for matched, classes in zip(stage_windows, stage_classes):
            assert set(classes) == {w % period for w in matched}


def test_the_masked_predecoder_fires_only_real_errors(tile):
    '''
        Every primitive the masked predecoder fires matches a real error at
        the rounds it fires on, which checks that the predecoder counts
        windows the way the masks do. Unmasked, some fire where no error
        could have produced their syndromes.
    '''
    errors = {}
    layout = tile.builder.layout
    for e in tile.dem.flattened():
        if e.type == "error":
            placed = frozenset(layout.locate(t.val) for t in e.targets_copy()
                               if t.is_relative_detector_id() and layout.locate(t.val))
            obs = frozenset(t.val for t in e.targets_copy() if t.is_logical_observable_id())
            errors.setdefault(placed, set()).add(obs)

    def unphysical_firings(predecoder):
        dets, _ = tile.samples(3000)
        count = 0
        for shot in np.flatnonzero(dets.any(axis=1)):
            predecoder.decode_batch(tile.syndromes.to_rounds(dets[shot]))
            for window, p in predecoder.get_last_fired_primitives():
                rounds = [tile.rounds - 1 if window == -1 else window - 1 + r
                          for r, _ in p.syndromes]
                placed = frozenset((r, s) for r, (_, s) in zip(rounds, p.syndromes))
                count += p.observables not in errors.get(placed, ())
        return count

    assert unphysical_firings(tile.predecoder(tile.masks, debug=True)) == 0
    assert unphysical_firings(tile.predecoder(debug=True)) > 0


def test_the_period_is_detected_away_from_the_time_boundaries():
    # Primitive 0 matches in every window; primitive 1 in odd windows only,
    # except at the boundaries (windows 0 and 5..6 of 6 rounds)
    every = frozenset(range(7))
    odd = frozenset({1, 3, 6})
    assert detect_window_period([[every, odd]], num_rounds=6) == 2
    assert detect_window_period([[every, every]], num_rounds=6) == 1


def test_masks_made_for_another_pipeline_are_rejected(tile):
    # Masks name primitives by key, so they apply in any order and to any
    # part of their pipeline
    reordered = dict(tile.masks, keys=[list(reversed(k)) for k in tile.masks["keys"]],
                     classes=[list(reversed(c)) for c in tile.masks["classes"]])
    assert tile.predecoder(reordered).window_period == 2
    # Masks that lack one of the pipeline's primitives
    stale = dict(tile.masks, keys=[k[1:] for k in tile.masks["keys"]],
                 classes=[c[1:] for c in tile.masks["classes"]])
    with pytest.raises(ValueError, match="different pipeline"):
        tile.predecoder(stale)
    short = dict(tile.masks, classes=tile.masks["classes"][:-1], keys=None)
    with pytest.raises(ValueError, match="do not match"):
        tile.predecoder(short)


def test_software_arqade_refuses_masks(tile):
    classes = {p._class: [p] for stage in tile.stages for p in stage[:1]}
    with pytest.raises(NotImplementedError):
        Arqade(3, tile.rounds, tile.builder.num_syndromes_per_round, tile.code.num_qubits,
               tile.code.get_logical_ops(Pauli.X), False, classes, window_masks=tile.masks)


def gpu_available():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


GPU_CASES = [pytest.param(None, id="numpy")] + [
    pytest.param(graph_shots, id=name,
                 marks=pytest.mark.skipif(not gpu_available(), reason="needs a GPU"))
    for graph_shots, name in ((0, "cupy"), (128, "cupy-graph"))]


@pytest.mark.parametrize("graph_shots", GPU_CASES)
def test_the_batched_predecoder_applies_masks_as_the_cpu_one_does(tile, graph_shots):
    '''
        With one primitive per stage (so stages are syndrome-disjoint), the
        batched predecoder with masks matches CPU Arqade with them, and
        differs from it without. The masks are the ones made for the
        one-stage-per-class pipeline, applied by primitive key.
    '''
    singles = [[p] for stage in tile.stages for p in stage]
    cpu = Arqade(tile.distance, tile.rounds, tile.builder.num_syndromes_per_round,
                 tile.code.num_qubits, tile.code.get_logical_ops(Pauli.X), True, singles,
                 window_masks=tile.masks)
    dets, _ = tile.samples(3000)
    obs, residual = [], []
    for shot in dets:
        syndromes = tile.syndromes.to_rounds(shot)
        obs.append(cpu.decode_batch(syndromes)[0])
        residual.append(tile.syndromes.to_detectors(syndromes, shot))

    def batched(masks):
        tables = PredecoderTables.from_arqade_pipeline(
            singles, tile.builder.num_syndromes_per_round, tile.rounds,
            len(tile.code.get_logical_ops(Pauli.X)), tile.syndromes, window_masks=masks)
        if graph_shots is None:
            predecoder = BatchedPredecoder(tables)
        elif graph_shots == 0:
            import cupy
            predecoder = BatchedPredecoder(tables, xp=cupy)
        else:
            from arqade.gpu.graphed import GraphedPredecoder
            predecoder = GraphedPredecoder(tables, graph_shots)
        result = predecoder.decode_shots(dets, return_residual=True)
        return (tables, to_numpy(result.obs_flips),
                tile.syndromes.to_detectors(to_numpy(result.residual), dets),
                to_numpy(result.fire_counts))

    tables, masked_obs, masked_residual, masked_counts = batched(tile.masks)
    np.testing.assert_array_equal(masked_obs, np.array(obs))
    np.testing.assert_array_equal(masked_residual, np.array(residual))

    # Fire counts of primitives in the windows (rows; R is the subset pass)
    # they are disabled in: none masked, some without masks
    enabled = np.concatenate([s.enabled for s in tables.window_stages], axis=1)
    disabled = ~enabled[[tables.window_class(w) for w in range(tile.rounds + 1)]]
    plain_counts = batched(None)[3]
    assert masked_counts[disabled].sum() == 0
    assert plain_counts[disabled].sum() > 0
