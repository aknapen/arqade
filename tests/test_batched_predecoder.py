'''
    Tests that the batched predecoder (arqade.gpu) reproduces the CPU
    predecoder bit for bit: the same observable predictions, the same
    complex/simple decision, the same residual syndromes, and the same
    primitives firing in the same windows, on every built pipeline.
'''

import collections
from pathlib import Path

import numpy as np
import pytest

from arqade.arqade_builder import Primitive
from arqade.build_files import PRIMITIVES_FILE, build_contents, load_code, load_pipeline
from arqade.codes import registry
from arqade.gpu.batched import BatchedPredecoder, get_array_module, to_numpy
from arqade.gpu.tables import PredecoderTables, StageTableError
from arqade.predecoders import Arqade
from arqade.sim.instance import CodeInstance
from arqade.sim.noise import apply_noise
from arqade.sim.sampling import StimSampler

ROOT = registry.DEFAULT_PREDECODER_ROOT
# Every built pipeline of a registered code
BUILT = sorted(ROOT / name / str(instance) for name in registry.names()
               for instance in registry.built_instances(name)
               if (ROOT / name / str(instance) / PRIMITIVES_FILE).exists()
               and build_contents(ROOT / name / str(instance))["pipeline"])


def load(directory: Path):
    '''
        The pieces of a built instance the comparison needs, read straight from
        disk, with the rounds and syndrome layout the simulations use (codes
        whose detectors are placed by a saved layout, or that run more than d
        SM rounds, do not follow the regular d + 1 rounds).
    '''
    code = load_code(directory)
    pipeline = load_pipeline(directory)
    inst = CodeInstance.load(directory.parent.name, directory.name.strip("[]"),
                             directory.parent.parent)
    return code, pipeline, inst.syndrome_rounds, inst.layout


def shots(code, rounds, seed=0):
    '''
        Sampled shots at a high error rate, and random dense syndromes, which
        stress the order of stages much harder than physical noise does.
    '''
    num_detectors = code["circuit"].num_detectors
    dem = apply_noise(code["circuit"], "si1000", 5e-3).detector_error_model()
    sampled, _, _ = StimSampler(dem, seed=seed).sample(200)

    rng = np.random.default_rng(seed)
    dense = [(rng.random((100, num_detectors)) < q).astype(np.uint8) for q in (0.1, 0.3)]
    return np.concatenate([sampled] + dense)


def cpu_reference(code, pipeline, rounds, layout, dets, tables):
    '''
        The CPU Arqade's output, shot by shot, in the batched predecoder's
        format.
    '''
    N = code["num_syndromes"]
    l1 = Arqade(rounds - 1, rounds, N, code["num_qubits"], code["observables"], True,
                pipeline, debug=True)
    index_of = {id(p): i for i, p in enumerate(tables.primitives)}

    obs, complex_mask, residual = [], [], []
    fire_counts = np.zeros((rounds + 1, tables.num_primitives), dtype=np.int64)
    for shot in dets:
        syndromes = layout.to_rounds(shot)

        flips, is_complex = l1.decode_batch(syndromes)
        obs.append(flips)
        complex_mask.append(bool(is_complex))
        residual.append(syndromes.reshape(-1).copy())
        for window, p in l1.get_last_fired_primitives():
            fire_counts[rounds if window == -1 else window, index_of[id(p)]] += 1

    return np.array(obs), np.array(complex_mask), np.array(residual), fire_counts


@pytest.mark.parametrize("directory", BUILT, ids=lambda d: f"{d.parent.name}/{d.name}")
def test_batched_matches_cpu_arqade(directory):
    code, pipeline, rounds, layout = load(directory)
    tables = PredecoderTables.from_arqade_pipeline(pipeline, code["num_syndromes"], rounds,
                                                   len(code["observables"]), layout)
    dets = shots(code, rounds)

    expected = cpu_reference(code, pipeline, rounds, layout, dets, tables)
    result = BatchedPredecoder(tables).decode_shots(dets, return_residual=True)

    np.testing.assert_array_equal(result.obs_flips, expected[0])
    np.testing.assert_array_equal(result.complex_mask, expected[1])
    np.testing.assert_array_equal(result.residual[:, :expected[2].shape[1]], expected[2])
    np.testing.assert_array_equal(result.fire_counts, expected[3])
    placed = layout.to_rounds(dets).reshape(len(dets), -1)
    np.testing.assert_array_equal(result.input_weight, placed.sum(axis=1))
    np.testing.assert_array_equal(result.residual_weight, expected[2].sum(axis=1))


def gpu_available():
    try:
        cupy = get_array_module("cupy")
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


GPU_CASES = ["surface_code/[[25,1,5]]", "color_code/[[37,1,7]]", "bb_code/[[72,12,6]]",
             "gb_code/[[128,16,8]]"]


@pytest.mark.skipif(not gpu_available(), reason="needs CuPy and an NVIDIA GPU")
@pytest.mark.parametrize("case", GPU_CASES)
def test_gpu_matches_cpu_batched(case):
    code, pipeline, rounds, layout = load(ROOT / case)
    tables = PredecoderTables.from_arqade_pipeline(pipeline, code["num_syndromes"], rounds,
                                                   len(code["observables"]), layout)
    dets = shots(code, rounds, seed=1)

    expected = BatchedPredecoder(tables).decode_shots(dets, return_residual=True)
    result = BatchedPredecoder(tables, xp=get_array_module("cupy")).decode_shots(
        dets, return_residual=True)

    for field in ("obs_flips", "complex_mask", "residual", "fire_counts", "input_weight",
                  "residual_weight"):
        np.testing.assert_array_equal(to_numpy(getattr(result, field)),
                                      getattr(expected, field), err_msg=field)


@pytest.mark.skipif(not gpu_available(), reason="needs CuPy and an NVIDIA GPU")
@pytest.mark.parametrize("case", GPU_CASES)
def test_cuda_graph_matches_cpu_batched(case):
    from arqade.gpu.graphed import GraphedPredecoder

    code, pipeline, rounds, layout = load(ROOT / case)
    tables = PredecoderTables.from_arqade_pipeline(pipeline, code["num_syndromes"], rounds,
                                                   len(code["observables"]), layout)
    dets = shots(code, rounds, seed=2)

    expected = BatchedPredecoder(tables).decode_shots(dets, return_residual=True)
    # Replays of 150 shots: two full ones, then one padded with empty shots
    graphed = GraphedPredecoder(tables, graph_shots=150)
    result = graphed.decode_shots(dets, return_residual=True)

    for field in ("obs_flips", "complex_mask", "residual", "fire_counts", "input_weight",
                  "residual_weight"):
        np.testing.assert_array_equal(to_numpy(getattr(result, field)),
                                      getattr(expected, field), err_msg=field)

    # Replaying the same graph again, for fewer shots than it holds
    again = graphed.decode_shots(dets[:7])
    np.testing.assert_array_equal(to_numpy(again.obs_flips), expected.obs_flips[:7])


@pytest.mark.skipif(not gpu_available(), reason="needs CuPy and an NVIDIA GPU")
def test_cuda_graph_handles_one_primitive_stages():
    '''A stage of one primitive has (2N, 1) and (1, K) matrices, whose size-1
    dimensions CuPy may give any stride.'''
    from arqade.gpu.graphed import GraphedPredecoder

    stages = [[Primitive([(1, 0), (1, 1)], [0], "bulk_space_like")],
              [Primitive([(0, 2), (1, 2)], [], "bulk_time_like"),
               Primitive([(1, 1)], [0], "bulk_space_like")]]
    tables = PredecoderTables.from_arqade_pipeline(stages, 3, 3, 1)
    dets = (np.random.default_rng(0).random((300, 9)) < 0.4).astype(np.uint8)

    expected = BatchedPredecoder(tables).decode_shots(dets, return_residual=True)
    result = GraphedPredecoder(tables, graph_shots=128).decode_shots(dets, return_residual=True)
    for field in ("obs_flips", "complex_mask", "residual", "fire_counts"):
        np.testing.assert_array_equal(to_numpy(getattr(result, field)),
                                      getattr(expected, field), err_msg=field)


@pytest.mark.skipif(not gpu_available(), reason="needs CuPy and an NVIDIA GPU")
def test_cuda_graphs_are_freed_without_the_garbage_collector():
    '''Otherwise a forked CPU worker's garbage collector may try to free them,
    which fails without a CUDA context.'''
    import gc
    import weakref
    from arqade.gpu.graphed import GraphedPredecoder

    code, pipeline, rounds, layout = load(ROOT / GPU_CASES[0])
    tables = PredecoderTables.from_arqade_pipeline(pipeline, code["num_syndromes"], rounds,
                                                   len(code["observables"]), layout)
    graphed = GraphedPredecoder(tables, graph_shots=64)
    graphed.decode_shots(shots(code, rounds)[:10])
    graph = weakref.ref(next(iter(graphed._graphs.values())))

    gc.disable()
    try:
        del graphed
        assert graph() is None
    finally:
        gc.enable()


def test_a_stage_whose_primitives_share_a_syndrome_is_refused():
    stage = [Primitive([(1, 0), (1, 1)], [], "bulk_space_like"),
             Primitive([(1, 1), (1, 2)], [], "bulk_space_like")]
    with pytest.raises(StageTableError, match="share window positions"):
        PredecoderTables.from_arqade_pipeline([stage], 3, 2, 1)


def test_fire_counts_have_a_row_for_the_subset_pass():
    stage = [Primitive([(0, 0)], [0], "subset")]
    tables = PredecoderTables.from_arqade_pipeline([stage], 1, 2, 1)
    result = BatchedPredecoder(tables).decode_shots(np.array([[0, 1]]))
    # The final round's syndrome is only seen as a "previous" round in the subset pass
    assert to_numpy(result.fire_counts).tolist() == [[0], [0], [1]]
    assert result.obs_flips.tolist() == [[1]]
    assert not result.complex_mask[0]
