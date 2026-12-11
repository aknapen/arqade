'''
    Tests for Arqade as a CUDA-Q QEC decoder plugin (arqade.gpu.cudaq_decoder).
'''

import numpy as np
import pytest

qec = pytest.importorskip("cudaq_qec")

import arqade.gpu.cudaq_decoder  # registers the "arqade" decoder
from arqade.gpu.batched import BatchedPredecoder
from arqade.sim.decoders import dem_matrices
from arqade.sim.instance import CodeInstance
from arqade.sim.noise import apply_noise
from arqade.sim.sampling import StimSampler

CODE = ("surface_code", "25,1,5")
BPOSD_PARAMS = dict(use_sparsity=True, use_osd=True, osd_method=3, osd_order=10,
                    max_iterations=50, bp_batch_size=512)


@pytest.fixture(scope="module")
def setup():
    inst = CodeInstance.load(*CODE)
    dem = apply_noise(inst.circuit, "si1000", 5e-3).detector_error_model()
    H, priors, O = dem_matrices(dem)
    dets, obs, _ = StimSampler(dem, seed=3).sample(512)
    predecoded = BatchedPredecoder.from_instance(inst).decode_shots(dets)
    return H, priors, O, dets, predecoded


def arqade(H, O, **params):
    return qec.get_decoder("arqade", H, O=O, code_name=CODE[0], instance=CODE[1],
                           array_module="numpy", **params)


def test_predecoder_alone(setup):
    H, _, O, dets, predecoded = setup
    result = arqade(H, O).decode_batch(dets)

    np.testing.assert_array_equal(result.result, predecoded.obs_flips)
    np.testing.assert_array_equal(result.converged, ~predecoded.complex_mask)
    stats = result.batch_opt_results
    np.testing.assert_array_equal(stats["predecoded"], ~predecoded.complex_mask)
    np.testing.assert_array_equal(stats["residual_weight"], predecoded.residual_weight)
    np.testing.assert_array_equal(stats["fire_counts"], predecoded.fire_counts)


def test_unresolved_shots_go_to_the_global_decoder(setup):
    H, priors, O, dets, predecoded = setup
    complex_shots = np.flatnonzero(predecoded.complex_mask)
    assert 0 < complex_shots.size < len(dets)

    result = arqade(H, O, global_decoder="nv-qldpc-decoder",
                    global_decoder_params=dict(error_rate_vec=priors, **BPOSD_PARAMS)
                    ).decode_batch(dets)

    # Shots the predecoder resolved keep its prediction...
    resolved = ~predecoded.complex_mask
    np.testing.assert_array_equal(result.result[resolved], predecoded.obs_flips[resolved])
    # ...and the rest get the global decoder's, from their original syndromes
    direct = qec.get_decoder("nv-qldpc-decoder", H, error_rate_vec=priors,
                             O=O.toarray().astype(np.uint8), **BPOSD_PARAMS)
    np.testing.assert_array_equal(result.result[complex_shots],
                                  direct.decode_batch(dets[complex_shots]).result)


def test_a_global_decoder_returning_errors_is_mapped_to_observables(setup):
    '''A decoder not given O returns error mechanisms, which O maps to observables.'''
    H, priors, O, dets, predecoded = setup
    complex_shots = np.flatnonzero(predecoded.complex_mask)
    params = dict(error_rate_vec=priors, merge_strategy="smallest_weight")

    with_o = arqade(H, O, global_decoder="pymatching", global_decoder_params=params)
    errors = qec.get_decoder("pymatching", H, **params).decode_batch(dets[complex_shots]).result
    expected = ((np.asarray(errors) > 0.5).astype(np.int64) @ O.toarray().T) % 2
    np.testing.assert_array_equal(with_o.decode_batch(dets).result[complex_shots], expected)


def test_single_shot_decode_matches_the_batch(setup):
    H, _, O, dets, predecoded = setup
    decoder = arqade(H, O)
    batch = decoder.decode_batch(dets[:20])
    for shot in range(20):
        single = decoder.decode(dets[shot])
        assert list(single.result) == list(batch.result[shot])
        assert single.converged == batch.converged[shot]
        assert single.opt_results["predecoded"] == bool(batch.converged[shot])
        assert single.opt_results["input_weight"] == int(dets[shot].sum())


def test_invalid_parameters_are_refused(setup):
    H, _, O, _, _ = setup
    with pytest.raises(Exception, match="shape"):
        arqade(H, O[:, :-1])
    with pytest.raises(Exception, match="detectors"):
        arqade(H[:-1], O)
    with pytest.raises(Exception, match="unknown"):
        arqade(H, O, no_such_parameter=1)


def gpu_available():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not gpu_available(), reason="needs CuPy and an NVIDIA GPU")
def test_gpu_predecoder_matches_cpu(setup):
    H, _, O, dets, _ = setup
    cpu = arqade(H, O).decode_batch(dets)
    gpu = qec.get_decoder("arqade", H, O=O, code_name=CODE[0], instance=CODE[1],
                          array_module="cupy", cuda_device_id=0).decode_batch(dets)
    np.testing.assert_array_equal(gpu.result, cpu.result)
    np.testing.assert_array_equal(gpu.converged, cpu.converged)
