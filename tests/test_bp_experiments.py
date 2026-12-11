'''
    Tests for the BP convergence experiments (osd_reduction,
    bp_hierarchical_decoding, relay_reduction) on their engines
    (`arqade.sim.bp_stats`).
'''

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from arqade.codes import registry
from arqade.sim import bp_stats
from arqade.sim.cli import SimConfig
from arqade.sim.instance import CodeInstance
from arqade.sim.noise import apply_noise
from arqade.sim.sampling import StimSampler

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
CODE = ("surface_code", "25,1,5")
NUM_SHOTS = 1000
# The BP-OSD experiments, which run on both engines
BPOSD_EXPERIMENTS = ["osd_reduction", "bp_hierarchical_decoding"]


def gpu_available():
    try:
        import cupy
        import cudaq_qec  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def script(name):
    '''An experiment script, imported as a module.'''
    sys.path.insert(0, str(EXPERIMENTS / name))
    return importlib.import_module(name)


def run(script, output_dir, engine="cpu"):
    _, instances = registry.resolve_all(*CODE[:1], [CODE[1]])
    options = {"engine": engine, "chunk_shots": 500, "device": 0, "array_module": "cupy",
               "cuda_graph_shots": None}
    cfg = SimConfig(CODE[0], instances, [5e-3], "si1000", NUM_SHOTS, str(output_dir), 0, seed=5,
                    num_workers=2, options=options)
    script.run_simulation(cfg)
    path = Path(output_dir, CODE[0], "si1000", f"[[{CODE[1]}]]", "e=0.0050", "results_0.json")
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def shots():
    '''Shots decoded on the CPU, with residuals.'''
    inst = CodeInstance.load(*CODE)
    circuit = apply_noise(inst.circuit, "si1000", 5e-3)
    bp_stats.init_worker(inst, circuit, inst.load_predecoder("Arqade", True), "bposd", 1, True,
                         None)
    dets, obs, _ = StimSampler(circuit.detector_error_model(), seed=1).sample(800)
    return bp_stats.decode_on_cpu(bp_stats._worker, dets, obs), dets


def test_empty_shots_are_trivial_and_converge_in_no_iterations(shots):
    s, dets = shots
    empty = ~dets.any(axis=1)
    assert not s.complex_mask[empty].any()
    assert (s.iterations[empty] == 0).all() and s.converged[empty].all()
    assert (s.iterations[~empty] > 0).all()


def test_only_complex_shots_have_their_residual_decoded(shots):
    s, _ = shots
    assert 0 < s.complex_mask.sum() < len(s.complex_mask)
    assert (s.residual_iterations[~s.complex_mask] == 0).all()
    assert (s.residual_iterations[s.complex_mask] > 0).all()


@pytest.mark.parametrize("name", BPOSD_EXPERIMENTS)
def test_histograms_count_every_shot(tmp_path, name):
    results = run(script(name), tmp_path)
    dists = results["bp_iteration_distribution"]
    complex_dists = (dists["complex"] if isinstance(dists["complex"], dict)
                     else {"": dists["complex"]})
    num_trivial = sum(dists["trivial"])
    num_complex = sum(sum(d) for d in complex_dists.values()) / len(complex_dists)
    assert num_trivial + num_complex == NUM_SHOTS
    assert all(len(d) == results["max_bp_iters"] + 1
               for d in [dists["trivial"], *complex_dists.values()])
    assert results["settings"]["decoder_impl"] == "stimbposd"


def test_osd_reduction_gives_bp_ten_times_the_iterations(tmp_path):
    results = run(script("osd_reduction"), tmp_path)
    hier = run(script("bp_hierarchical_decoding"), tmp_path / "hier")
    assert results["max_bp_iters"] == 10 * hier["max_bp_iters"]


@pytest.mark.skipif(not gpu_available(), reason="needs CuPy, CUDA-Q QEC and an NVIDIA GPU")
@pytest.mark.parametrize("name", BPOSD_EXPERIMENTS)
def test_engines_agree(tmp_path, name):
    '''
        The engines classify the same shots the same way. CUDA-Q's BP is not
        stimbposd's, but on this code it takes the same iterations on every
        shot, so even the histograms agree.
    '''
    cpu = run(script(name), tmp_path / "cpu")
    gpu = run(script(name), tmp_path / "gpu", engine="gpu")
    assert gpu["settings"]["decoder_impl"] == "cudaq"
    for key in ("convergence_rate", "osd_call_reduction", "bp_iteration_distribution"):
        assert gpu[key] == cpu[key], key


def test_extra_relay_legs_count_ensembles_beyond_the_minimum():
    relay_reduction = script("relay_reduction")
    from arqade.sim.decoders import RELAY_STOP_NCONV as n
    histogram = [0] * (n + 4)
    histogram[n], histogram[n + 1], histogram[n + 3] = 7, 2, 1
    # The old per-thread formula: sum over legs > n of (legs - n) * count
    assert relay_reduction.extra_relay_legs(histogram) == 2 * 1 + 1 * 3


def test_relay_reduction_runs_relay_bp_on_every_shot(tmp_path):
    relay_reduction = script("relay_reduction")
    from arqade.sim.bp_stats import MAX_RELAY_LEGS
    _, instances = registry.resolve_all(*CODE[:1], [CODE[1]])
    cfg = SimConfig(CODE[0], instances, [5e-3], "si1000", 400, str(tmp_path), 0, seed=5,
                    num_workers=2, options={"decoder": "relaybp5", "engine": "cpu"})
    relay_reduction.run_simulation(cfg)
    results = json.loads(Path(tmp_path, CODE[0], "relaybp5", "si1000", f"[[{CODE[1]}]]",
                              "e=0.0050", "results_0.json").read_text())
    legs = results["relay_leg_distribution"]
    assert sum(legs["trivial"]) + sum(legs["complex"]) == 400
    assert len(legs["trivial"]) == MAX_RELAY_LEGS + 1
    assert results["settings"]["decoder_impl"] == "relay-bp"


def test_the_gpu_engine_refuses_relay_bp(tmp_path):
    from arqade.sim.cli import ConfigError
    _, instances = registry.resolve_all(*CODE[:1], [CODE[1]])
    cfg = SimConfig(CODE[0], instances, [5e-3], "si1000", 10, str(tmp_path), 0,
                    options={"engine": "gpu"})
    with pytest.raises(ConfigError, match="relaybp5"):
        bp_stats.run_bp_experiment(cfg, ("x",), "results", None, None, decoder="relaybp5")


def test_the_modified_prediction_includes_arqades_partial_correction():
    '''
        A complex shot whose observable Arqade's fired primitives flipped,
        with nothing left for the residual decode to flip, is predicted
        correctly.
    '''
    one = np.array([[1]], dtype=np.uint8)
    zero = np.zeros((1, 1), dtype=np.uint8)
    shots = bp_stats.BpShots(obs=one, nonempty=np.array([True]), complex_mask=np.array([True]),
                             pre_obs=one, iterations=np.array([3]), converged=np.array([True]),
                             dec_obs=one, relay_legs=None, residual_iterations=np.array([2]),
                             residual_converged=np.array([True]), residual_obs=zero,
                             max_iterations=10)
    stats = script("bp_hierarchical_decoding").tally(shots)
    assert stats["logical_errors_unmodified"] == 0
    assert stats["logical_errors_modified"] == 0
