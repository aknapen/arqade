'''
    Tests for predecoders built against a circuit layout (`CircuitLayout`)
    rather than the regular convention, on a code whose circuits declare the
    detectors of both bases (tests/layout_code.py, from Stim's circuits):
    the build saves the layout, `arqade.sim` places each detector where it
    says, and the batched (GPU) predecoder and both engines agree with the CPU
    predecoder.
'''

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from qldpc.objects import Pauli

import arqade.arqade_builder
from arqade.build_predecoder import build_predecoder
from arqade.codes import registry
from arqade.codes.registry import CodeSpec, DataQubitIDs, Enumerated
from arqade.gpu.batched import BatchedPredecoder, build_predecoder as build_batched, to_numpy
from arqade.sim import bp_stats
from arqade.sim.cli import SimConfig
from arqade.sim.debug import build_dem_error_explanations
from arqade.sim.instance import CodeInstance
from arqade.sim.noise import apply_noise
from arqade.sim.sampling import StimSampler

CODE = "layout_test_code"
NOISE = ("si1000", 4e-3)
SCRIPT = Path(__file__).resolve().parents[1] / "experiments/logical_error_rate/logical_error_rate.py"


def gpu_available():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    '''The test code, registered and built (d = 3 and 5) into a temporary directory.'''
    root = tmp_path_factory.mktemp("predecoders")
    registry.register(CodeSpec(name=CODE, display_name="Layout Test Code", module="layout_code",
                               instances=Enumerated.of((9, 1, 3), (25, 1, 5)),
                               data_qubit_ids=DataQubitIDs.CODE_ATTR, default_decoder="mwpm",
                               predecoder_root=root))
    with pytest.MonkeyPatch.context() as patch:
        # The builder parses the error model over one process per CPU
        patch.setattr(arqade.arqade_builder, "cpu_count", lambda: 4)
        build_predecoder(CODE, [(9, 1, 3), (25, 1, 5)], "si1000", True, str(root / CODE))
    yield root
    registry.unregister(CODE)


@pytest.fixture(scope="module")
def inst(built):
    return CodeInstance.load(CODE, "25,1,5")


@pytest.fixture(scope="module")
def shots(inst):
    '''Sampled shots, and random dense syndromes, which stress the stages harder.'''
    dem = apply_noise(inst.circuit, *NOISE).detector_error_model()
    sampled, _, _ = StimSampler(dem, seed=3).sample(300)
    rng = np.random.default_rng(3)
    dense = (rng.random((100, inst.circuit.num_detectors)) < 0.2).astype(np.uint8)
    return np.concatenate([sampled, dense])


def test_the_build_saves_a_layout_of_one_basis(inst):
    from arqade.circuit_layout import CircuitLayout
    x_detectors = [d.id for d in CircuitLayout(inst.circuit).detectors(basis=Pauli.X)]
    layout = inst.layout
    assert not layout.is_regular
    assert layout.num_detectors == inst.circuit.num_detectors
    assert layout.tracked.tolist() == x_detectors
    assert (inst.num_syndromes, inst.syndrome_rounds) == (12, 6)


def cpu_reference(inst, dets):
    predecoder = inst.load_predecoder("Arqade", True)
    obs, complex_mask, residual = [], [], []
    for shot in dets:
        syndromes = inst.layout.to_rounds(shot)
        flips, is_complex = predecoder.decode_batch(syndromes)
        obs.append(flips)
        complex_mask.append(bool(is_complex))
        residual.append(inst.layout.to_detectors(syndromes, shot))
    return np.array(obs), np.array(complex_mask), np.array(residual)


GPU_CASES = [pytest.param(None, id="numpy")] + [
    pytest.param(graph_shots, id=name,
                 marks=pytest.mark.skipif(not gpu_available(), reason="needs a GPU"))
    for graph_shots, name in ((0, "cupy"), (128, "cupy-graph"))]


@pytest.mark.parametrize("graph_shots", GPU_CASES)
def test_the_batched_predecoder_matches_the_cpu_one(inst, shots, graph_shots):
    obs, complex_mask, residual = cpu_reference(inst, shots)
    assert 0 < complex_mask.sum() < len(complex_mask)

    predecoder = (BatchedPredecoder.from_instance(inst) if graph_shots is None
                  else build_batched(inst, "cupy", cuda_graph_shots=graph_shots))
    result = predecoder.decode_shots(shots, return_residual=True)
    np.testing.assert_array_equal(to_numpy(result.obs_flips), obs)
    np.testing.assert_array_equal(to_numpy(result.complex_mask), complex_mask)
    np.testing.assert_array_equal(inst.layout.to_detectors(to_numpy(result.residual), shots),
                                  residual)
    # The predecoder sees only the tracked detectors
    np.testing.assert_array_equal(to_numpy(result.input_weight),
                                  inst.layout.tracked_detectors(shots).sum(axis=1))


def test_residuals_keep_the_untracked_detectors(inst, shots):
    _, complex_mask, residual = cpu_reference(inst, shots)
    untracked = np.setdiff1d(np.arange(inst.layout.num_detectors), inst.layout.tracked)
    np.testing.assert_array_equal(residual[:, untracked], shots[:, untracked])


def test_pinball_needs_the_regular_layout(inst):
    with pytest.raises(ValueError, match="regular"):
        inst.load_predecoder("Pinball")


def test_failure_reports_name_the_untracked_detectors(inst):
    explanations = build_dem_error_explanations(apply_noise(inst.circuit, *NOISE), inst.layout)
    assert any("untracked_detectors=[]" not in e for e in explanations)
    assert any("syndromes(round,idx)=[]" not in e for e in explanations)


@pytest.fixture(scope="module")
def ler():
    sys.path.insert(0, str(SCRIPT.parent))
    import logical_error_rate
    return logical_error_rate


def ler_counts(ler, output_dir, **options):
    _, instances = registry.resolve_all(CODE, ["25,1,5"])
    defaults = {"predecoder": "Arqade", "hardware": True, "decoder": "mwpm", "engine": "cpu",
                "decoder_impl": "auto", "chunk_shots": 1500, "device": 0,
                "array_module": "numpy", "cuda_graph_shots": None}
    cfg = SimConfig(CODE, instances, [NOISE[1]], NOISE[0], 3000, str(output_dir), 0, seed=9,
                    num_workers=2, options={**defaults, **options})
    ler.run_simulation(cfg)
    path = Path(output_dir, CODE, "mwpm", "Arqade", NOISE[0], "[[25,1,5]]", "e=0.0040",
                "ler_0.json")
    data = json.loads(path.read_text())
    return ({k: data[k] for k in ("num_l1_shots", "num_l1_errors", "num_l2_shots",
                                  "num_l2_errors", "num_undetectable_errors")},
            {k: v for k, v in data["predecoder"].items() if k not in ("seconds", "fires")})


@pytest.mark.parametrize("options", [
    pytest.param({}, id="numpy"),
    pytest.param({"array_module": "cupy", "cuda_graph_shots": 1000}, id="cupy-graph",
                 marks=pytest.mark.skipif(not gpu_available(), reason="needs a GPU"))])
def test_the_ler_engines_count_the_same(ler, built, tmp_path, options):
    pytest.importorskip("cudaq_qec")
    cpu = ler_counts(ler, tmp_path / "cpu")
    gpu = ler_counts(ler, tmp_path / "gpu", engine="gpu", **options)
    assert cpu[0]["num_l2_shots"] > 0  # the decoder path is exercised
    assert gpu == cpu


def test_bp_decodes_the_residuals_of_the_complex_shots(inst, shots):
    circuit = apply_noise(inst.circuit, *NOISE)
    bp_stats.init_worker(inst, circuit, inst.load_predecoder("Arqade", True), "bposd", 1, True,
                         None)
    dets = shots[:300]
    decoded = bp_stats.decode_on_cpu(bp_stats._worker, dets, np.zeros((len(dets), 1), np.uint8))
    assert decoded.complex_mask.any()
    assert (decoded.residual_iterations[decoded.complex_mask] > 0).all()
