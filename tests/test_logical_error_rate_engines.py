'''
    Tests that the GPU engine of the logical error rate experiment counts
    exactly what the CPU engine counts, given the same seeded shots: both
    engines sample each task the same way, the batched predecoder is
    bit-exact with the CPU one, and the decoders compared here are
    deterministic.
'''

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cudaq_qec")

from arqade.codes import registry
from arqade.sim.cli import ConfigError, SimConfig

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/logical_error_rate/logical_error_rate.py"


@pytest.fixture(scope="module")
def ler():
    # Imported as a regular module, so the GPU engine's spawned workers can
    # import it too (they inherit sys.path)
    sys.path.insert(0, str(SCRIPT.parent))
    import logical_error_rate
    return logical_error_rate


def config(output_dir, code=("surface_code", "25,1,5"), **options):
    _, instances = registry.resolve_all(code[0], [code[1]])
    defaults = {"predecoder": "Arqade", "hardware": True, "decoder": "mwpm", "engine": "cpu",
                "decoder_impl": "auto", "chunk_shots": 1500, "device": 0,
                "array_module": "numpy", "cuda_graph_shots": None}
    return SimConfig(code[0], instances, [5e-3], "si1000", 3000, str(output_dir), 0, seed=7,
                     num_workers=2, options={**defaults, **options})


def point_path(output_dir, cfg, tree=None, suffix="json"):
    o = cfg.options
    root = Path(output_dir) / tree if tree else Path(output_dir)
    return (root / cfg.code_name / o["decoder"] / o["predecoder"] / cfg.noise_model /
            str(cfg.instances[0]) / "e=0.0050" / f"ler_0.{suffix}")


def full_results(output_dir, cfg):
    return json.loads(point_path(output_dir, cfg).read_text())


def results(output_dir, cfg):
    data = full_results(output_dir, cfg)
    return {k: data[k] for k in ("num_shots", "num_l1_shots", "num_l1_errors",
                                 "num_l2_shots", "num_l2_errors", "num_undetectable_errors")}


def comparable(summary):
    '''A predecoder summary without what only one engine records, or varies run to run.'''
    return {k: v for k, v in summary.items() if k not in ("seconds", "fires")}


def gpu_available():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


CASES = [
    pytest.param({"predecoder": "Arqade"}, id="arqade-mwpm"),
    pytest.param({"predecoder": "None"}, id="none-mwpm"),
    pytest.param({"predecoder": "Arqade", "decoder": "bposd", "decoder_impl": "cpu"},
                 id="arqade-bposd-cpu"),
    # Replays of 1000 shots: two per 1500-shot batch, the second one padded
    pytest.param({"predecoder": "Arqade", "array_module": "cupy", "cuda_graph_shots": 1000},
                 id="arqade-mwpm-cupy-graph",
                 marks=pytest.mark.skipif(not gpu_available(), reason="needs a GPU")),
    pytest.param({"predecoder": "Arqade", "array_module": "cupy", "cuda_graph_shots": 0},
                 id="arqade-mwpm-cupy",
                 marks=pytest.mark.skipif(not gpu_available(), reason="needs a GPU")),
]


@pytest.mark.parametrize("options", CASES)
def test_engines_count_the_same(ler, tmp_path, options):
    cpu = config(tmp_path / "cpu", **{**options, "engine": "cpu", "decoder_impl": "auto"})
    gpu = config(tmp_path / "gpu", **{**options, "engine": "gpu"})
    ler.run_simulation(cpu)
    ler.run_simulation(gpu)

    expected = results(tmp_path / "cpu", cpu)
    assert expected["num_l2_shots"] > 0  # the decoder path is exercised
    assert results(tmp_path / "gpu", gpu) == expected

    # Both engines gather the same predecoder statistics from the same shots
    cpu_full, gpu_full = full_results(tmp_path / "cpu", cpu), full_results(tmp_path / "gpu", gpu)
    if options["predecoder"] == "None":
        assert "predecoder" not in cpu_full and "predecoder" not in gpu_full
        return
    assert comparable(gpu_full["predecoder"]) == comparable(cpu_full["predecoder"])
    for engine, out, cfg in (("cpu", tmp_path / "cpu", cpu), ("gpu", tmp_path / "gpu", gpu)):
        detail = np.load(point_path(out, cfg, "predecoder_detail", "npz"))
        assert detail["input_weight_hist"].sum() == 3000
        assert detail["residual_weight_hist"].sum() == expected["num_l2_shots"]


def test_gpu_engine_records_fire_counts(ler, tmp_path):
    cfg = config(tmp_path, engine="gpu")
    ler.run_simulation(cfg)
    fires = full_results(tmp_path, cfg)["predecoder"]["fires"]
    detail = np.load(point_path(tmp_path, cfg, "predecoder_detail", "npz"))

    total = int(detail["fire_counts"].sum())
    assert total > 0
    assert sum(fires["by_class"].values()) == sum(fires["by_stage"]) == total
    assert fires["decode_windows"] + fires["subset_pass"] == total
    assert fires["subset_pass"] > 0  # the rebuilt surface code ends in a subset stage
    assert fires["stages_never_fired"] == [k for k, n in enumerate(fires["by_stage"]) if n == 0]
    assert len(detail["primitive_class"]) == detail["fire_counts"].shape[1]


def test_gpu_engine_with_a_cudaq_decoder(ler, tmp_path):
    '''CUDA-Q's BP+OSD isn't the CPU one, so only check the run is complete and sane.'''
    cfg = config(tmp_path, decoder="bposd", engine="gpu")
    ler.run_simulation(cfg)
    counts = results(tmp_path, cfg)
    assert counts["num_l1_shots"] + counts["num_l2_shots"] == 3000
    assert 0 < counts["num_l1_errors"] + counts["num_l2_errors"] < 3000 * 0.2


@pytest.mark.parametrize("options", [{"predecoder": "Pinball"},
                                     {"predecoder": "Arqade", "hardware": False}])
def test_gpu_engine_refuses_cpu_only_predecoders(ler, tmp_path, options):
    with pytest.raises(ConfigError, match="engine cpu"):
        ler.run_simulation(config(tmp_path, engine="gpu", **options))


def test_cudaq_decoders_need_the_gpu_engine(ler, tmp_path):
    with pytest.raises(ConfigError, match="engine gpu"):
        ler.run_simulation(config(tmp_path, decoder="bposd", decoder_impl="cudaq"))
