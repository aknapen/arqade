'''
    Tests for the compare_logical_error_rate experiment (predecoder+decoder
    against the decoder alone, on the same shots) on the LER engines, and for
    the paired tally and early stopping it uses.
'''

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from arqade.codes import registry
from arqade.sim.cli import ConfigError, SimConfig
from arqade.sim.tally import tally_paired

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments/logical_error_rate"
CODE = ("surface_code", "25,1,5")
NUM_SHOTS = 3000


@pytest.fixture(scope="module")
def scripts():
    sys.path.insert(0, str(EXPERIMENTS))
    import compare_logical_error_rate
    import logical_error_rate
    return compare_logical_error_rate, logical_error_rate


def config(output_dir, num_shots=NUM_SHOTS, **options):
    _, instances = registry.resolve_all(CODE[0], [CODE[1]])
    defaults = {"predecoder": "Arqade", "hardware": True, "decoder": "mwpm", "engine": "cpu",
                "decoder_impl": "auto", "chunk_shots": 1500, "device": 0,
                "array_module": "numpy", "cuda_graph_shots": None, "max_errors": None}
    return SimConfig(CODE[0], instances, [5e-3], "si1000", num_shots, str(output_dir), 0,
                     seed=13, num_workers=2, options={**defaults, **options})


def results(output_dir, cfg, stem):
    o = cfg.options
    path = (Path(output_dir) / CODE[0] / o["decoder"] / o["predecoder"] / "si1000" /
            f"[[{CODE[1]}]]" / "e=0.0050" / f"{stem}_0.json")
    return json.loads(path.read_text())


def test_the_paired_tally_compares_shot_by_shot():
    obs = np.array([[1], [0], [1], [0], [1]], dtype=np.uint8)
    complex_mask = np.array([False, False, True, True, False])
    pre_obs = np.array([[1], [1], [0], [0], [0]], dtype=np.uint8)
    dec_obs = np.array([[0], [0], [1], [1], [0]], dtype=np.uint8)
    # The hierarchy predicts pre_obs on shots 0, 1 and 4, dec_obs on 2 and 3
    assert tally_paired(complex_mask, pre_obs, dec_obs, obs) == {
        "num_errors_both": 2,              # shots 3 and 4
        "num_errors_hierarchy_only": 1,    # shot 1
        "num_errors_decoder_only": 1,      # shot 0
    }


def test_each_setup_matches_the_ler_experiment(scripts, tmp_path):
    '''
        Setup A counts what the LER experiment counts with the predecoder,
        and setup B what it counts with no predecoder, on the same shots.
    '''
    compare, ler = scripts
    cmp_cfg = config(tmp_path / "compare")
    compare.run_simulation(cmp_cfg)
    comparison = results(tmp_path / "compare", cmp_cfg, "ler_comp")

    with_predecoder = config(tmp_path / "ler")
    without = config(tmp_path / "ler", predecoder="None")
    ler.run_simulation(with_predecoder)
    ler.run_simulation(without)
    a, b = results(tmp_path / "ler", with_predecoder, "ler"), results(tmp_path / "ler", without, "ler")

    cells = comparison["cells"]
    assert comparison["n_shots"] == NUM_SHOTS and comparison["stopped_on"] == "num_shots"
    assert cells["n11_both"] + cells["n10_A_only"] == a["num_l1_errors"] + a["num_l2_errors"]
    assert cells["n11_both"] + cells["n01_B_only"] == b["num_l1_errors"] + b["num_l2_errors"]
    assert comparison["n_l1_shots"] == a["num_l1_shots"]
    assert cells["n10_A_only"] + cells["n01_B_only"] > 0  # the setups do differ


def test_engines_agree(scripts, tmp_path):
    pytest.importorskip("cudaq_qec")
    compare, _ = scripts
    cpu, gpu = config(tmp_path / "cpu"), config(tmp_path / "gpu", engine="gpu")
    compare.run_simulation(cpu)
    compare.run_simulation(gpu)
    for key in ("n_shots", "n_l1_shots", "cells"):
        assert results(tmp_path / "gpu", gpu, "ler_comp")[key] == \
            results(tmp_path / "cpu", cpu, "ler_comp")[key], key


def test_a_point_stops_once_both_setups_have_enough_errors(scripts, tmp_path):
    compare, _ = scripts
    cfg = config(tmp_path, num_shots=50_000, max_errors=5)
    compare.run_simulation(cfg)
    comparison = results(tmp_path, cfg, "ler_comp")
    cells = comparison["cells"]
    assert comparison["stopped_on"] == "max_errors"
    assert comparison["n_shots"] < 50_000 and comparison["num_shots_requested"] == 50_000
    assert min(cells["n11_both"] + cells["n10_A_only"],
               cells["n11_both"] + cells["n01_B_only"]) >= 5


def test_pinball_runs_on_the_cpu_engine_only(scripts, tmp_path):
    compare, _ = scripts
    cfg = config(tmp_path, predecoder="Pinball")
    compare.run_simulation(cfg)
    assert results(tmp_path, cfg, "ler_comp")["n_shots"] == NUM_SHOTS
    with pytest.raises(ConfigError, match="engine cpu"):
        compare.run_simulation(config(tmp_path / "gpu", predecoder="Pinball", engine="gpu"))


def test_the_comparison_needs_a_predecoder(scripts, tmp_path):
    compare, _ = scripts
    with pytest.raises(ConfigError, match="predecoder"):
        compare.run_simulation(config(tmp_path, predecoder="None"))
