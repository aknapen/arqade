'''
    Tests for the decoder_latency experiment on arqade/sim.
'''

import json
import sys
from pathlib import Path

import pytest

from arqade.codes import registry
from arqade.sim.cli import SimConfig

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/decoder_latency/decoder_latency.py"


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(SCRIPT.parent))
    import decoder_latency
    return decoder_latency


def run(script, output_dir, decoder):
    _, instances = registry.resolve_all("surface_code", ["25,1,5"])
    options = {"predecoder": "Arqade", "hardware": True, "decoder": decoder,
               "bin_width_ns": 100}
    cfg = SimConfig("surface_code", instances, [5e-3], "si1000", 600, str(output_dir), 0,
                    seed=3, num_workers=2, options=options)
    script.run_simulation(cfg)
    path = Path(output_dir, "surface_code", decoder, "Arqade", "si1000", "[[25,1,5]]",
                "e=0.0050", "latency_0.json")
    return json.loads(path.read_text())


@pytest.mark.parametrize("decoder", ["mwpm", "bposd", "relaybp5"])
def test_every_shot_is_timed_once(script, tmp_path, decoder):
    results = run(script, tmp_path, decoder)
    groups = (results["l1"], results["l2"])
    assert sum(g["num_shots"] for g in groups) == results["num_shots"] == 600
    for group in groups:
        assert sum(group["histogram"].values()) == group["num_shots"]
        keys = [int(k) for k in group["histogram"]]
        assert keys == sorted(keys) and all(k % 100 == 0 for k in keys)
    by_weight = results["by_syndrome_weight"]
    assert sum(g[x]["num_shots"] for g in by_weight.values() for x in ("l1", "l2")) == 600
    assert results["min_latency_ns"] <= results["mean_latency_ns"] <= results["max_latency_ns"]
    assert results["settings"]["num_threads"] == results["num_threads"] == 2


def test_bp_decoders_record_their_iterations(script, tmp_path):
    results = run(script, tmp_path, "bposd")
    iterations = {**results["l1"]["bp_iterations"]}
    assert sum(results["l1"]["bp_iterations"].values()) == results["l1"]["num_shots"]
    assert max(int(k) for k in iterations) <= results["max_bp_iterations"]
    assert results["osd_bp_mismatches"] == 0
