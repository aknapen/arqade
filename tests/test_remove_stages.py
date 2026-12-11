'''
    Tests for removing pipeline stages (`arqade.sim.instance.remove_tail_stages`)
    and the remove_stages experiment, whose CPU and GPU engines must count the
    same errors on the same seeded shots.
'''

import json
import sys
from pathlib import Path

import pytest

from arqade.arqade_builder import Primitive
from arqade.codes import registry
from arqade.gpu.batched import BatchedPredecoder
from arqade.sim.cli import SimConfig
from arqade.sim.instance import CodeInstance, StageRemovalError, remove_tail_stages

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/remove_stages/remove_stages.py"


def stage(cls):
    return [Primitive([(1, 0)], [], cls)]


def test_the_stages_before_the_subset_stages_are_removed():
    a, b, c = stage("bulk_space_like"), stage("hook_like"), stage("bulk_time_like")
    subset = stage("subset")
    pipeline = [a, b, c, subset]
    assert remove_tail_stages(pipeline, 0) == pipeline
    assert remove_tail_stages(pipeline, 1) == [a, b, subset]
    assert remove_tail_stages(pipeline, 3) == [subset]


def test_without_subset_stages_the_last_stages_are_removed():
    a, b = stage("bulk_space_like"), stage("hook_like")
    assert remove_tail_stages([a, b], 1) == [a]


@pytest.mark.parametrize("r", [-1, 4])
def test_removing_too_many_stages_is_refused(r):
    pipeline = [stage("bulk_space_like")] * 3 + [stage("subset")]
    with pytest.raises(StageRemovalError):
        remove_tail_stages(pipeline, r)


def test_the_batched_predecoder_removes_the_same_stages():
    inst = CodeInstance.load("surface_code", "25,1,5")
    full = inst.load_pipeline()
    tables = BatchedPredecoder.from_instance(inst, num_stages_removed=2).tables
    expected = remove_tail_stages(full, 2)
    assert [len(s) for s in expected] == [s.num_primitives for s in tables.window_stages]
    assert len(tables.window_stages) == len(full) - 2


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(SCRIPT.parent))
    import remove_stages
    return remove_stages


def run(script, output_dir, **options):
    _, instances = registry.resolve_all("surface_code", ["25,1,5"])
    defaults = {"num_stages_removed": 2, "decoder": "mwpm", "predecoder": "Arqade",
                "hardware": True, "engine": "cpu", "decoder_impl": "auto", "chunk_shots": 1500,
                "device": 0, "array_module": "numpy", "cuda_graph_shots": None}
    cfg = SimConfig("surface_code", instances, [5e-3], "si1000", 3000, str(output_dir), 0,
                    seed=11, num_workers=2, options={**defaults, **options})
    script.run_simulation(cfg)
    path = Path(output_dir, "surface_code/mwpm/si1000/[[25,1,5]]/e=0.0050",
                f"r={cfg.options['num_stages_removed']}", "ler_0.json")
    return json.loads(path.read_text())


def counts(results):
    return {k: results[k] for k in ("num_l1_shots", "num_l1_errors", "num_l2_shots",
                                    "num_l2_errors", "num_undetectable_errors")}


def test_results_are_written_under_the_number_of_stages_removed(script, tmp_path):
    results = run(script, tmp_path)
    assert results["settings"]["num_stages_removed"] == 2
    assert results["num_l1_shots"] + results["num_l2_shots"] == 3000


def test_removing_stages_lowers_coverage(script, tmp_path):
    full, fewer = run(script, tmp_path, num_stages_removed=0), run(script, tmp_path)
    assert fewer["num_l1_shots"] < full["num_l1_shots"]


def test_engines_count_the_same(script, tmp_path):
    pytest.importorskip("cudaq_qec")
    cpu = run(script, tmp_path / "cpu")
    gpu = run(script, tmp_path / "gpu", engine="gpu")
    assert counts(gpu) == counts(cpu)
