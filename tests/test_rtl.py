'''
    Tests for the RTL generator (arqade/rtl/gen_arqade.py) and the module it
    writes.

    The simulation tests run arqade/rtl/tb/run.sh on one build for each
    condition the RTL handles differently, and check that the module matches
    `Arqade(hardware=True)` on every block of golden vectors. They need
    Verilator 5 or Icarus Verilog on PATH, and are skipped otherwise.
'''

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from arqade import build_files
from arqade.rtl import gen_arqade
from arqade.rtl.gen_arqade import (Design, GenerationError, Prim, check_design, generate,
                                   load_design)

RTL_DIR = Path(gen_arqade.__file__).resolve().parent
CODES_DIR = RTL_DIR.parent / "codes"

SIMULATOR = shutil.which("verilator") or shutil.which("iverilog")
needs_simulator = pytest.mark.skipif(
    SIMULATOR is None, reason="needs Verilator or Icarus Verilog on PATH")


@dataclass(frozen=True)
class Case:
    '''A build and the condition it covers, which `test_case_covers_its_condition` checks.'''
    name: str
    build: str
    remove_stages: int = 0
    subset: str = "none"           # "none", "one" or "many" trailing subset stages
    masks: bool = False            # window masks of period 2
    final_class: int | None = None # window class of the final pass, with masks and subset stages

    def __str__(self):
        return self.name


CASES = [
    Case("no_subset_stages", "bb_code/[[72,12,6]]"),
    Case("one_subset_stage", "surface_code/[[25,1,5]]", subset="one"),
    Case("many_subset_stages", "color_code/[[19,1,5]]", subset="many"),
    Case("masks", "directional_code/[[72,4,6]]", masks=True),
    Case("masks_subset_final_class_0", "directional_tile_code/[[24,4,3]]",
         subset="many", masks=True, final_class=0),
    Case("masks_subset_final_class_1", "directional_tile_code/[[40,4,4]]",
         subset="many", masks=True, final_class=1),
    Case("removed_stages", "color_code/[[19,1,5]]", remove_stages=3, subset="many"),
    Case("masks_subset_removed_stages", "directional_tile_code/[[40,4,4]]", remove_stages=5,
         subset="many", masks=True, final_class=1),
]


def build_dir(build: str) -> Path:
    return CODES_DIR / build


def built_pipelines():
    return sorted(str(p.parent.relative_to(CODES_DIR))
                  for p in CODES_DIR.glob("*/*/primitives.json")
                  if build_files.build_contents(p.parent)["pipeline"])


# ---- The cases cover what they claim -----------------------------------------------

@pytest.mark.parametrize("case", CASES, ids=str)
def test_case_covers_its_condition(case):
    '''Fails if a rebuild changes a build so that its case no longer tests its condition.'''
    d = load_design(build_dir(case.build), case.remove_stages)
    subset = {0: "none", 1: "one"}.get(d.num_subset_stages, "many")
    assert subset == case.subset, f"{d.num_subset_stages} subset stages"
    assert (d.period > 1) == case.masks, f"window period {d.period}"
    if case.masks:
        # Some primitives must be gated, or the masks change nothing
        assert any(len(p.windows) < d.period for stage in d.stages for p in stage)
    if case.final_class is not None:
        assert d.num_rounds % d.period == case.final_class
        # The final pass must run some subset primitives and skip others
        subset_prims = [p for stage in d.stages[d.first_subset_stage:] for p in stage]
        assert any(case.final_class in p.windows for p in subset_prims)
        assert any(case.final_class not in p.windows for p in subset_prims)


# ---- The generator -----------------------------------------------------------------

@pytest.mark.parametrize("build", built_pipelines())
def test_generates_every_built_pipeline(build):
    '''Every built pipeline passes the generator's checks (e.g. no two primitives of a
    stage share a syndrome) and gets one instance per primitive.'''
    d = load_design(build_dir(build))
    sv = generate(d)
    assert sv.count("arqade_primitive #(") == sum(len(stage) for stage in d.stages)
    assert ("final_start" in sv) == (d.num_subset_stages > 0)
    assert ("wcls" in sv) == (d.period > 1)


def tiny_design(stages, period=1):
    return Design("tiny", num_syndromes=3, num_observables=2, num_rounds=2, period=period,
                  stages=stages, num_subset_stages=0)


def prim(syndromes, observables=(), windows=frozenset({0})):
    return Prim(sorted(syndromes), sorted(observables), "test", frozenset(windows))


def test_primitives_of_a_stage_sharing_a_syndrome_are_refused():
    d = tiny_design([[prim([(0, 1), (1, 1)]), prim([(1, 1), (1, 2)])]])
    with pytest.raises(GenerationError, match="checked by two primitives"):
        check_design(d)


def test_a_primitive_outside_the_buffer_is_refused():
    with pytest.raises(GenerationError, match="outside"):
        check_design(tiny_design([[prim([(2, 0)])]]))
    with pytest.raises(GenerationError, match="outside"):
        check_design(tiny_design([[prim([(1, 3)])]]))
    with pytest.raises(GenerationError, match="observable"):
        check_design(tiny_design([[prim([(1, 0)], observables=[2])]]))


def test_enables_follow_the_window_masks():
    d = tiny_design([[prim([(1, 0)], windows={0, 1}), prim([(1, 1)], windows={1}),
                      prim([(1, 2)], windows=set())]], period=2)
    sv = generate(d)
    assert ".enable(1'b1)" in sv
    assert ".enable(wcls[0][1])" in sv
    assert ".enable(1'b0)" in sv


# ---- The module against the Python model -------------------------------------------

@needs_simulator
@pytest.mark.parametrize("case", CASES, ids=str)
def test_rtl_matches_the_python_model(case, tmp_path):
    cmd = [str(RTL_DIR / "tb" / "run.sh"), str(build_dir(case.build))]
    if case.remove_stages:
        cmd += ["--remove_stages", str(case.remove_stages)]
    env = dict(os.environ, PYTHON=sys.executable, WORK_DIR=str(tmp_path))
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    output = result.stdout + result.stderr
    assert result.returncode == 0 and "PASS:" in result.stdout, output[-4000:]
