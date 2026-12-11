'''
    Tests for `arqade.build_files`: a build's circuit.stim, code.json and
    primitives.json.
'''
import json
import shutil

import numpy as np
import pytest
import stim
from qldpc.objects import Pauli

from arqade.arqade_builder import Primitive
from arqade.build_files import (
    CIRCUIT_FILE, CODE_FILE, PRIMITIVES_FILE, BuildFilesError, load_code,
    load_pipeline, load_primitive_classes, load_window_masks, save_primitives,
)
from arqade.build_predecoder import build_predecoder, make_builder
from arqade.circuit_layout import CircuitLayout
from arqade.codes import registry
from arqade.codes.vine_code import vine_code as vc
from arqade.sim.instance import CodeInstance

NEW_FILES = (CIRCUIT_FILE, CODE_FILE, PRIMITIVES_FILE)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    '''A surface [[9,1,3]] build with its pipeline, under <root>/surface_code/.'''
    root = tmp_path_factory.mktemp("builds")
    build_predecoder("surface_code", [(9, 1, 3)], "si1000", True, str(root / "surface_code"))
    return root, root / "surface_code" / "[[9,1,3]]"


def same_layout(a, b):
    va, vb = vars(a), vars(b)
    return va.keys() == vb.keys() and all(
        np.array_equal(va[k], vb[k]) if isinstance(va[k], np.ndarray) else va[k] == vb[k]
        for k in va)


def json_round_trip(layout, circuit):
    return CircuitLayout.from_dict(circuit, json.loads(json.dumps(layout.to_dict())))


# ---- Layouts --------------------------------------------------------------------

def test_layouts_of_every_kind_round_trip():
    spec, instance = registry.resolve("surface_code", "9,1,3")
    _, _, builder = make_builder(spec, instance, "si1000")
    circuit = builder.circuit
    code = vc.VineCode(vc.find_instance((57, 9, 3)))
    placed = code.circuit_layout(Pauli.Z)
    assert getattr(builder.layout, "_placement", None) is None
    for layout, c in [(builder.layout, circuit), (builder.layout.with_detectors(None), circuit),
                      (CircuitLayout.regular(circuit, builder.num_syndromes_per_round), circuit),
                      (placed, code.circuits[Pauli.Z]),
                      (placed.with_bases({Pauli.X}), code.circuits[Pauli.Z])]:
        assert same_layout(json_round_trip(layout, c), layout)


def test_a_layout_for_another_circuit_is_refused():
    small = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)
    large = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=5)
    with pytest.raises(Exception, match="detectors"):
        json_round_trip(CircuitLayout.regular(small, 4), large)


# ---- A build -----------------------------------------------------------------------

def test_a_build_writes_text_files_only(built):
    _, directory = built
    names = sorted(p.name for p in directory.iterdir())
    assert names == sorted([*NEW_FILES, "dem_error_classes.json"])


def test_a_build_loads_as_an_instance(built):
    root, directory = built
    inst = CodeInstance.load("surface_code", "9,1,3", root)
    code = load_code(directory)
    assert inst.circuit == code["circuit"]
    assert inst.observables.dtype == np.uint8 and inst.observables.shape == (1, 9)
    pipeline = inst.load_pipeline()
    classes = inst.load_primitive_classes()
    assert sorted(map(str, (p for s in pipeline for p in s))) == \
           sorted(map(str, (p for c in classes.values() for p in c)))
    assert inst.load_window_masks() is not None


def test_storing_what_was_loaded_gives_the_same_file(built, tmp_path):
    _, directory = built
    save_primitives(tmp_path, load_primitive_classes(directory), load_pipeline(directory),
                    load_window_masks(directory))
    assert (tmp_path / PRIMITIVES_FILE).read_text() == (directory / PRIMITIVES_FILE).read_text()


def test_a_circuit_that_does_not_belong_is_refused(built, tmp_path):
    _, directory = built
    copy = tmp_path / "copy"
    shutil.copytree(directory, copy)
    (copy / CIRCUIT_FILE).write_text(str(stim.Circuit("H 0\nM 0")) + "\n")
    with pytest.raises(BuildFilesError, match="hash"):
        load_code(copy)


def test_a_pipeline_must_hold_the_classes_primitives(tmp_path):
    a = Primitive([(0, 0), (1, 0)], [], "time_like")
    b = Primitive([(0, 1), (1, 1)], [], "time_like")
    with pytest.raises(BuildFilesError, match="not among the classes"):
        save_primitives(tmp_path, {"time_like": [a]}, [[a, b]])
    with pytest.raises(BuildFilesError, match="1 of the 2"):
        save_primitives(tmp_path, {"time_like": [a, b]}, [[a]])
