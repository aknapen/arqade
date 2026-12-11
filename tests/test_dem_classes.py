'''
    Tests for `arqade.dem_classes`: the class of every error of a build's
    detector error model, in `dem.flattened()` order.
'''
import json

import pytest
import stim

from arqade import dem_classes
from arqade.arqade_builder import ArqadeBuilder
from arqade.build_predecoder import make_builder
from arqade.codes import registry
from arqade.dem_classes import (
    DEM_CLASSES_FILE, DemClassesError, classify_dem_errors, dem_errors,
    load_dem_error_classes, save_dem_error_classes,
)


def other_circuit():
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=5,
                                  after_clifford_depolarization=0.001,
                                  before_measure_flip_probability=0.001)


def flat_errors(dem):
    return [str(i) for i in dem.flattened() if i.type == "error"]


@pytest.fixture(scope="module")
def surface_builder():
    # [[25,1,5]]: its DEM repeats lines (433 errors from 255 written lines)
    spec, instance = registry.resolve("surface_code", "25,1,5")
    _, _, builder = make_builder(spec, instance, "si1000")
    builder.generate_primitives()
    return builder


def test_walk_reproduces_flattened_order_and_ids(surface_builder):
    dem = surface_builder.circuit.detector_error_model()
    assert any(isinstance(i, stim.DemRepeatBlock) for i in dem)
    walked = dem_errors(dem)
    assert [str(e) for _, e in walked] == flat_errors(dem)
    # Repetitions of a line share it; lines outside repeat blocks are unique
    lines = [line for line, _ in walked]
    assert len(set(lines)) < len(lines)
    top = [line for line in lines if len(line) == 1]
    assert len(top) == len(set(top))


def test_classes_match_classifying_every_error(surface_builder):
    b = surface_builder
    errors, classes = b.generate_dem_error_classes(processes=1)
    dem = b.circuit.detector_error_model()
    assert [str(e) for e in errors] == flat_errors(dem)
    direct = ArqadeBuilder._parse_dem_edges(b.circuit, flat_errors(dem), b.layout)[1]
    assert classes == [direct[str(e)] for e in errors]


def test_round_trip_and_mismatch_detection(surface_builder, tmp_path):
    b = surface_builder
    errors, classes = b.generate_dem_error_classes(processes=1)
    save_dem_error_classes(tmp_path, errors, classes)
    data = json.loads((tmp_path / DEM_CLASSES_FILE).read_text())
    assert data["num_errors"] == len(classes) == len(data["errors"])

    dem = b.circuit.detector_error_model()
    assert load_dem_error_classes(tmp_path) == classes
    pairs = load_dem_error_classes(tmp_path, dem)
    assert [str(e) for e, _ in pairs] == flat_errors(dem)
    assert [c for _, c in pairs] == classes

    # Other probabilities, same errors: still matches
    noisier = stim.Circuit(str(b.circuit).replace("0.0001", "0.0002"))
    assert len(load_dem_error_classes(tmp_path, noisier.detector_error_model())) == len(classes)

    # Another circuit's DEM: refused
    with pytest.raises(DemClassesError, match="another detector error model"):
        load_dem_error_classes(tmp_path, other_circuit().detector_error_model())


def test_missing_file_says_to_rebuild(tmp_path):
    with pytest.raises(DemClassesError, match="rebuild the predecoder"):
        load_dem_error_classes(tmp_path)


def test_repetitions_that_change_class_are_refused(surface_builder, monkeypatch):
    b = surface_builder
    real = dem_classes._classify
    walked = dem_errors(b.circuit.detector_error_model())
    lines = {}
    for line, e in walked:
        lines.setdefault(line, []).append(str(e))
    last_copies = {texts[-1] for texts in lines.values() if len(texts) > 1}
    assert last_copies

    def flip_last(circuit, layout, edges, processes):
        out = real(circuit, layout, edges, processes)
        return {e: ("hook_like" if c != "hook_like" else "time_like") if e in last_copies else c
                for e, c in out.items()}

    monkeypatch.setattr(dem_classes, "_classify", flip_last)
    with pytest.raises(DemClassesError, match="change class"):
        classify_dem_errors(b.circuit, b.layout, processes=1)
