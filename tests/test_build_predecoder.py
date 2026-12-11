'''
    Tests for `build_predecoder`'s use of the code registry.
'''

import argparse
import re
import pytest

_INSTANCE_DIR = re.compile(r"^\[\[\d+,\d+,\d+\]\]$")

from arqade.build_predecoder import build_predecoder
from arqade.codes import registry
from arqade.codes.registry import (
    DistanceFamily, Instance, MalformedInstance, UnknownCode, UnsupportedInstance,
)


def output_dirs(root):
    '''
        Instance directories that were written under `root`.
    '''
    return sorted(p.name for p in root.rglob("*")
                  if p.is_dir() and _INSTANCE_DIR.match(p.name))


# --------------------------------------------------------------------------
# Validation happens up front
# --------------------------------------------------------------------------

def test_bad_instance_is_reported_before_anything_is_built(tmp_path):
    '''
        A supported instance listed before an unsupported one must not be built.
    '''
    out = tmp_path / "surface_code"
    with pytest.raises(UnsupportedInstance):
        build_predecoder("surface_code", [(9, 1, 3), (36, 1, 6)],
                         "si1000", False, str(out) + "/")

    assert output_dirs(tmp_path) == [], \
        "construction started before the request was fully validated"


def test_unknown_code_is_reported_before_anything_is_built(tmp_path):
    out = tmp_path / "nope"
    with pytest.raises(UnknownCode):
        build_predecoder("no_such_code", [(9, 1, 3)], "si1000", False, str(out) + "/")
    assert output_dirs(tmp_path) == []


def test_malformed_instance_string_is_rejected(tmp_path):
    with pytest.raises(MalformedInstance):
        build_predecoder("surface_code", ["9,1"], "si1000", False, str(tmp_path) + "/")


@pytest.mark.parametrize("name,instance", [
    ("bb_code", (288, 12, 18)),
    ("directional_tile_code", (200, 4, 9)),
    ("surface_code", (16, 1, 4)),
    ("color_code", (7, 1, 4)),
    ("rqt_code", (54, 12, 4)),
])
def test_previously_opaque_failures_now_raise_unsupported_instance(name, instance, tmp_path):
    with pytest.raises(UnsupportedInstance) as excinfo:
        build_predecoder(name, [instance], "si1000", False, str(tmp_path) + "/")
    assert name in str(excinfo.value)
    assert output_dirs(tmp_path) == []


# --------------------------------------------------------------------------
# Successful builds
# --------------------------------------------------------------------------

def test_builds_the_smallest_surface_code(tmp_path):
    build_predecoder("surface_code", [(9, 1, 3)], "si1000", False, str(tmp_path) + "/")
    written = tmp_path / "[[9,1,3]]"
    assert sorted(p.name for p in written.iterdir()) == [
        "circuit.stim", "code.json", "dem_error_classes.json", "primitives.json"
    ]


def test_output_dir_does_not_need_a_trailing_slash(tmp_path):
    '''
        The instance directory is joined with pathlib, so the trailing slash the
        old string concatenation required is no longer load-bearing.
    '''
    build_predecoder("surface_code", [(9, 1, 3)], "si1000", False, str(tmp_path))
    assert (tmp_path / "[[9,1,3]]" / "code.json").is_file()


def test_accepts_instances_as_tuples_strings_and_objects(tmp_path):
    '''The public signature documents tuples; the registry accepts more.'''
    for i, requested in enumerate([(9, 1, 3), "9,1,3", Instance(9, 1, 3)]):
        out = tmp_path / str(i)
        build_predecoder("surface_code", [requested], "si1000", False, str(out))
        assert (out / "[[9,1,3]]" / "code.json").is_file()


# --------------------------------------------------------------------------
# The argparse helpers
# --------------------------------------------------------------------------

def parser_with_codes(**kwargs):
    parser = argparse.ArgumentParser()
    registry.add_code_arguments(parser, **kwargs)
    return parser


def test_code_choices_come_from_the_registry():
    parser = parser_with_codes()
    action = next(a for a in parser._actions if a.dest == "code_name")
    assert action.choices == registry.names()


def test_a_stale_default_code_fails_immediately():
    '''
        A default naming a code that no longer exists is caught when the parser
        is built, not when someone happens to run without -c.
    '''
    with pytest.raises(UnknownCode):
        parser_with_codes(default_code="nz_surface_code")


def test_parse_code_selection_validates():
    parser = parser_with_codes(default_code="surface_code")
    args = parser.parse_args(["-i", "9,1,3", "25,1,5"])
    spec, instances = registry.parse_code_selection(args)
    assert spec.name == "surface_code"
    assert instances == [Instance(9, 1, 3), Instance(25, 1, 5)]


def test_parse_code_selection_falls_back_to_defaults():
    parser = parser_with_codes(default_code="surface_code")
    args = parser.parse_args([])
    _, instances = registry.parse_code_selection(args, default_instances=[(9, 1, 3)])
    assert instances == [Instance(9, 1, 3)]


def test_parse_code_selection_requires_some_instance():
    parser = parser_with_codes(default_code="surface_code")
    args = parser.parse_args([])
    with pytest.raises(MalformedInstance):
        registry.parse_code_selection(args)


def test_list_codes_prints_the_catalogue_and_exits(capsys):
    '''
        --list-codes is an argparse action, so it fires during parse_args. That
        is what makes it work in the 13 experiment scripts that parse arguments
        themselves and never call parse_code_selection.
    '''
    parser = parser_with_codes(default_code="surface_code")
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--list-codes"])
    assert excinfo.value.code == 0
    printed = capsys.readouterr().out
    for name in registry.names():
        assert name in printed


def test_catalogue_covers_every_code_and_marks_families_open_ended():
    listing = registry.catalogue()
    for name in registry.names():
        assert name in listing

    # Counted over the built-ins only: an installed plugin may contribute
    # families of its own, and this asserts about Arqade's own codes
    builtin_families = [name for name in registry.builtin_names()
                        if isinstance(registry.spec(name).instances, DistanceFamily)]
    assert sorted(builtin_families) == ["color_code", "surface_code"]
    for name in builtin_families:
        assert registry.spec(name).instances.describe().endswith("...")


# --------------------------------------------------------------------------
# Batch reporting
# --------------------------------------------------------------------------

def test_one_bad_instance_reports_its_own_message():
    with pytest.raises(UnsupportedInstance) as excinfo:
        registry.resolve_all("surface_code", [(9, 1, 3), (36, 1, 6)])
    message = str(excinfo.value)
    assert message.startswith("surface_code does not support [[36,1,6]]")
    assert "requested instances are unusable" not in message


def test_several_bad_instances_are_reported_together():
    with pytest.raises(UnsupportedInstance) as excinfo:
        registry.resolve_all("surface_code", [(9, 1, 3), (36, 1, 6), "9,1"])
    message = str(excinfo.value)
    assert "2 of 3 requested instances are unusable" in message
    assert "[[36,1,6]]" in message
    assert "'9,1' is malformed" in message


def test_resolve_all_accepts_a_generator():
    _, instances = registry.resolve_all(
        "surface_code", (f"{d*d},1,{d}" for d in (3, 5, 7))
    )
    assert instances == [Instance(9, 1, 3), Instance(25, 1, 5), Instance(49, 1, 7)]
