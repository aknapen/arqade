'''
    Tests for the central code registry.

    The two tests that motivate phase 1 of the registry are
    `test_enumerated_instances_construct` (every instance the registry claims is
    supported can actually be built) and `test_built_directories_are_registered`
    (every [[n,k,d]] directory on disk names an instance the registry recognises).
    The rest guard the error messages, since an unhelpful message was the
    original problem.
'''

from pathlib import Path
import pytest

from arqade.codes import registry
from arqade.codes.registry import (
    DataQubitIDs, DistanceFamily, Enumerated, Instance, MalformedInstance, MemoryBases,
    PredecoderNotBuilt, UnknownCode, UnsupportedBasis, UnsupportedInstance,
)

CODES_ROOT = Path(registry.__file__).resolve().parent

# Scoped to the built-ins on purpose: plugin-contributed codes are outside
# this package's control, and are covered by registry.check_spec instead.
BUILTIN_SPECS = [registry.spec(n) for n in registry.builtin_names()]

# Constructing the largest codes is slow enough to be worth isolating, but not
# slow enough to skip: the expensive part of build_predecoder is primitive
# generation, which these tests do not touch.
ALL_ENUMERATED = [
    (spec.name, instance)
    for spec in BUILTIN_SPECS
    if isinstance(spec.instances, Enumerated)
    for instance in sorted(spec.instances.members)
]

# One representative distance per family code, kept small so the sweep stays fast
FAMILY_SAMPLES = [
    (spec.name, spec.instances.examples(limit=1)[0])
    for spec in BUILTIN_SPECS
    if isinstance(spec.instances, DistanceFamily)
]


# --------------------------------------------------------------------------
# The registry agrees with the code modules
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name,instance", ALL_ENUMERATED + FAMILY_SAMPLES,
                         ids=lambda v: str(v))
def test_enumerated_instances_construct(name, instance):
    '''Every instance the registry advertises can actually be built.'''
    spec = registry.spec(name)
    code, circuits = spec.get_code_and_circuits(instance, 0.001, "si1000")

    assert code.num_qubits == instance.n, \
        f"{name} {instance} built a code with n={code.num_qubits}"

    # The trait recorded on the spec has to be the one that works for this code
    data_qubit_ids = spec.extract_data_qubit_ids(code)
    assert len(data_qubit_ids) > 0
    assert circuits, f"{name} {instance} produced no circuits"

    # The spec declares exactly the memory bases the code module builds
    assert registry.circuit_bases(circuits) == spec.bases_of(instance), \
        f"{name} {instance} built {sorted(registry.circuit_bases(circuits))}-basis circuits"


def test_registered_names_match_package_layout():
    '''Every built-in code has the codes/<name>/<name>.py module it claims.'''
    for spec in BUILTIN_SPECS:
        module_file = CODES_ROOT / spec.name / f"{spec.name}.py"
        assert module_file.is_file(), f"{spec.name}: missing {module_file}"
        assert spec.module == f"arqade.codes.{spec.name}.{spec.name}"


def test_built_directories_are_registered():
    '''
        Every [[n,k,d]] directory of predecoder data names an instance the
        registry recognises.

        A directory the registry rejects means predecoder data is filed under
        parameters its code cannot actually build -- i.e. the data is mislabelled.
    '''
    mislabelled = []
    for spec in BUILTIN_SPECS:
        for instance in registry.built_instances(spec.name, CODES_ROOT):
            if not spec.supports(instance):
                detail = f"{spec.name}/{instance}"
                if isinstance(spec.instances, DistanceFamily) and instance.d % 2 == 1:
                    implied = spec.instances.implied(instance.d)
                    detail += f" (d={instance.d} implies {implied})"
                mislabelled.append(detail)

    assert not mislabelled, (
        "predecoder data filed under unsupported parameters: "
        + "; ".join(mislabelled)
    )


# --------------------------------------------------------------------------
# Distance families
# --------------------------------------------------------------------------

def test_family_formulas_cover_every_built_instance():
    '''
        The n(d) formulas reproduce every instance already built for the two
        family codes, which is the evidence that they can be trusted to validate
        n and k rather than accepting them on trust.
    '''
    for name in ("surface_code", "color_code"):
        spec = registry.spec(name)
        built = registry.built_instances(name, CODES_ROOT)
        assert built, f"{name}: no built instances to check the formula against"
        for instance in built:
            assert spec.instances.implied(instance.d) == instance


def test_family_description_is_open_ended():
    '''A family advertises an unbounded set, not a fixed list of distances.'''
    described = registry.spec("surface_code").instances.describe()
    assert described.endswith("...")
    assert "3, 5, 7, 9" in described


def test_family_accepts_a_distance_beyond_any_built_instance():
    '''There is no ceiling: a larger distance is still supported.'''
    spec = registry.spec("surface_code")
    assert spec.supports(Instance(n=21 * 21, k=1, d=21))


@pytest.mark.parametrize("instance", [
    Instance(n=25, k=1, d=7),    # n does not match d
    Instance(n=49, k=2, d=7),    # k does not match d
    Instance(n=16, k=1, d=4),    # even distance
    Instance(n=1, k=1, d=1),     # below min_d
])
def test_family_rejects_inconsistent_parameters(instance):
    with pytest.raises(UnsupportedInstance):
        registry.spec("surface_code").require(instance)


# --------------------------------------------------------------------------
# Error messages
# --------------------------------------------------------------------------

def test_unknown_code_suggests_a_registered_name():
    with pytest.raises(UnknownCode) as excinfo:
        registry.spec("ibm_bb_code")
    message = str(excinfo.value)
    assert "bb_code" in message
    assert "Registered:" in message


def test_unsupported_family_instance_reports_the_derived_parameters():
    with pytest.raises(UnsupportedInstance) as excinfo:
        registry.resolve("surface_code", (25, 1, 7))
    message = str(excinfo.value)
    assert "d=7 requires n=49, k=1" in message


def test_unsupported_enumerated_instance_lists_what_is_supported():
    '''The [[54,12,4]] mistake the registry exists to prevent.'''
    with pytest.raises(UnsupportedInstance) as excinfo:
        registry.resolve("rqt_code", (54, 12, 4))
    message = str(excinfo.value)
    assert "[[54,11,4]]" in message
    assert "Supported:" in message


@pytest.mark.parametrize("text", ["9,1", "9,1,3,5", "nine,1,3", "", "9;1;3"])
def test_malformed_instance_strings_are_rejected(text):
    with pytest.raises(MalformedInstance):
        registry.parse_instance(text)


def test_parse_instance_accepts_surrounding_whitespace():
    assert registry.parse_instance(" 9 , 1 , 3 ") == Instance(9, 1, 3)


# --------------------------------------------------------------------------
# Built-vs-constructible, the third question
# --------------------------------------------------------------------------

def test_require_built_names_the_build_command(tmp_path):
    '''
        A constructible but unbuilt instance fails with the command to build it,
        rather than a FileNotFoundError from inside a worker thread.
    '''
    with pytest.raises(PredecoderNotBuilt) as excinfo:
        registry.require_built("surface_code", (9, 1, 3), tmp_path)
    message = str(excinfo.value)
    assert "arqade-build-predecoder -c surface_code -i 9,1,3" in message


def test_require_built_passes_for_data_on_disk(tmp_path):
    (tmp_path / "surface_code" / "[[9,1,3]]").mkdir(parents=True)
    spec, instance = registry.require_built("surface_code", (9, 1, 3), tmp_path)
    assert spec.name == "surface_code"
    assert instance == Instance(9, 1, 3)


def test_require_built_still_validates_the_instance(tmp_path):
    '''An unsupported instance is rejected before disk is consulted.'''
    (tmp_path / "surface_code" / "[[25,1,7]]").mkdir(parents=True)
    with pytest.raises(UnsupportedInstance):
        registry.require_built("surface_code", (25, 1, 7), tmp_path)


def test_built_instances_ignores_unrelated_entries(tmp_path):
    code_dir = tmp_path / "surface_code"
    (code_dir / "[[9,1,3]]").mkdir(parents=True)
    (code_dir / "__pycache__").mkdir()
    (code_dir / "notes.txt").write_text("")
    (code_dir / "[[9,1,3]].pkl").write_text("")
    assert registry.built_instances("surface_code", tmp_path) == [Instance(9, 1, 3)]


def test_built_instances_rejects_an_unknown_code_name(tmp_path):
    with pytest.raises(UnknownCode):
        registry.built_instances("no_such_code", tmp_path)


# --------------------------------------------------------------------------
# Traits the registry now owns
# --------------------------------------------------------------------------

def test_data_qubit_id_traits_match_the_current_special_case():
    '''
        The registry has to reproduce build_predecoder's hand-maintained list:
        these three codes expose data_qubit_ids directly, the rest go through
        qLDPC's bookkeeping.
    '''
    from_attr = {spec.name for spec in BUILTIN_SPECS
                 if spec.data_qubit_ids is DataQubitIDs.CODE_ATTR}
    assert from_attr == {"bb_code", "color_code", "directional_code",
                         "directional_tile_code", "directional_tile_code_hex", "vine_code"}


def test_every_spec_has_a_display_name_and_decoder():
    for spec in BUILTIN_SPECS:
        assert spec.display_name and not spec.display_name.endswith("_code")
        assert spec.default_decoder in {"mwpm", "bposd", "relaybp5"}


# --------------------------------------------------------------------------
# Memory bases
# --------------------------------------------------------------------------

def test_codes_provide_both_bases_unless_their_spec_says_otherwise():
    assert registry.spec("surface_code").bases_of(Instance(9, 1, 3)) == {"X", "Z"}
    vine = registry.spec("vine_code")
    assert vine.bases_of(Instance(57, 9, 3)) == {"X", "Z"}
    assert vine.bases_of(Instance(83, 4, 5)) == {"X"}


def test_an_unavailable_basis_is_refused_before_anything_is_built(monkeypatch):
    vine = registry.spec("vine_code")
    monkeypatch.setattr(registry.importlib, "import_module",
                        lambda name: pytest.fail("the code module was imported"))
    with pytest.raises(UnsupportedBasis, match=r"no Z-basis .* only the X basis"):
        vine.get_code_and_circuits(Instance(83, 4, 5), 1e-3, "si1000", bases=["Z"])
    with pytest.raises(UnsupportedBasis, match="not a memory basis"):
        vine.require_bases(Instance(57, 9, 3), ["Y"])


def test_memory_bases_must_be_x_or_z():
    with pytest.raises(ValueError, match="subset"):
        MemoryBases.of(default=["Y"])
    with pytest.raises(ValueError, match="subset"):
        MemoryBases.of(overrides={(9, 1, 3): []})


def test_the_catalogue_names_instances_with_one_basis():
    line = next(l for l in registry.catalogue().splitlines() if "vine_code" in l)
    assert "X-basis only: [[83,4,5]], [[435,6,10]]" in line
    surface = next(l for l in registry.catalogue().splitlines() if "surface_code" in l)
    assert "basis" not in surface


def test_check_spec_catches_bases_the_code_does_not_build():
    from dataclasses import replace
    wrong = replace(registry.spec("surface_code"), name="surface_code_x_only",
                    bases=MemoryBases.of(default=["X"]))
    problems = registry.check_spec(wrong)
    assert any("declares the X basis" in p for p in problems), problems


def test_build_predecoder_refuses_an_instance_without_the_x_basis(monkeypatch):
    from dataclasses import replace
    from arqade import build_predecoder
    z_only = replace(registry.spec("surface_code"), name="surface_code_z_only",
                     bases=MemoryBases.of(default=["Z"]))
    registry.register(z_only)
    try:
        monkeypatch.setattr(build_predecoder, "make_builder",
                            lambda *a: pytest.fail("construction started"))
        with pytest.raises(UnsupportedBasis, match="no X-basis"):
            build_predecoder.build_predecoder("surface_code_z_only", [(9, 1, 3)], "si1000",
                                              False, "unused/")
    finally:
        registry.unregister("surface_code_z_only")
