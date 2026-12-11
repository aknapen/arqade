'''
    Tests for registering codes from outside this package.

    Every test cleans up after itself: registrations are process-global, so a
    leaked one would change what the rest of the suite sees.
'''

import sys
import types
import pytest

from arqade.codes import registry
from arqade.codes.registry import (
    CodeSpec, DataQubitIDs, DistanceFamily, Enumerated, Instance,
    PluginLoadError, UnknownCode,
)


def make_spec(name="plugin_code", **overrides):
    '''
        A spec for a fictional external code. It points at the built-in surface
        code module so it genuinely builds, which is what lets these tests check
        the wiring rather than mocking it.
    '''
    fields = dict(
        name=name,
        display_name="Plugin Code",
        module="arqade.codes.surface_code.surface_code",
        instances=Enumerated.of((9, 1, 3)),
        data_qubit_ids=DataQubitIDs.QLDPC_BOOKKEEPING,
        default_decoder="bposd",
    )
    fields.update(overrides)
    return CodeSpec(**fields)


@pytest.fixture
def clean_registry():
    '''Drops any registration a test leaves behind.'''
    before = set(registry.names())
    yield
    for name in set(registry.names()) - before:
        registry.unregister(name)


# --------------------------------------------------------------------------
# register()
# --------------------------------------------------------------------------

def test_a_registered_code_is_visible_everywhere(clean_registry):
    registry.register(make_spec())

    assert "plugin_code" in registry.names()
    assert registry.spec("plugin_code").display_name == "Plugin Code"
    # names() feeds argparse choices, so a plugin code becomes selectable
    assert "plugin_code" in registry.catalogue()


def test_registering_does_not_disturb_the_builtins(clean_registry):
    before = registry.builtin_names()
    registry.register(make_spec())
    assert registry.builtin_names() == before
    assert "plugin_code" not in registry.builtin_names()


def test_unregister_removes_a_runtime_registration(clean_registry):
    registry.register(make_spec())
    assert registry.unregister("plugin_code") is True
    with pytest.raises(UnknownCode):
        registry.spec("plugin_code")


def test_a_builtin_cannot_be_unregistered(clean_registry):
    assert registry.unregister("surface_code") is False
    assert "surface_code" in registry.names()


def test_shadowing_an_existing_name_is_refused(clean_registry):
    '''Silently replacing a built-in would be very hard to debug.'''
    with pytest.raises(ValueError) as excinfo:
        registry.register(make_spec(name="bb_code"))
    assert "already registered" in str(excinfo.value)
    assert "built-in" in str(excinfo.value)


def test_shadowing_is_allowed_when_asked_for(clean_registry):
    registry.register(make_spec(name="bb_code", display_name="Patched BB"),
                      override=True)
    try:
        assert registry.spec("bb_code").display_name == "Patched BB"
    finally:
        registry.unregister("bb_code")
    # the built-in comes back once the override is dropped
    assert registry.spec("bb_code").display_name == "BB Code"


def test_register_rejects_a_non_spec():
    with pytest.raises(TypeError):
        registry.register({"name": "not_a_spec"})


# --------------------------------------------------------------------------
# The two things that did not work before
# --------------------------------------------------------------------------

def test_a_plugin_keeps_its_predecoder_data_outside_the_package(clean_registry, tmp_path):
    '''
        A plugin must not be expected to write into the installed package, which
        is where DEFAULT_PREDECODER_ROOT points and may be read-only.
    '''
    registry.register(make_spec(predecoder_root=tmp_path))
    (tmp_path / "plugin_code" / "[[9,1,3]]").mkdir(parents=True)

    assert registry.built_instances("plugin_code") == [Instance(9, 1, 3)]
    spec, instance = registry.require_built("plugin_code", (9, 1, 3))
    assert spec.root == tmp_path
    assert instance == Instance(9, 1, 3)


def test_builtin_codes_still_default_to_the_package_root():
    assert registry.spec("surface_code").root == registry.DEFAULT_PREDECODER_ROOT


def test_data_qubit_ids_accepts_a_callable(clean_registry):
    '''
        A code whose data qubits come from neither built-in strategy can supply
        its own.
    '''
    registry.register(make_spec(data_qubit_ids=lambda code: [0, 1, 2]))
    spec = registry.spec("plugin_code")
    assert spec.extract_data_qubit_ids(object()) == [0, 1, 2]


def test_a_bad_data_qubit_ids_strategy_is_reported(clean_registry):
    registry.register(make_spec(data_qubit_ids="not callable"))
    with pytest.raises(TypeError):
        registry.spec("plugin_code").extract_data_qubit_ids(object())


# --------------------------------------------------------------------------
# Entry point discovery
# --------------------------------------------------------------------------

class FakeEntryPoint:
    '''Stands in for an installed distribution's entry point.'''

    def __init__(self, name, loader, dist_name="mypkg"):
        self.name = name
        self.value = f"{dist_name}:{name}"
        self._loader = loader
        self.dist = types.SimpleNamespace(name=dist_name)

    def load(self):
        return self._loader()


@pytest.fixture
def fake_entry_points(monkeypatch):
    '''
        Replaces entry point discovery and resets the one-time load flag, so a
        test can drive plugin loading as if a distribution were installed.
    '''
    installed = []

    def fake(group=None):
        return list(installed) if group == registry.PLUGIN_ENTRY_POINT_GROUP else []

    import importlib.metadata
    monkeypatch.setattr(importlib.metadata, "entry_points", fake)
    monkeypatch.setattr(registry, "_plugins_loaded", False)
    monkeypatch.setattr(registry, "_REGISTERED", {})
    return installed


def test_entry_point_spec_is_discovered(fake_entry_points):
    fake_entry_points.append(FakeEntryPoint("plugin_code", make_spec))
    assert "plugin_code" in registry.names()
    assert registry.spec("plugin_code").provenance.startswith("mypkg")


def test_entry_point_may_expose_several_codes(fake_entry_points):
    fake_entry_points.append(FakeEntryPoint(
        "bundle", lambda: [make_spec("code_a"), make_spec("code_b")]
    ))
    assert {"code_a", "code_b"} <= set(registry.names())


def test_catalogue_marks_where_a_plugin_code_came_from(fake_entry_points):
    fake_entry_points.append(FakeEntryPoint("plugin_code", make_spec))
    listing = registry.catalogue()
    assert "plugin_code" in listing
    assert "[from mypkg" in listing
    # built-ins carry no annotation
    surface_line = next(l for l in listing.splitlines() if "surface_code" in l)
    assert "[from" not in surface_line


def test_discovery_runs_only_once(fake_entry_points):
    calls = []

    def loader():
        calls.append(1)
        return make_spec()

    fake_entry_points.append(FakeEntryPoint("plugin_code", loader))
    registry.names()
    registry.names()
    registry.spec("plugin_code")
    assert len(calls) == 1


def test_a_broken_plugin_fails_loudly_and_names_the_distribution(fake_entry_points):
    '''
        Skipping a broken plugin would resurface later as a confusing
        "no code named ..." error, which is harder to diagnose.
    '''
    def loader():
        raise RuntimeError("plugin is broken")

    fake_entry_points.append(FakeEntryPoint("plugin_code", loader, dist_name="badpkg"))
    with pytest.raises(PluginLoadError) as excinfo:
        registry.names()
    message = str(excinfo.value)
    assert "badpkg" in message
    assert "plugin is broken" in message


def test_a_failed_load_is_retried_rather_than_cached(fake_entry_points):
    '''A load failure must not leave the registry permanently half-loaded.'''
    def loader():
        raise RuntimeError("boom")

    fake_entry_points.append(FakeEntryPoint("plugin_code", loader))
    for _ in range(2):
        with pytest.raises(PluginLoadError):
            registry.names()


def test_a_plugin_returning_the_wrong_type_is_reported(fake_entry_points):
    fake_entry_points.append(FakeEntryPoint("plugin_code", lambda: ["not a spec"]))
    with pytest.raises(PluginLoadError) as excinfo:
        registry.names()
    assert "expected a CodeSpec" in str(excinfo.value)


# --------------------------------------------------------------------------
# The environment variable escape hatch
# --------------------------------------------------------------------------

def test_env_var_module_is_imported_and_its_spec_registered(monkeypatch, fake_entry_points):
    module = types.ModuleType("fake_arqade_plugin")
    module.SPEC = make_spec("env_code")
    monkeypatch.setitem(sys.modules, "fake_arqade_plugin", module)
    monkeypatch.setenv(registry.PLUGIN_ENV_VAR, "fake_arqade_plugin")

    assert "env_code" in registry.names()
    assert "fake_arqade_plugin" in registry.spec("env_code").provenance


def test_env_var_naming_a_missing_module_is_reported(monkeypatch, fake_entry_points):
    monkeypatch.setenv(registry.PLUGIN_ENV_VAR, "no_such_module_at_all")
    with pytest.raises(PluginLoadError) as excinfo:
        registry.names()
    assert "no_such_module_at_all" in str(excinfo.value)


# --------------------------------------------------------------------------
# check_spec, the contract a plugin author can run themselves
# --------------------------------------------------------------------------

def test_check_spec_passes_for_a_sound_spec():
    assert registry.check_spec(make_spec()) == []


def test_check_spec_passes_for_every_builtin():
    '''The contract offered to plugin authors is the one the built-ins meet.'''
    for name in registry.builtin_names():
        problems = registry.check_spec(registry.spec(name), build=False)
        assert problems == [], f"{name}: {problems}"


def test_check_spec_catches_an_unimportable_module():
    problems = registry.check_spec(make_spec(module="nope.not.here"))
    assert any("not importable" in p for p in problems)


def test_check_spec_catches_a_module_without_the_entry_function():
    problems = registry.check_spec(make_spec(module="json"), build=False)
    assert any("get_code_and_circuits" in p for p in problems)


def test_check_spec_catches_an_instance_that_does_not_build():
    '''An advertised instance the module cannot actually construct.'''
    problems = registry.check_spec(make_spec(instances=Enumerated.of((99, 1, 3))))
    assert any("failed" in p or "num_qubits" in p for p in problems)


def test_check_spec_catches_a_bad_data_qubit_ids_strategy():
    problems = registry.check_spec(make_spec(data_qubit_ids=42), build=False)
    assert any("data_qubit_ids" in p for p in problems)


def test_check_spec_rejects_a_non_spec():
    assert registry.check_spec({"name": "x"}) == [
        "expected a CodeSpec, got dict"
    ]


def test_check_spec_accepts_a_family_spec():
    spec = make_spec(instances=DistanceFamily(min_d=3,
                                              nk_from_d=lambda d: (d * d, 1)))
    assert registry.check_spec(spec) == []
