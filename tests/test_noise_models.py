'''
    Tests for the noise model registry (`arqade.noise_models`): the built-in
    models, aliases, and noise models added at runtime or by plugins.
'''

import pytest
import stim
from qldpc.circuits.noise_model import DepolarizingNoiseModel, SI1000NoiseModel
from qldpc.objects import Pauli

from arqade import noise_models
from arqade.codes import registry
from arqade.sim.noise import apply_noise, make_noise_model, noise_model_names

CIRCUIT = stim.Circuit("R 0 1\nTICK\nH 0\nTICK\nCX 0 1\nTICK\nM 0 1\nDETECTOR rec[-1] rec[-2]")


def test_the_built_in_models():
    assert noise_model_names()[:2] == ("si1000", "uniform_depolarizing")
    assert isinstance(make_noise_model("si1000", 1e-3), SI1000NoiseModel)
    assert isinstance(make_noise_model("uniform_depolarizing", 1e-3), DepolarizingNoiseModel)
    # The older name of uniform depolarizing noise still works
    assert isinstance(make_noise_model("uniform_circuit", 1e-3), DepolarizingNoiseModel)


def test_an_unknown_model_is_refused():
    with pytest.raises(ValueError, match="noise model must be one of"):
        make_noise_model("no_such_noise", 1e-3)


class FlipEverything:
    '''A toy noise model: an X error of probability p before every measurement.'''

    def __init__(self, p):
        self.p = p

    def noisy_circuit(self, circuit):
        out = stim.Circuit()
        for op in circuit:
            if op.name in ("M", "MR", "MX"):
                out.append("X_ERROR", op.targets_copy(), self.p)
            out.append(op)
        return out


@pytest.fixture
def toy_model():
    noise_models.register("toy", FlipEverything)
    yield "toy"
    noise_models.unregister("toy")


def test_a_registered_model_is_used_everywhere(toy_model):
    assert toy_model in noise_model_names()
    noisy = apply_noise(CIRCUIT, toy_model, 0.25)
    assert "X_ERROR(0.25) 0 1" in str(noisy)
    # Code modules build their circuits through the same registry
    spec, instance = registry.resolve("surface_code", (9, 1, 3))
    _, circuits = spec.get_code_and_circuits(instance, 0.25, toy_model)
    assert "X_ERROR(0.25)" in str(circuits[Pauli.Z])


def test_names_cannot_be_shadowed_by_accident(toy_model):
    with pytest.raises(ValueError, match="already registered"):
        noise_models.register("si1000", FlipEverything)
    with pytest.raises(ValueError, match="already registered"):
        noise_models.register(toy_model, lambda p: FlipEverything(p))
    noise_models.register(toy_model, FlipEverything)  # the same factory again is fine


def test_the_environment_variable_loads_plugin_modules(tmp_path, monkeypatch):
    (tmp_path / "toy_noise_plugin.py").write_text(
        "from arqade.noise_models import register\n"
        "register('env_toy', lambda p: None)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(noise_models.PLUGIN_ENV_VAR, "toy_noise_plugin")
    monkeypatch.setattr(noise_models, "_plugins_loaded", False)
    try:
        assert "env_toy" in noise_model_names()
    finally:
        noise_models.unregister("env_toy")


def test_a_broken_plugin_names_itself(monkeypatch):
    monkeypatch.setenv(noise_models.PLUGIN_ENV_VAR, "no_such_noise_plugin_module")
    monkeypatch.setattr(noise_models, "_plugins_loaded", False)
    with pytest.raises(noise_models.NoisePluginError, match="no_such_noise_plugin_module"):
        noise_model_names()
