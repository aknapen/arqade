'''
    The noise models a code's syndrome measurement circuit can be built and
    simulated under, by name.

    Arqade ships two, both from qLDPC:

        si1000                 SI1000 superconducting-inspired noise
        uniform_depolarizing   uniform circuit-level depolarizing noise, idling included

    A noise model is anything with a `noisy_circuit(circuit)` method that
    returns the circuit with noise added, such as a qLDPC `NoiseModel`. It is
    registered as a factory, called with the physical error rate p, and can be
    added from outside this repository in two ways:

      1. An entry point in the installed distribution's own metadata:

             [project.entry-points."arqade.noise_models"]
             my_noise = "mypkg.noise:MyNoiseModel"

         The named object is called with p and returns the noise model; a
         `NoiseModel` subclass whose constructor takes p works as it is.

      2. A direct call to `register(name, factory)`. To make a model available
         to the command-line tools without packaging it, put that call in a
         module and name the module in the ARQADE_NOISE_PLUGINS environment
         variable (a path-separated list of modules to import):

             ARQADE_NOISE_PLUGINS=mypkg.noise
'''

import importlib
import os

# Entry point group third-party distributions advertise noise models under
PLUGIN_ENTRY_POINT_GROUP = "arqade.noise_models"

# Environment variable naming extra modules to import for their registrations
PLUGIN_ENV_VAR = "ARQADE_NOISE_PLUGINS"

# Other names accepted for a noise model
ALIASES = {"uniform_circuit": "uniform_depolarizing"}


def _si1000(p: float):
    from qldpc.circuits.noise_model import SI1000NoiseModel
    return SI1000NoiseModel(p)

def _uniform_depolarizing(p: float):
    from qldpc.circuits.noise_model import DepolarizingNoiseModel
    return DepolarizingNoiseModel(p, include_idling_error=True)

_BUILTIN = {"si1000": _si1000, "uniform_depolarizing": _uniform_depolarizing}

# Noise models registered at runtime or by plugins
_REGISTERED = {}

# Plugin discovery runs at most once, on first lookup
_plugins_loaded = False


class NoisePluginError(RuntimeError):
    '''Raised when a noise model plugin cannot be loaded.'''


def register(name: str, factory, override: bool = False):
    '''
        Registers a noise model.

        Parameters:
            name (str): the name experiments and builds select it by (`-m`)
            factory (callable): called with the physical error rate p, returns
                an object with a `noisy_circuit(circuit)` method
            override (bool): replace an existing noise model of the same name

        Raises:
            ValueError: if the name is taken and `override` is False
    '''
    if not callable(factory):
        raise TypeError(f"a noise model factory must be callable, got {type(factory).__name__}")
    existing = _BUILTIN.get(name) or _REGISTERED.get(name)
    if existing is factory:
        return factory
    if existing is not None and not override:
        raise ValueError(f"a noise model named {name!r} is already registered. "
                         f"Pass override=True to replace it.")
    _REGISTERED[name] = factory
    return factory

def unregister(name: str):
    '''
        Removes a runtime registration. Built-in noise models cannot be removed.

        Returns:
            bool: whether anything was removed
    '''
    return _REGISTERED.pop(name, None) is not None

def _load_plugins():
    '''
        Discovers noise models from entry points, then from ARQADE_NOISE_PLUGINS.
        A plugin that fails to load raises, naming the plugin.
    '''
    from importlib.metadata import entry_points

    for entry in entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
        try:
            register(entry.name, entry.load())
        except Exception as error:
            raise NoisePluginError(f"could not load noise model plugin {entry.name!r} "
                                   f"({entry.value}): {type(error).__name__}: {error}") from error

    for module_path in filter(None, os.environ.get(PLUGIN_ENV_VAR, "").split(os.pathsep)):
        try:
            importlib.import_module(module_path)
        except Exception as error:
            raise NoisePluginError(f"could not import {module_path!r} named by {PLUGIN_ENV_VAR}: "
                                   f"{type(error).__name__}: {error}") from error

def _all():
    global _plugins_loaded
    if not _plugins_loaded:
        # Set first so a plugin that itself queries the registry cannot recurse
        _plugins_loaded = True
        try:
            _load_plugins()
        except Exception:
            _plugins_loaded = False
            raise
    return {**_BUILTIN, **_REGISTERED}

def names():
    '''
        Every noise model name: the built-in ones first, then those registered
        by plugins. Suitable for an argparse `choices=` list.
    '''
    return tuple(_all())

def make_noise_model(name: str, p: float):
    '''
        Parameters:
            name (str): a name from `names()`, or one of its `ALIASES`
            p (float): the physical error rate

        Returns:
            the noise model, with a `noisy_circuit(circuit)` method
    '''
    models = _all()
    name = ALIASES.get(name, name)
    if name not in models:
        raise ValueError(f"noise model must be one of {names()}, got {name!r}")
    return models[name](p)
