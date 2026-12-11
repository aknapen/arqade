'''
    Central registry of the QEC codes Arqade supports.

    This module is the single source of truth for two questions that were
    previously answered independently in every module that needed them:

        (1) is there a code by this name?           -> `spec`, `names`
        (2) can that code build this [[n,k,d]]?     -> `resolve`, `CodeSpec.require`

    A third question, whether a predecoder has actually been *built* for an
    instance, is deliberately kept separate, since it depends on what is on disk
    rather than on what the code modules can construct:

        (3) do the predecoder artifacts exist?      -> `built_instances`,
                                                       `require_built`

    Code modules are imported lazily, only when a caller actually asks the
    corresponding spec to construct something. Importing this registry therefore
    stays cheap and does not pull in the per-code dependencies (galois, igraph,
    qLDPC).
'''

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from difflib import get_close_matches
from enum import Enum
from itertools import count
from pathlib import Path
from typing import Callable
import importlib
import os
import re

from arqade.errors import ArqadeError

__all__ = [
    "Instance", "CodeSpec", "InstanceSupport", "Enumerated", "DistanceFamily",
    "DataQubitIDs", "MemoryBases", "MEMORY_BASES", "circuit_bases", "RegistryError",
    "UnknownCode", "MalformedInstance", "UnsupportedInstance", "UnsupportedBasis",
    "PredecoderNotBuilt", "PluginLoadError",
    "names", "builtin_names", "specs", "spec", "register", "unregister",
    "parse_instance", "resolve", "resolve_all", "built_instances",
    "require_built", "catalogue", "add_code_arguments", "parse_code_selection",
    "check_spec", "DEFAULT_PREDECODER_ROOT", "PLUGIN_ENTRY_POINT_GROUP",
    "PLUGIN_ENV_VAR",
]

# Where `build_predecoder` writes its output, relative to the repository root.
# Callers that keep predecoder data elsewhere pass their own root instead.
DEFAULT_PREDECODER_ROOT = Path(__file__).resolve().parent

# Matches the "[[n,k,d]]" directory names that build_predecoder writes
_INSTANCE_DIR = re.compile(r"^\[\[(\d+),(\d+),(\d+)\]\]$")

# How many instances to show when describing an unbounded family
_FAMILY_PREVIEW = 4


class RegistryError(ArqadeError):
    '''Base class for every error raised by the registry.'''


class UnknownCode(RegistryError):
    '''Raised when a code name is not registered.'''


class MalformedInstance(RegistryError):
    '''Raised when an instance string is not in "n,k,d" form.'''


class UnsupportedInstance(RegistryError):
    '''Raised when a registered code cannot construct the requested instance.'''


class UnsupportedBasis(RegistryError):
    '''Raised when an instance has no memory experiment in a requested basis.'''


class PredecoderNotBuilt(RegistryError):
    '''Raised when no predecoder artifacts exist on disk for an instance.'''


@dataclass(frozen=True, order=True)
class Instance:
    '''
        A single code instance in [[n,k,d]] notation.

        Attributes:
            n (int): number of physical data qubits
            k (int): number of logical qubits
            d (int): code distance
    '''
    n: int
    k: int
    d: int

    def __str__(self):
        # Matches the directory names build_predecoder writes, so an Instance can
        # be used directly to locate predecoder data on disk
        return f"[[{self.n},{self.k},{self.d}]]"

    @property
    def params(self):
        '''
            The (n,k,d) tuple in the form the code modules'
            `get_code_and_circuits` functions expect.
        '''
        return (self.n, self.k, self.d)


class InstanceSupport(ABC):
    '''
        Describes which instances a code can construct.

        Two implementations cover every code Arqade supports: `Enumerated` for a
        fixed, hand-listed set, and `DistanceFamily` for codes parameterised by
        distance alone, whose n and k follow from d.
    '''

    @abstractmethod
    def contains(self, instance: Instance):
        '''
            Whether this code can construct `instance`.

            Parameters:
                instance (Instance): the instance to test
        '''

    @abstractmethod
    def describe(self):
        '''
            A human-readable summary of what is supported, for error messages
            and help text. Unbounded families end in an ellipsis rather than
            pretending to be a finite list.
        '''

    @abstractmethod
    def examples(self, limit: int = _FAMILY_PREVIEW):
        '''
            Up to `limit` supported instances. For an `Enumerated` support this
            is the whole set (when limit allows); for a `DistanceFamily` it is a
            sample of the smallest instances, never a complete enumeration.

            Parameters:
                limit (int): maximum number of instances to return
        '''

    def nearest(self, instance: Instance):
        '''
            The supported instance most likely to have been meant, or None.

            Used only to make error messages actionable, so a cheap heuristic is
            enough: prefer a match on more of the three parameters.

            Parameters:
                instance (Instance): the unsupported instance that was requested
        '''
        candidates = self.examples(limit=64)
        if not candidates:
            return None

        def agreement(candidate: Instance):
            return sum((candidate.d == instance.d,
                        candidate.n == instance.n,
                        candidate.k == instance.k))

        best = max(candidates, key=agreement)
        return best if agreement(best) >= 2 else None


@dataclass(frozen=True)
class Enumerated(InstanceSupport):
    '''
        A fixed set of supported instances.

        Attributes:
            members (frozenset[Instance]): every instance the code can build
    '''
    members: frozenset

    @staticmethod
    def of(*params):
        '''
            Builds an `Enumerated` from (n,k,d) tuples.

            Parameters:
                *params (tuple[int,int,int]): the supported (n,k,d) triples
        '''
        return Enumerated(frozenset(Instance(*p) for p in params))

    def contains(self, instance):
        return instance in self.members

    def describe(self):
        return ", ".join(str(i) for i in sorted(self.members))

    def examples(self, limit=_FAMILY_PREVIEW):
        return sorted(self.members)[:limit]


@dataclass(frozen=True)
class DistanceFamily(InstanceSupport):
    '''
        A code supporting every odd distance from `min_d` upwards, where n and k
        are determined by d.

        There is deliberately no upper bound. A ceiling would have to be
        arbitrary, and listing a fixed set of distances while actually accepting
        more is worse than being explicit that the family is open-ended -- hence
        `describe` renders as "d = 3, 5, 7, 9, ..." and `examples` is documented
        as a sample rather than an enumeration.

        Attributes:
            min_d (int): smallest supported distance
            nk_from_d (Callable[[int], tuple[int,int]]):
                maps a distance to the (n,k) it implies
            family_name (str): how the family is phrased in error messages
    '''
    min_d: int
    nk_from_d: Callable[[int], tuple]
    family_name: str = "odd distance"

    def _distances(self):
        '''Yields every supported distance, smallest first.'''
        for d in count(self.min_d):
            if d % 2 == 1:
                yield d

    def contains(self, instance):
        if instance.d < self.min_d or instance.d % 2 == 0:
            return False
        # n and k are derived, never taken on trust; this is what lets a
        # mistyped n or k be rejected rather than silently mislabelling output
        return (instance.n, instance.k) == self.nk_from_d(instance.d)

    def describe(self):
        preview = [str(d) for _, d in zip(range(_FAMILY_PREVIEW), self._distances())]
        return f"any {self.family_name} d = {', '.join(preview)}, ..."

    def examples(self, limit=_FAMILY_PREVIEW):
        out = []
        for d in self._distances():
            if len(out) >= limit:
                break
            n, k = self.nk_from_d(d)
            out.append(Instance(n, k, d))
        return out

    def implied(self, d: int):
        '''
            The instance this family defines at distance `d`.

            Parameters:
                d (int): the code distance
        '''
        n, k = self.nk_from_d(d)
        return Instance(n, k, d)


class DataQubitIDs(Enum):
    '''
        How to obtain the Stim circuit qubit IDs of a code's data qubits.

        This is a per-code trait that previously lived as a hand-maintained
        `if code_name in [...]` list inside `build_predecoder`, three directories
        away from the code modules it described.
    '''
    # The code object exposes them directly (codes that build their own circuits)
    CODE_ATTR = "code_attr"
    # Derive them from qLDPC's circuit bookkeeping
    QLDPC_BOOKKEEPING = "qldpc_bookkeeping"

    def extract(self, code):
        '''
            Returns the data qubit IDs for `code`.

            Parameters:
                code: the code object returned by `get_code_and_circuits`
        '''
        if self is DataQubitIDs.CODE_ATTR:
            return code.data_qubit_ids

        # Imported here so the registry stays importable without qLDPC
        from qldpc.circuits.bookkeeping import QubitIDs
        return list(QubitIDs.from_code(code).data)


def _extract_data_qubit_ids(strategy, code):
    '''
        Applies a spec's `data_qubit_ids` strategy, which is either one of the
        two built-in `DataQubitIDs` members or, for an externally registered
        code, any callable taking the code object.

        Parameters:
            strategy (DataQubitIDs | Callable): the spec's recorded strategy
            code: the code object returned by `get_code_and_circuits`
    '''
    if isinstance(strategy, DataQubitIDs):
        return strategy.extract(code)
    if callable(strategy):
        return list(strategy(code))
    raise TypeError(
        f"data_qubit_ids must be a DataQubitIDs member or a callable taking the "
        f"code object, got {strategy!r}"
    )


# The bases of the memory experiments a code can provide: "X" is the X-basis
# memory experiment (data prepared and read out in the X basis, decoded with
# the X checks), "Z" the Z-basis one. Code modules key their circuits by the
# Pauli errors each one detects, so the X-basis circuit is circuits[Pauli.Z].
MEMORY_BASES = ("X", "Z")

# The memory basis of each key of a code module's circuits (str of a Pauli)
_BASIS_OF_CIRCUIT_KEY = {"Z": "X", "X": "Z"}


def circuit_bases(circuits):
    '''
        The memory bases of a code module's circuits.

        Parameters:
            circuits (dict): circuits as `get_code_and_circuits` returns them,
                             keyed by the Pauli errors each one detects

        Returns:
            frozenset[str]: their bases, among `MEMORY_BASES`
    '''
    return frozenset(_BASIS_OF_CIRCUIT_KEY[str(key)] for key in circuits)


@dataclass(frozen=True)
class MemoryBases:
    '''
        The memory experiment bases a code's instances provide: `default` for
        every instance, unless `overrides` names the instance.

        Attributes:
            default (frozenset[str]): bases of most instances
            overrides (tuple[tuple[Instance, frozenset[str]], ...]):
                instances that provide other bases, with theirs
    '''
    default: frozenset = frozenset(MEMORY_BASES)
    overrides: tuple = ()

    def __post_init__(self):
        for bases in [self.default] + [bases for _, bases in self.overrides]:
            if not bases or not set(bases) <= set(MEMORY_BASES):
                raise ValueError(f"memory bases must be a non-empty subset of {MEMORY_BASES}, "
                                 f"got {sorted(bases)}")

    @classmethod
    def of(cls, default=MEMORY_BASES, overrides=None):
        '''
            Parameters:
                default (Iterable[str]): bases of most instances
                overrides (dict[tuple | Instance, Iterable[str]] | None):
                    instances, as (n, k, d) or `Instance`, that provide other
                    bases, with theirs
        '''
        pairs = tuple(sorted((key if isinstance(key, Instance) else Instance(*key),
                              frozenset(bases))
                             for key, bases in (overrides or {}).items()))
        return cls(frozenset(default), pairs)

    def of_instance(self, instance: Instance):
        '''The bases `instance` provides.'''
        for key, bases in self.overrides:
            if key == instance:
                return bases
        return self.default

    def describe(self):
        '''A short description, or "" when every instance provides both bases.'''
        parts = [] if self.default == frozenset(MEMORY_BASES) else \
            [f"{_basis_list(self.default)}-basis only"]
        groups = {}
        for instance, bases in self.overrides:
            groups.setdefault(bases, []).append(str(instance))
        parts += [f"{_basis_list(bases)}-basis only: {', '.join(instances)}"
                  for bases, instances in sorted(groups.items(), key=lambda g: sorted(g[0]))]
        return "; ".join(parts)


def _basis_list(bases):
    return "/".join(sorted(bases))


@dataclass(frozen=True)
class CodeSpec:
    '''
        Everything Arqade knows about one QEC code.

        Attributes:
            name (str): the CLI token, and the directory name under codes/
            display_name (str): how the code is labelled in figures and messages
            module (str): dotted path of the module providing
                          `get_code_and_circuits`, imported lazily
            instances (InstanceSupport): which [[n,k,d]] this code can build
            data_qubit_ids (DataQubitIDs | Callable):
                how to find the code's data qubits in the Stim SM circuit --
                either a `DataQubitIDs` member or, for a code registered from
                outside this package, any callable taking the code object
            default_decoder (str): decoder the experiments fall back to
            bases (MemoryBases): the memory experiment bases each instance
                provides; both, unless the spec says otherwise
            predecoder_root (Path | str | None):
                directory holding this code's built predecoder data, as
                `<predecoder_root>/<name>/[[n,k,d]]/`. Built-in codes leave this
                None and fall back to `DEFAULT_PREDECODER_ROOT`, which lives
                inside the installed package; an externally registered code
                should set it, since site-packages is the wrong place (and may be
                read-only) for its output.
            provenance (str):
                where this spec came from, shown by `catalogue()`. Set
                automatically for entry-point plugins.
    '''
    name: str
    display_name: str
    module: str
    instances: InstanceSupport
    data_qubit_ids: object
    default_decoder: str
    bases: MemoryBases = MemoryBases()
    predecoder_root: object = None
    provenance: str = "built-in"

    @property
    def root(self):
        '''
            The directory under which this code's predecoder data lives.
        '''
        return Path(self.predecoder_root) if self.predecoder_root is not None \
            else DEFAULT_PREDECODER_ROOT

    def extract_data_qubit_ids(self, code):
        '''
            Returns the Stim circuit qubit IDs of `code`'s data qubits, using
            whichever strategy this spec records.

            Parameters:
                code: the code object returned by `get_code_and_circuits`
        '''
        return _extract_data_qubit_ids(self.data_qubit_ids, code)

    def supports(self, instance: Instance):
        '''
            Whether this code can construct `instance`.

            Parameters:
                instance (Instance): the instance to test
        '''
        return self.instances.contains(instance)

    def require(self, instance: Instance):
        '''
            Raises `UnsupportedInstance` unless this code can build `instance`.

            The message names what was asked for, what is available, and -- where
            one can be guessed -- the instance that was probably meant.

            Parameters:
                instance (Instance): the instance to validate
        '''
        if self.supports(instance):
            return instance

        lines = [f"{self.name} does not support {instance}."]

        # For a distance family, the derived n and k are the most useful hint
        if isinstance(self.instances, DistanceFamily) \
                and instance.d >= self.instances.min_d and instance.d % 2 == 1:
            implied = self.instances.implied(instance.d)
            lines.append(f"d={instance.d} requires n={implied.n}, k={implied.k}.")
        else:
            nearest = self.instances.nearest(instance)
            if nearest is not None:
                lines.append(f"Closest match: {nearest}.")

        lines.append(f"Supported: {self.instances.describe()}")
        raise UnsupportedInstance(" ".join(lines))

    def bases_of(self, instance: Instance):
        '''
            The memory experiment bases `instance` provides.

            Returns:
                frozenset[str]: among `MEMORY_BASES`
        '''
        return self.bases.of_instance(instance)

    def require_bases(self, instance: Instance, bases):
        '''
            Raises `UnsupportedBasis` unless `instance` provides a memory
            experiment in each of `bases`.

            Parameters:
                instance (Instance): the instance
                bases (Iterable[str]): the bases asked for, among `MEMORY_BASES`
        '''
        bases = set(bases)
        unknown = bases - set(MEMORY_BASES)
        if unknown:
            raise UnsupportedBasis(f"{sorted(unknown)} {'is' if len(unknown) == 1 else 'are'} "
                                   f"not a memory basis; the bases are {list(MEMORY_BASES)}.")
        available = self.bases_of(instance)
        missing = bases - available
        if missing:
            raise UnsupportedBasis(
                f"{self.name} {instance} has no {_basis_list(missing)}-basis memory experiment; "
                f"it provides only the {_basis_list(available)} basis.")
        return instance

    def get_code_and_circuits(self, instance: Instance, p: float, noise_model: str,
                              bases=None):
        '''
            Validates `instance` (and that it provides `bases`), then builds
            the code and its noisy syndrome measurement circuits.

            The code module is imported here rather than at registry import time,
            so requesting one code never pays for another's dependencies.

            Parameters:
                instance (Instance): the instance to construct
                p (float): physical error rate
                noise_model (str): noise model name
                bases (Iterable[str] | None): the memory bases the caller will
                    use, among `MEMORY_BASES`; refused with `UnsupportedBasis`
                    before anything is built if the instance lacks one

            Returns:
                (tuple): the code and its circuits, keyed by the Pauli errors
                         each one detects (see `circuit_bases`)
        '''
        self.require(instance)
        if bases is not None:
            self.require_bases(instance, bases)
        module = importlib.import_module(self.module)
        return module.get_code_and_circuits(instance.params, p, noise_model)


def _code_module(name: str):
    '''
        Dotted module path for a code, following the codes/<name>/<name>.py
        layout every code in the package uses.

        Parameters:
            name (str): the code's registered name
    '''
    return f"arqade.codes.{name}.{name}"


# Rotated surface code: one logical qubit on a d x d lattice.
# Checked against every built instance: d = 3,5,7,9,11 -> n = 9,25,49,81,121.
_SURFACE_FAMILY = DistanceFamily(min_d=3, nk_from_d=lambda d: (d * d, 1))

# Triangular 6.6.6 colour code: one logical qubit, n = (3d^2 + 1) / 4.
# Checked against every built instance: d = 3..15 -> n = 7,19,37,61,91,127,169.
_COLOR_FAMILY = DistanceFamily(min_d=3, nk_from_d=lambda d: ((3 * d * d + 1) // 4, 1))

_BUILTIN_SPECS = {
    spec.name: spec for spec in [
        CodeSpec(
            name="surface_code",
            display_name="Surface Code",
            module=_code_module("surface_code"),
            instances=_SURFACE_FAMILY,
            data_qubit_ids=DataQubitIDs.QLDPC_BOOKKEEPING,
            default_decoder="mwpm",
        ),
        CodeSpec(
            name="color_code",
            display_name="Color Code",
            module=_code_module("color_code"),
            instances=_COLOR_FAMILY,
            data_qubit_ids=DataQubitIDs.CODE_ATTR,
            default_decoder="bposd",
        ),
        CodeSpec(
            name="bb_code",
            display_name="BB Code",
            module=_code_module("bb_code"),
            instances=Enumerated.of((72, 12, 6), (108, 8, 10), (144, 12, 12)),
            data_qubit_ids=DataQubitIDs.CODE_ATTR,
            default_decoder="bposd",
        ),
        CodeSpec(
            name="gb_code",
            display_name="GB Code",
            module=_code_module("gb_code"),
            instances=Enumerated.of((72, 8, 10), (90, 8, 10),
                                    (96, 10, 12), (128, 16, 8)),
            data_qubit_ids=DataQubitIDs.QLDPC_BOOKKEEPING,
            default_decoder="relaybp5",
        ),
        CodeSpec(
            name="rqt_code",
            display_name="RQT Code",
            module=_code_module("rqt_code"),
            instances=Enumerated.of((54, 11, 4), (108, 18, 4), (60, 2, 6)),
            data_qubit_ids=DataQubitIDs.QLDPC_BOOKKEEPING,
            default_decoder="bposd",
        ),
        # The published directional tile code circuits (codes/directional_tile_code/instances),
        # one code per hardware connectivity: [[52,10,3]] exists for both.
        # tests/test_directional_tile_code.py checks these lists against the
        # instances on disk.
        CodeSpec(
            name="directional_tile_code",
            display_name="Directional Tile Code",
            module=_code_module("directional_tile_code"),
            instances=Enumerated.of(
                (24, 4, 3), (40, 4, 4), (60, 4, 5), (84, 4, 6), (112, 4, 7),
                (144, 4, 8), (180, 4, 9),                                     # NNESENN
                (52, 10, 3), (76, 10, 4), (115, 10, 5), (162, 10, 6),
                (217, 10, 7),                                                 # NNEESEENN
                (74, 14, 5), (104, 14, 6), (182, 14, 10), (241, 14, 12),
                (323, 14, 15),                                                # NNEESESEENN
            ),
            data_qubit_ids=DataQubitIDs.CODE_ATTR,
            default_decoder="bposd",
        ),
        CodeSpec(
            name="directional_tile_code_hex",
            display_name="Directional Tile Code (Hex)",
            module=_code_module("directional_tile_code_hex"),
            instances=Enumerated.of((52, 10, 3), (74, 10, 4), (104, 10, 5),
                                    (199, 10, 7), (295, 10, 9)),              # ENESSWSSENE
            data_qubit_ids=DataQubitIDs.CODE_ATTR,
            default_decoder="bposd",
        ),
        # The published directional code circuits
        # (codes/directional_code/instances), X-basis memory experiments only.
        # tests/test_directional_code.py checks this list against the
        # instances on disk.
        CodeSpec(
            name="directional_code",
            display_name="Directional Code",
            module=_code_module("directional_code"),
            instances=Enumerated.of(
                (36, 4, 4), (72, 4, 6), (144, 4, 8),                          # NEEEN
                (32, 6, 4), (48, 6, 4), (96, 6, 6), (128, 6, 8), (192, 6, 8), # NNEENN
                (48, 12, 4), (72, 12, 4), (144, 12, 6), (192, 12, 8),
                (288, 12, 8),                                                 # NNEEENN
                (64, 18, 4), (96, 18, 4), (192, 18, 6), (256, 18, 8),
                (384, 18, 8),                                                 # NNEEEENN
            ),
            data_qubit_ids=DataQubitIDs.CODE_ATTR,
            default_decoder="bposd",
            bases=MemoryBases.of(default="X"),
        ),
        # The published vine code circuits (codes/vine_code/instances).
        # tests/test_vine_code.py checks this list against the instances on
        # disk.
        CodeSpec(
            name="vine_code",
            display_name="Vine Code",
            module=_code_module("vine_code"),
            instances=Enumerated.of(
                (62, 6, 3), (114, 6, 5), (266, 6, 7),
                (435, 6, 10),                                                 # 1S2W4S3
                (57, 9, 3), (173, 9, 5), (353, 9, 7),                         # 1S2WW4S3
                (83, 4, 5),                                                   # 1SENES3
            ),
            data_qubit_ids=DataQubitIDs.CODE_ATTR,
            default_decoder="bposd",
            # The circuits drawn in the paper's Figs. 5d ([[435,6,10]]) and 11
            # were published as X-basis memory experiments
            bases=MemoryBases.of(overrides={(435, 6, 10): "X", (83, 4, 5): "X"}),
        ),
    ]
}


'''
    Registration and plugin discovery
    =================================

    The registry is an extension point, not a closed list. A project that does
    not live in this repository can add a code in three ways, all of which land
    in the same table:

      1. An entry point in the installed distribution's own metadata, which is
         the mechanism to prefer since it needs no import ordering:

             [project.entry-points."arqade.codes"]
             my_code = "mypkg.arqade_codes:SPEC"

         The named object is either a `CodeSpec` or a zero-argument callable
         returning one (or an iterable of them, for a package shipping several).

      2. A direct call to `register(spec)`, for a consumer that would rather
         wire things up in Python. Anything that already read `names()` will not
         see a code registered after the fact, so prefer entry points for codes
         that need to appear in `--help`.

      3. The ARQADE_CODE_PLUGINS environment variable, a path-separated list of
         modules to import for their side effects, for experimenting without
         packaging anything:

             ARQADE_CODE_PLUGINS=mypkg.codes:other.codes
'''

# Entry point group third-party distributions advertise codes under
PLUGIN_ENTRY_POINT_GROUP = "arqade.codes"

# Environment variable naming extra modules to import for their registrations
PLUGIN_ENV_VAR = "ARQADE_CODE_PLUGINS"

# Codes registered at runtime, kept apart from the built-ins so `catalogue`,
# provenance and the built-in test suite can tell them apart
_REGISTERED = {}

# Plugin discovery runs at most once, on first lookup
_plugins_loaded = False


class PluginLoadError(RegistryError):
    '''Raised when a third-party code plugin cannot be loaded.'''


def register(spec: CodeSpec, override: bool = False):
    '''
        Registers a code with this Arqade installation.

        Parameters:
            spec (CodeSpec): the code to add
            override (bool): replace an existing registration of the same name.
                             Without this, shadowing a name is an error rather
                             than something that happens silently.

        Returns:
            CodeSpec: the registered spec

        Raises:
            TypeError: if `spec` is not a CodeSpec
            UnknownCode: never; name clashes raise ValueError
            ValueError: if the name is already taken and `override` is False
    '''
    if not isinstance(spec, CodeSpec):
        raise TypeError(f"register expects a CodeSpec, got {type(spec).__name__}")

    existing = _BUILTIN_SPECS.get(spec.name) or _REGISTERED.get(spec.name)
    if existing is not None and not override:
        raise ValueError(
            f"a code named {spec.name!r} is already registered "
            f"({existing.provenance}). Pass override=True to replace it."
        )

    _REGISTERED[spec.name] = spec
    return spec


def unregister(name: str):
    '''
        Removes a runtime registration. Built-in codes cannot be removed.

        Parameters:
            name (str): the code name to drop

        Returns:
            bool: whether anything was removed
    '''
    return _REGISTERED.pop(name, None) is not None


def _register_from_object(obj, provenance: str):
    '''
        Registers whatever a plugin exposed: a CodeSpec, an iterable of them, or
        a callable returning either.

        Parameters:
            obj: the object named by an entry point
            provenance (str): description used in error messages and `catalogue`
    '''
    if callable(obj) and not isinstance(obj, CodeSpec):
        obj = obj()

    candidates = [obj] if isinstance(obj, CodeSpec) else list(obj)
    if not candidates:
        raise PluginLoadError(f"{provenance} registered no codes")

    for candidate in candidates:
        if not isinstance(candidate, CodeSpec):
            raise PluginLoadError(
                f"{provenance} produced {type(candidate).__name__}, "
                f"expected a CodeSpec"
            )
        # Record where the code came from, unless the plugin said itself
        if candidate.provenance == "built-in":
            candidate = replace(candidate, provenance=provenance)
        register(candidate)


def _load_plugins():
    '''
        Discovers externally registered codes, from entry points first and then
        from ARQADE_CODE_PLUGINS.

        A plugin that fails to load raises rather than being skipped: a silently
        absent code resurfaces later as a confusing "no code named ..." error,
        which is harder to diagnose than a load failure naming the culprit.
    '''
    from importlib.metadata import entry_points

    for entry in entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
        dist = getattr(getattr(entry, "dist", None), "name", None)
        provenance = f"{dist or 'unknown distribution'} (entry point {entry.name!r})"
        try:
            _register_from_object(entry.load(), provenance)
        except RegistryError:
            raise
        except Exception as error:
            raise PluginLoadError(
                f"could not load code plugin {entry.name!r} from "
                f"{dist or entry.value}: {type(error).__name__}: {error}"
            ) from error

    for module_path in filter(None, os.environ.get(PLUGIN_ENV_VAR, "").split(os.pathsep)):
        provenance = f"{PLUGIN_ENV_VAR}={module_path}"
        try:
            module = importlib.import_module(module_path)
        except Exception as error:
            raise PluginLoadError(
                f"could not import {module_path!r} named by {PLUGIN_ENV_VAR}: "
                f"{type(error).__name__}: {error}"
            ) from error

        # A module may register in its own body, or expose SPEC/SPECS
        exposed = getattr(module, "SPECS", None) or getattr(module, "SPEC", None)
        if exposed is not None:
            _register_from_object(exposed, provenance)


def _ensure_loaded():
    '''Runs plugin discovery once, before the first registry lookup.'''
    global _plugins_loaded
    if not _plugins_loaded:
        # Set first so a plugin that itself queries the registry cannot recurse
        _plugins_loaded = True
        try:
            _load_plugins()
        except Exception:
            _plugins_loaded = False
            raise


def _all_specs():
    '''Built-in codes plus everything registered at runtime.'''
    _ensure_loaded()
    return {**_BUILTIN_SPECS, **_REGISTERED}


def builtin_names():
    '''
        Only the code names shipped with Arqade, sorted.

        Used by this package's own tests, which assert things about the built-in
        set that a third-party plugin has no obligation to satisfy.
    '''
    return sorted(_BUILTIN_SPECS)


def names():
    '''
        Every registered code name, sorted, including codes contributed by
        plugins. Suitable for an argparse `choices=` list.
    '''
    return sorted(_all_specs())


def specs():
    '''Every registered `CodeSpec`, ordered by name.'''
    table = _all_specs()
    return [table[name] for name in sorted(table)]


def spec(name: str):
    '''
        The `CodeSpec` registered under `name`.

        Parameters:
            name (str): the code name to look up

        Raises:
            UnknownCode: if no code is registered under that name
    '''
    table = _all_specs()
    try:
        return table[name]
    except KeyError:
        known = sorted(table)
        message = f"no code named {name!r}."
        suggestions = get_close_matches(name, known, n=2, cutoff=0.6)
        if suggestions:
            quoted = " or ".join(repr(s) for s in suggestions)
            message += f" Did you mean {quoted}?"
        message += f" Registered: {', '.join(known)}"
        raise UnknownCode(message) from None


def parse_instance(text: str):
    '''
        Parses an "n,k,d" string into an `Instance`, without checking whether
        any code supports it.

        Parameters:
            text (str): the instance in n,k,d notation

        Raises:
            MalformedInstance: if `text` is not three comma-separated integers
    '''
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise MalformedInstance(
            f"instance {text!r} is malformed. Instances are given as three "
            f"comma-separated integers in [[n,k,d]] order, e.g. 9,1,3."
        )
    return Instance(*(int(part) for part in parts))


def resolve(name: str, instance):
    '''
        Looks up a code and validates one of its instances in a single step.

        Parameters:
            name (str): the code name
            instance (str | tuple | Instance):
                the instance, as an "n,k,d" string, an (n,k,d) tuple, or an
                already-built `Instance`

        Returns:
            tuple[CodeSpec, Instance]: the resolved code and validated instance

        Raises:
            UnknownCode, MalformedInstance, UnsupportedInstance
    '''
    code = spec(name)

    if isinstance(instance, str):
        instance = parse_instance(instance)
    elif isinstance(instance, tuple):
        instance = Instance(*instance)

    code.require(instance)
    return code, instance


def resolve_all(name: str, instances):
    '''
        Looks up a code and validates every one of the requested instances,
        reporting all failures at once.

        Validating the whole batch up front matters for `build_predecoder`, where
        constructing one instance can take hours: a typo in the last of five
        instances should not be discovered after the first four have been built.

        Parameters:
            name (str): the code name
            instances (iterable): instances as "n,k,d" strings, (n,k,d) tuples,
                                  or `Instance` objects

        Returns:
            tuple[CodeSpec, list[Instance]]: the code and its validated instances

        Raises:
            UnknownCode, MalformedInstance, UnsupportedInstance
    '''
    code = spec(name)
    requested_all = list(instances)

    resolved, problems = [], []
    for requested in requested_all:
        try:
            _, instance = resolve(name, requested)
            resolved.append(instance)
        except (MalformedInstance, UnsupportedInstance) as error:
            problems.append(error)

    # A single bad instance is reported on its own terms; each message already
    # names the instance it is about, so aggregating adds nothing until there is
    # more than one thing to say
    if len(problems) == 1:
        raise problems[0]
    if problems:
        raise UnsupportedInstance(
            f"{len(problems)} of {len(requested_all)} requested instances are "
            f"unusable:\n  " + "\n  ".join(str(p) for p in problems)
        )

    return code, resolved


def catalogue():
    '''
        A formatted listing of every registered code and what it supports,
        suitable for an argparse epilog or a `--list-codes` flag.

        Codes contributed by a plugin are annotated with where they came from, so
        it is clear which installation a name is coming from.
    '''
    all_specs = specs()
    width = max(len(code.name) for code in all_specs)
    lines = ["supported codes and instances:"]
    for code in all_specs:
        line = f"  {code.name:<{width}}  {code.instances.describe()}"
        if code.bases.describe():
            line += f" ({code.bases.describe()})"
        if code.provenance != "built-in":
            line += f"   [from {code.provenance}]"
        lines.append(line)
    return "\n".join(lines)


class _ListCodesAction:
    '''
        argparse action that prints the catalogue and exits during parsing.

        Implemented as an action rather than something the caller checks after
        parsing so that --list-codes works in every entry point, whether or not
        it goes on to use `parse_code_selection`.
    '''

    def __init__(self, option_strings, dest, help=None):
        self.option_strings = option_strings
        self.dest = dest
        self.help = help
        self.nargs = 0
        self.const = None
        self.default = False
        self.type = None
        self.choices = None
        self.required = False
        self.metavar = None
        self.deprecated = False

    def __call__(self, parser, namespace, values, option_string=None):
        print(catalogue())
        parser.exit(0)

    def format_usage(self):
        return self.option_strings[0]


def add_code_arguments(parser, default_code=None,
                       code_help="QEC code to operate on",
                       instance_help=None):
    '''
        Adds the -c/--code_name and -i/--code_instances options every Arqade
        entry point takes, with `choices` drawn from the registry so the list can
        never drift from the codes that actually exist.

        Parameters:
            parser (argparse.ArgumentParser): the parser to extend
            default_code (str | None): default for -c, validated eagerly so a
                                       stale default fails at import, not at run
            code_help (str): help text for -c
            instance_help (str | None): help text for -i

        Returns:
            argparse.ArgumentParser: the same parser, for chaining
    '''
    if default_code is not None:
        spec(default_code)  # fail loudly now rather than silently accepting it

    parser.add_argument("-c", "--code_name", choices=names(),
                        default=default_code, help=code_help)
    parser.add_argument("-i", "--code_instances", nargs="+", metavar="N,K,D",
                        help=instance_help or (
                            "Space-separated code instances, each in n,k,d "
                            "notation (e.g. 9,1,3 25,1,5). Run with --list-codes "
                            "to see what each code supports."
                        ))
    parser.add_argument("--list-codes", action=_ListCodesAction,
                        help="Print the supported codes and instances, then exit")
    return parser


def parse_code_selection(args, default_instances=()):
    '''
        Turns parsed arguments into a validated code and instance list.

        Handles --list-codes by printing the catalogue and exiting, so callers do
        not each reimplement it.

        Parameters:
            args (argparse.Namespace): parsed args from a parser that was passed
                                       through `add_code_arguments`
            default_instances (iterable): instances to use when -i is omitted

        Returns:
            tuple[CodeSpec, list[Instance]]: the code and its validated instances
    '''
    requested = args.code_instances or list(default_instances)
    if not requested:
        raise MalformedInstance(
            "no code instances given. Pass -i with one or more n,k,d instances "
            "(e.g. -i 9,1,3), or --list-codes to see what is supported."
        )

    return resolve_all(args.code_name, requested)


def built_instances(name: str, root=None):
    '''
        The instances that have predecoder artifacts on disk, by scanning
        `<root>/<name>/[[n,k,d]]/`.

        This answers a different question from `CodeSpec.supports`: an instance
        can be perfectly constructible and simply not built yet.

        Parameters:
            name (str): the code name
            root (Path | str | None): directory holding per-code predecoder
                output. Defaults to the code's own `predecoder_root`, which for
                a built-in code is `DEFAULT_PREDECODER_ROOT` and for a plugin is
                wherever that plugin keeps its data.

        Returns:
            list[Instance]: the built instances, sorted
    '''
    code = spec(name)  # validate the name even if nothing is on disk

    code_dir = Path(root if root is not None else code.root) / name
    if not code_dir.is_dir():
        return []

    found = []
    for child in code_dir.iterdir():
        match = _INSTANCE_DIR.match(child.name)
        if child.is_dir() and match:
            found.append(Instance(*(int(g) for g in match.groups())))
    return sorted(found)


def require_built(name: str, instance, root=None):
    '''
        Raises `PredecoderNotBuilt` unless predecoder artifacts exist on disk
        for an instance, naming the command that would build them.

        Parameters:
            name (str): the code name
            instance (str | tuple | Instance): the instance to check
            root (Path | str | None): directory holding per-code predecoder
                output; defaults to the code's own `predecoder_root`

        Returns:
            tuple[CodeSpec, Instance]: the resolved code and validated instance
    '''
    code, instance = resolve(name, instance)
    search_root = Path(root if root is not None else code.root)

    available = built_instances(name, search_root)
    if instance in available:
        return code, instance

    lines = [f"no predecoder for {code.name} {instance} under {search_root}/."]
    if available:
        lines.append(f"Built: {', '.join(str(i) for i in available)}.")
    lines.append(
        "Build it with: arqade-build-predecoder "
        f"-c {code.name} -i {instance.n},{instance.k},{instance.d} -p"
    )
    raise PredecoderNotBuilt(" ".join(lines))


def check_spec(candidate, build=True, noise_model="si1000"):
    '''
        Validates a `CodeSpec` the way this package's own test suite validates
        the built-in codes, so a plugin author can check their spec before it is
        discovered inside a long-running job.

        Parameters:
            candidate (CodeSpec): the spec to check (it need not be registered)
            build (bool): also construct the smallest advertised instance and
                          confirm the recorded `data_qubit_ids` strategy works
            noise_model (str): noise model to use when `build` is True

        Returns:
            list[str]: problems found, empty if the spec looks sound
    '''
    problems = []

    if not isinstance(candidate, CodeSpec):
        return [f"expected a CodeSpec, got {type(candidate).__name__}"]

    if not candidate.name or not candidate.name.isidentifier():
        problems.append(f"name {candidate.name!r} is not a valid identifier")
    if not candidate.display_name:
        problems.append("display_name is empty")
    if not isinstance(candidate.instances, InstanceSupport):
        problems.append("instances must be an InstanceSupport")
    if not (isinstance(candidate.data_qubit_ids, DataQubitIDs)
            or callable(candidate.data_qubit_ids)):
        problems.append("data_qubit_ids must be a DataQubitIDs member or callable")
    if not isinstance(candidate.bases, MemoryBases):
        problems.append("bases must be a MemoryBases")

    try:
        module = importlib.import_module(candidate.module)
    except Exception as error:
        problems.append(f"module {candidate.module!r} is not importable: {error}")
        return problems

    if not hasattr(module, "get_code_and_circuits"):
        problems.append(f"{candidate.module} defines no get_code_and_circuits")

    examples = candidate.instances.examples(limit=1) \
        if isinstance(candidate.instances, InstanceSupport) else []
    if not examples:
        problems.append("instances advertises nothing that could be built")
        return problems

    if build and not problems:
        instance = examples[0]
        try:
            code, circuits = candidate.get_code_and_circuits(
                instance, 0.001, noise_model
            )
        except Exception as error:
            problems.append(
                f"building {instance} failed: {type(error).__name__}: {error}"
            )
            return problems

        if getattr(code, "num_qubits", None) != instance.n:
            problems.append(
                f"{instance} built a code with num_qubits="
                f"{getattr(code, 'num_qubits', None)!r}"
            )
        if not circuits:
            problems.append(f"{instance} produced no circuits")
        elif isinstance(candidate.bases, MemoryBases):
            try:
                built = circuit_bases(circuits)
            except KeyError as error:
                problems.append(f"{instance} keyed a circuit {error}, not by a Pauli X or Z")
            else:
                if built != candidate.bases_of(instance):
                    problems.append(
                        f"{instance} built {_basis_list(built)}-basis circuits, but the spec "
                        f"declares the {_basis_list(candidate.bases_of(instance))} basis")
        try:
            if not len(candidate.extract_data_qubit_ids(code)):
                problems.append("data_qubit_ids returned nothing")
        except Exception as error:
            problems.append(
                f"data_qubit_ids failed: {type(error).__name__}: {error}"
            )

    return problems
