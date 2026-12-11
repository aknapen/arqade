'''
    The files a built predecoder is stored in, in its folder
    `<root>/<code>/[[n,k,d]]/`:

        circuit.stim            the syndrome measurement circuit, in stim's text format
        code.json               what else the simulations need: the number of qubits and
                                of syndromes per round, the observables, and the layout
                                the primitives were built against
        primitives.json         the predecoding primitives, each once, grouped by class in
                                the order software Arqade applies them, and, for builds
                                with a pipeline, its stages and window masks (hardware
                                Arqade) as indices into that list
        dem_error_classes.json  the class of every DEM error (`arqade.dem_classes`)

    All are text, so they load whatever the versions of stim, NumPy and
    Python, and nothing in them runs code when read. code.json holds a hash of
    circuit.stim, so a circuit that does not belong to it is refused.
'''
import hashlib
import json
from pathlib import Path

import numpy as np
import stim

from arqade.arqade_builder import Primitive, _primitive_key, window_classes
from arqade.circuit_layout import CircuitLayout
from arqade.errors import ArqadeError

CIRCUIT_FILE = "circuit.stim"
CODE_FILE = "code.json"
PRIMITIVES_FILE = "primitives.json"

FORMAT = 1


class BuildFilesError(ArqadeError):
    '''A build's files are missing, malformed, or do not belong together.'''


# ---- code.json and circuit.stim -------------------------------------------------

def save_code(directory, circuit: stim.Circuit, observables, num_syndromes: int,
              num_qubits: int, layout: CircuitLayout | None = None,
              circuit_variant: str | None = None):
    '''
        Writes circuit.stim and code.json into a build's folder.

        Parameters:
            directory: the build's folder
            circuit (stim.Circuit): the circuit the predecoder is built from
            observables: the code's logical observables, one row of
                `num_qubits` bits each (any array-like, e.g. a galois GF2 matrix)
            num_syndromes (int): syndromes per SM round
            num_qubits (int): the code's data qubits
            layout (CircuitLayout | None): where each detector goes in the
                syndrome buffer, as the primitives were built against it
            circuit_variant (str | None): how the circuit differs from the
                code's published one, if it does (e.g. "reset_only")
    '''
    directory = Path(directory)
    text = str(circuit) + "\n"
    rows = np.asarray(observables, dtype=np.uint8)
    if rows.ndim != 2 or rows.shape[1] != num_qubits:
        raise BuildFilesError(f"observables of shape {rows.shape}; expected one row of "
                              f"{num_qubits} bits per observable")
    data = {
        "format": FORMAT,
        "circuit_sha256": _sha256(text),
        "num_qubits": int(num_qubits),
        "num_syndromes": int(num_syndromes),
        "circuit_variant": circuit_variant,
        # The data qubits each observable acts on
        "observables": [[int(q) for q in np.flatnonzero(row)] for row in rows],
        "layout": None if layout is None else layout.to_dict(),
    }
    _write_text(directory / CIRCUIT_FILE, text)
    _write_json(directory / CODE_FILE, data)


def load_code(directory) -> dict:
    '''
        Reads a build's circuit.stim and code.json.

        Returns:
            dict: "circuit" (stim.Circuit), "observables" (np.ndarray, uint8,
                one row per observable), "num_syndromes", "num_qubits",
                "layout" (CircuitLayout | None: None for builds that saved
                none, which follow the regular layout) and "circuit_variant"
    '''
    directory = Path(directory)
    data = _read_json(directory, CODE_FILE)
    path = directory / CIRCUIT_FILE
    if not path.exists():
        raise BuildFilesError(f"{path} not found; it is part of the build with {CODE_FILE}")
    text = path.read_text()
    if _sha256(text) != data["circuit_sha256"]:
        raise BuildFilesError(f"{path} is not the circuit {CODE_FILE} was written with "
                              f"(its hash differs); rebuild the predecoder")
    circuit = stim.Circuit(text)
    observables = np.zeros((len(data["observables"]), data["num_qubits"]), dtype=np.uint8)
    for row, qubits in zip(observables, data["observables"]):
        row[qubits] = 1
    layout = data["layout"]
    return {
        "circuit": circuit,
        "observables": observables,
        "num_syndromes": data["num_syndromes"],
        "num_qubits": data["num_qubits"],
        "layout": None if layout is None else CircuitLayout.from_dict(circuit, layout),
        "circuit_variant": data["circuit_variant"],
    }


# ---- primitives.json --------------------------------------------------------------

def save_primitives(directory, primitive_classes: dict[str, list[Primitive]],
                    pipeline: list[list[Primitive]] | None = None,
                    window_masks: dict | None = None):
    '''
        Writes primitives.json into a build's folder.

        Parameters:
            directory: the build's folder
            primitive_classes (dict[str, list[Primitive]]): the primitives of
                each class, in the order software Arqade applies them
            pipeline (list[list[Primitive]] | None): the pipeline stages, if
                built; they must hold the same primitives
            window_masks (dict | None): the pipeline's window masks
                (`arqade.arqade_builder.window_masks`), if made
    '''
    table, index = [], {}
    classes = {}
    for name, members in primitive_classes.items():
        classes[name] = []
        for p in members:
            key = _primitive_key(p)
            if key in index:
                raise BuildFilesError(f"primitive {p} appears twice among the classes")
            index[key] = len(table)
            classes[name].append(len(table))
            table.append(p)

    stages = None
    if pipeline is not None:
        stages, seen = [], set()
        for s, stage in enumerate(pipeline):
            stages.append([])
            for p in stage:
                i = index.get(_primitive_key(p))
                if i is None or table[i].priority != p.priority:
                    raise BuildFilesError(f"stage {s} holds a primitive that is not among the "
                                          f"classes, or with another priority: {p}")
                if i in seen:
                    raise BuildFilesError(f"primitive {p} appears twice in the pipeline")
                seen.add(i)
                stages[-1].append(i)
        if len(seen) != len(table):
            raise BuildFilesError(f"the pipeline holds {len(seen)} of the {len(table)} "
                                  f"primitives of the classes")

    masks = None
    if window_masks is not None:
        if pipeline is None:
            raise BuildFilesError("window masks need the pipeline they were made for")
        period, enabled = window_classes(window_masks, pipeline)
        masks = {"period": int(period),
                 "classes": [[[int(c) for c in cs] for cs in stage] for stage in enabled]}

    data = {
        "format": FORMAT,
        "about": "Each predecoding primitive once: the (window round, slot) syndromes it "
                 "checks, the observables it flips, its class and its priority. 'classes' "
                 "lists them by class in the order software Arqade applies them; "
                 "'pipeline' (hardware Arqade) gives each stage's primitives, and "
                 "'window_masks' the window classes (window index mod period) each of "
                 "them runs in, parallel to 'pipeline'.",
        "primitives": [{"syndromes": sorted([int(r), int(s)] for r, s in p.syndromes),
                        "observables": sorted(int(o) for o in p.observables),
                        "class": p._class,
                        "priority": int(p.priority)} for p in table],
        "classes": classes,
        "pipeline": stages,
        "window_masks": masks,
    }
    _write_json(Path(directory) / PRIMITIVES_FILE, data)


def _primitives(directory) -> tuple[dict, list[Primitive]]:
    data = _read_json(directory, PRIMITIVES_FILE)
    return data, [_primitive(p) for p in data["primitives"]]


def _primitive(p: dict) -> Primitive:
    prim = Primitive([tuple(s) for s in p["syndromes"]], p["observables"], p["class"])
    prim.priority = p["priority"]
    return prim


def load_primitive_classes(directory) -> dict[str, list[Primitive]]:
    '''The primitives of each class, in the order software Arqade applies them.'''
    data, table = _primitives(directory)
    return {name: [table[i] for i in members] for name, members in data["classes"].items()}


def load_pipeline(directory) -> list[list[Primitive]] | None:
    '''The pipeline stages (hardware Arqade), or None if the build has none.'''
    data, table = _primitives(directory)
    if data["pipeline"] is None:
        return None
    return [[table[i] for i in stage] for stage in data["pipeline"]]


def load_window_masks(directory) -> dict | None:
    '''
        The pipeline's window masks, as `arqade.arqade_builder.window_masks`
        makes them ("period", "classes" and "keys"), or None if the build has
        none.
    '''
    data, table = _primitives(directory)
    masks = data["window_masks"]
    if masks is None:
        return None
    return {"period": masks["period"],
            "classes": [[tuple(cs) for cs in stage] for stage in masks["classes"]],
            "keys": [[_primitive_key(table[i]) for i in stage] for stage in data["pipeline"]]}


def build_contents(directory) -> dict:
    '''Whether a build has a pipeline and window masks, without building the primitives.'''
    data = _read_json(directory, PRIMITIVES_FILE)
    return {"pipeline": data["pipeline"] is not None,
            "window_masks": data["window_masks"] is not None}


# ---- Reading and writing ----------------------------------------------------------

def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _read_json(directory, name: str) -> dict:
    path = Path(directory) / name
    if not path.exists():
        raise BuildFilesError(f"{path} not found; build the predecoder with "
                              f"arqade-build-predecoder")
    data = json.loads(path.read_text())
    if data.get("format") != FORMAT:
        raise BuildFilesError(f"{path}: unknown format {data.get('format')!r} "
                              f"(this version reads format {FORMAT})")
    return data


def _write_text(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _write_json(path: Path, data):
    _write_text(path, _dumps(data) + "\n")


def _dumps(value, indent: int = 0) -> str:
    '''
        JSON with one line per small item: lists of numbers, primitives and
        the like stay on one line, so files are readable and grep-able
        without a line per number.
    '''
    if _flat(value):
        return json.dumps(value, separators=(", ", ": "))
    pad, inner = " " * indent, " " * (indent + 1)
    if isinstance(value, dict):
        items = [f"{inner}{json.dumps(k)}: {_dumps(v, indent + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    items = [inner + _dumps(v, indent + 1) for v in value]
    return "[\n" + ",\n".join(items) + "\n" + pad + "]"


def _flat(value) -> bool:
    '''
        Whether a value goes on one line: a list of numbers (however long), or
        a short list or dict holding numbers, strings and lists of them (a
        primitive, a stage, a syndrome)
    '''
    if isinstance(value, list) and all(_simple(v, 0) for v in value):
        return True
    if isinstance(value, dict):
        simple = all(_simple(v, 2) for v in value.values())
    elif isinstance(value, list):
        simple = all(_simple(v, 1) for v in value)
    else:
        return True
    return simple and len(json.dumps(value)) <= 200


def _simple(value, depth: int) -> bool:
    '''A scalar, or lists of scalars nested at most `depth` deep.'''
    if isinstance(value, list):
        return depth > 0 and all(_simple(v, depth - 1) for v in value)
    return not isinstance(value, dict)
