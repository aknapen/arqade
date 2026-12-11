'''
    The error class (time_like, bulk_space_like, ...) of every error in a
    built circuit's detector error model (DEM), stored with the build in
    `DEM_CLASSES_FILE`.

    A DEM written by stim describes a circuit's repeated rounds once, inside
    `repeat` blocks, with detector ids relative to a running offset that
    `shift_detectors` advances. The errors are listed here in the order of
    `dem.flattened()`, which writes every repetition out with absolute
    detector ids. Each written line is classified once, at its first
    occurrence, and every repetition of it gets the same class: a repetition
    is the same error in a later round of the same repeated circuit. The last
    repetition is classified too and must agree, which catches a circuit whose
    repetitions differ in a way the classifier can see.

    The file stores one class per error, with the number of errors and a hash
    of their detector and observable targets, so a DEM that does not match
    (another circuit, or a stim version that orders errors differently) is
    refused instead of being labelled wrongly. Error probabilities are not
    part of the hash: they do not change which error is which.
'''
import hashlib
import json
from multiprocessing import Pool
from os import cpu_count
from pathlib import Path

import stim

from arqade.errors import ArqadeError

# File, in a built predecoder's directory, holding the class of each DEM error
DEM_CLASSES_FILE = "dem_error_classes.json"

FORMAT = 1

# Classes in the order their codes are assigned; others follow, sorted
_KNOWN_CLASSES = ("time_like", "bulk_space_like", "spacetime_like", "hook_like", "subset",
                  "untracked")
_CODES = "0123456789abcdefghijklmnopqrstuvwxyz"


class DemClassesError(ArqadeError):
    '''A DEM's error classes cannot be computed, stored or matched to the DEM.'''


# ---- The DEM's errors -------------------------------------------------------

def dem_errors(dem: stim.DetectorErrorModel) -> list[tuple[tuple[int, ...], stim.DemInstruction]]:
    '''
        The DEM's errors, in the order of `dem.flattened()` and with absolute
        detector ids as there, each with the line of the DEM as written that
        it is a repetition of.

        Returns:
            list[tuple[tuple[int, ...], stim.DemInstruction]]: (line, error)
                pairs. A line is the path of instruction indices to it through
                the `repeat` blocks, so the repetitions of a line share it.
    '''
    out = []
    _walk(dem, 0, (), out)
    return out


def _walk(block, offset: int, path: tuple, out: list) -> int:
    for i, ins in enumerate(block):
        if isinstance(ins, stim.DemRepeatBlock):
            body = ins.body_copy()
            for _ in range(ins.repeat_count):
                offset = _walk(body, offset, path + (i,), out)
        elif ins.type == "shift_detectors":
            offset += ins.targets_copy()[0]
        elif ins.type == "error":
            if offset:
                ins = stim.DemInstruction("error", ins.args_copy(), [
                    stim.target_relative_detector_id(t.val + offset)
                    if t.is_relative_detector_id() else t
                    for t in ins.targets_copy()])
            out.append((path + (i,), ins))
    return offset


def fingerprint(errors: list[stim.DemInstruction]) -> str:
    '''Hash of the errors' targets (detectors, observables, separators), in order.'''
    h = hashlib.sha256()
    for e in errors:
        h.update(" ".join(str(t) for t in e.targets_copy()).encode())
        h.update(b"\n")
    return h.hexdigest()


# ---- Classifying ------------------------------------------------------------

def classify_dem_errors(circuit: stim.Circuit, layout, known: dict[str, str] | None = None,
                        processes: int | None = None, check_repeats: bool = True):
    '''
        The class of every error in the circuit's DEM, as the predecoder
        builder classifies them (`ArqadeBuilder._parse_dem_edges`).

        Parameters:
            circuit (stim.Circuit): the circuit the predecoder is built from
            layout (CircuitLayout): the layout it is built against
            known (dict[str, str] | None): classes already computed, keyed by
                error line with absolute detector ids (e.g. the builder's
                `edge_to_class`: the classifier reads every line it is given
                as absolute, so its results hold for that line wherever it
                appears)
            processes (int | None): worker processes (default: every CPU)
            check_repeats (bool): also classify the last repetition of each
                repeated line, and raise `DemClassesError` if any disagrees
                with the first

        Returns:
            tuple[list[stim.DemInstruction], list[str]]: the errors, in the
                order of `dem.flattened()`, and the class of each
    '''
    errors = dem_errors(circuit.detector_error_model())
    first, last = {}, {}
    for line, e in errors:
        text = str(e)
        first.setdefault(line, text)
        if len(line) > 1:
            last[line] = text

    wanted = set(first.values())
    if check_repeats:
        wanted |= set(last.values())
    known = known or {}
    classes = {text: known[text] for text in wanted if text in known}
    classes.update(_classify(circuit, layout, sorted(wanted.difference(classes)), processes))

    if check_repeats:
        differ = [(first[line], classes[first[line]], last[line], classes[last[line]])
                  for line in last if classes[first[line]] != classes[last[line]]]
        if differ:
            a, ca, b, cb = differ[0]
            raise DemClassesError(
                f"{len(differ)} repeated DEM error(s) change class between the first and the "
                f"last repetition, e.g. {a} ({ca}) and {b} ({cb}); classes cannot be copied "
                f"across repetitions for this circuit")

    return [e for _, e in errors], [classes[first[line]] for line, _ in errors]


def _classify(circuit, layout, edges: list[str], processes: int | None) -> dict[str, str]:
    from arqade.arqade_builder import ArqadeBuilder
    if not edges:
        return {}
    n = max(1, min(processes or cpu_count() or 1, len(edges) // 64))
    if n == 1:
        return ArqadeBuilder._parse_dem_edges(circuit, edges, layout)[1]
    chunks = [edges[i::n] for i in range(n)]
    with Pool(n) as pool:
        results = pool.starmap(ArqadeBuilder._parse_dem_edges,
                               [(circuit, chunk, layout) for chunk in chunks])
    out = {}
    for _, edge_map in results:
        out.update(edge_map)
    return out


# ---- The file ---------------------------------------------------------------

def save_dem_error_classes(path, errors: list[stim.DemInstruction], classes: list[str]):
    '''Writes `classify_dem_errors`'s result to `path` (a file or a build directory).'''
    path = _file(path)
    if len(errors) != len(classes):
        raise ValueError(f"{len(errors)} errors but {len(classes)} classes")
    present = set(classes)
    table = [c for c in _KNOWN_CLASSES if c in present] + sorted(present - set(_KNOWN_CLASSES))
    if len(table) > len(_CODES):
        raise DemClassesError(f"too many error classes to store ({len(table)})")
    code = {c: _CODES[i] for i, c in enumerate(table)}
    data = {
        "format": FORMAT,
        "about": "Class of each error of the circuit's detector error model, in the order of "
                 "dem.flattened(): one character per error, indexing 'classes'.",
        "classes": table,
        "num_errors": len(classes),
        "targets_sha256": fingerprint(errors),
        "errors": "".join(code[c] for c in classes),
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(path)


def load_dem_error_classes(path, dem: stim.DetectorErrorModel | None = None):
    '''
        Reads a build's error classes.

        Parameters:
            path: the file, or the build directory holding it
            dem (stim.DetectorErrorModel | None): the DEM to pair them with;
                if given, the errors are returned too, after checking that the
                file was made for this DEM

        Returns:
            list[str] | list[tuple[stim.DemInstruction, str]]: the class of
                each error in `dem.flattened()` order, or, with `dem`, each
                error (absolute detector ids, as in `dem.flattened()`) paired
                with its class
    '''
    path = _file(path)
    if not path.exists():
        raise DemClassesError(f"{path} not found; rebuild the predecoder "
                              f"(arqade-build-predecoder) to write it")
    data = json.loads(path.read_text())
    if data.get("format") != FORMAT:
        raise DemClassesError(f"{path}: unknown format {data.get('format')!r} "
                              f"(this version reads format {FORMAT})")
    decode = {_CODES[i]: c for i, c in enumerate(data["classes"])}
    classes = [decode[ch] for ch in data["errors"]]
    if dem is None:
        return classes

    errors = [e for _, e in dem_errors(dem)]
    if len(errors) != data["num_errors"] or fingerprint(errors) != data["targets_sha256"]:
        raise DemClassesError(
            f"{path} was made for another detector error model ({data['num_errors']} errors; "
            f"this one has {len(errors)}{'' if len(errors) != data['num_errors'] else ', but different ones'}). "
            f"Use the DEM of the build's stored circuit, or rebuild the predecoder")
    return list(zip(errors, classes))


def _file(path) -> Path:
    path = Path(path)
    return path / DEM_CLASSES_FILE if path.is_dir() else path
