# arqade/codes

This directory contains the QEC codes Arqade currently supports as well as pre-built predecoders for each code instance. The logic to generate instances of each code can be in `arqade/codes/<code>/`, under which pre-built predecoders for each instance can be found in a dedicated `[[n,k,d]]/` folder.

The code registry ([`registry.py`](registry.py)) holds the record of supported codes and
instances. Every command-line tool reads it, and `-c` and `-i` accept only codes and instances listed there. The list of supported codes can also be obtained using the following command:

```bash
arqade-build-predecoder --list-codes
```

**Contents**

- [1. Supported codes](#1-supported-codes)
- [2. Build folder contents](#2-build-folder-contents)
- [3. Adding a code](#3-adding-a-code)
  - [3.1 Adding a built-in code](#31-adding-a-built-in-code)
  - [3.2 Adding a code from another project (plugin)](#32-adding-a-code-from-another-project-plugin)

## 1. Supported codes

| Code (`-c`) | Family | Instances | SM circuit | Default decoder | Pipeline depth |
|---|---|---|---|---|---|
| `surface_code` | Rotated surface code | Any odd d ≥ 3 (n = d², k = 1). Built: d = 3–11 | N-Z schedule ([Tomita & Svore](https://arxiv.org/abs/1404.3747)) | MWPM | 6–9 |
| `color_code` | Triangular 6.6.6 color code | Any odd d ≥ 3 (n = (3d²+1)/4, k = 1). Built: d = 3–15 | Off-the-hook circuit ([arXiv:2603.28852](https://arxiv.org/abs/2603.28852)) | BP-OSD | 8–28 |
| `bb_code` | Bivariate bicycle | [[72,12,6]], [[108,8,10]], [[144,12,12]] | IBM's circuit ([arXiv:2308.07915](https://arxiv.org/abs/2308.07915)) | BP-OSD | 19–23 |
| `gb_code` | Generalized bicycle | [[72,8,10]], [[90,8,10]], [[96,10,12]], [[128,16,8]] | Coloration circuit from [qLDPC](https://github.com/qLDPCOrg/qLDPC) | Relay-BP | 30–78 |
| `rqt_code` | Random Quantum Tanner codes ([arXiv:2601.17580](https://arxiv.org/abs/2601.17580)) | [[54,11,4]], [[108,18,4]], [[60,2,6]] | Coloration circuit from [qLDPC](https://github.com/qLDPCOrg/qLDPC) | BP-OSD | 11–30 |
| `directional_code` | Directional codes | 18 instances, [[32,6,4]] to [[384,18,8]] (words NEEEN, NNEENN, NNEEENN, NNEEEENN) | [Published circuits](https://zenodo.org/records/21242387); X-basis memory only | BP-OSD | 20–74 |
| `directional_tile_code` | Directional tile codes, square connectivity ([arXiv:2606.19482](https://arxiv.org/abs/2606.19482)) | 17 instances, [[24,4,3]] to [[323,14,15]] (words NNESENN, NNEESEENN, NNEESESEENN) | [Published circuits](https://zenodo.org/records/23400699) | BP-OSD | 18–164 |
| `directional_tile_code_hex` | Directional tile codes, hexagonal connectivity | [[52,10,3]], [[74,10,4]], [[104,10,5]], [[199,10,7]], [[295,10,9]] | [Published circuits](https://zenodo.org/records/23400699) | BP-OSD | 68–131 |
| `vine_code` | Vine codes | 8 instances, [[57,9,3]] to [[435,6,10]] (sequences 1S2W4S3, 1S2WW4S3, 1SENES3) | [Published circuits](https://zenodo.org/records/20746752); [[435,6,10]] and [[83,4,5]] are X-basis memory only | BP-OSD | 38–67 |

Every registered instance has a build with a pipeline in this folder; the surface and color code families accept any larger odd distance, which you'd have to build yourself. Surface and color code builds usually finish quite quickly.

The stored circuits are noiseless, and during simulation, you can specify a noise model to apply. Directional, directional tile, and vine code circuits move qubits between IDs with `SWAP`, `CXSWAP` or `ISWAP` gates. The shared helpers in [`stim_circuit_code.py`](stim_circuit_code.py) follow each qubit's role (data, check or
routing) tick by tick to ensure that DEM edge classification is correct. They also read the parity check matrices, logical operators and
detector placement from the circuit.

Predecoders are built for the X-basis memory experiment (the circuit whose X checks detect Z
errors), so an instance needs at least that circuit.

## 2. Build folder contents

`arqade-build-predecoder` writes four text files into `<code>/[[n,k,d]]/` (described in
[`arqade/build_files.py`](../build_files.py)):

| File | Contents |
|---|---|
| `circuit.stim` | The syndrome measurement circuit the predecoder was built from |
| `code.json` | Qubit and syndrome counts, the logical observables, the detector layout used to build the primitives, and a hash of `circuit.stim` to ensure the predecoder does not fall out of sync with the circuit |
| `primitives.json` | The predecoding primitives grouped by class, as well as their mapping to pipeline stages and their window masks |
| `dem_error_classes.json` | The class of every error in the circuit's DEM |

The simulations, the RTL generator, and the viewer all read these files.

## 3. Adding a code

You can add a new QEC code in one of two ways:
1. Add it to this package to make it a built-in
2. Register it from your own project without editing this repository. 

In either case, you must provide a Python module with an implementation for the below function:

```python
def get_code_and_circuits(params: tuple[int, int, int], p: float, noise_model: str):
    '''
        params:      (n, k, d) of the instance to build
        p:           physical error rate
        noise_model: the noise model given to `-m` at build time, e.g. "si1000"

        Returns (code, circuits), where circuits maps the Pauli error each
        circuit detects to a noisy stim.Circuit:
            {Pauli.Z: X-basis memory circuit, Pauli.X: Z-basis memory circuit}
        Only Pauli.Z is required.
    '''
```

To add the noise, call `arqade.noise_models.make_noise_model(noise_model, p)` and pass your
noiseless circuit to the result's `noisy_circuit`. Your code then works with every noise model,
including those added by plugins.

It may seem counter-intuitive that `circuits[Pauli.Z]` holds the X-basis memory circuit, but the dictionary is keyed on the logical observable's error basis sensitivity, not the memory basis.

The `code` object must implement the following attributes/interface:

- `num_qubits`: the number of data qubits;
- `get_logical_ops(Pauli.X)`: the logical observables, one row per observable, whose columns
  correspond to the code's data qubits;
- `num_checks_x`: the X checks measured per round.

A qLDPC `CSSCode` already provides all three. The registry entry must also specify how to find the data
qubits' IDs in the circuit, either through qLDPC's own circuit bookkeeping, a `code.data_qubit_ids`
attribute, or a custom function you implement.

**Detector layout.** By default Arqade assumes the circuit's detectors are declared one round
at a time, `num_checks_x` per round, in the same stabilizer order every round. If your circuit
does not follow that convention, give the code object a `circuit_layout(Pauli.Z)` method that
returns an [`arqade.circuit_layout.CircuitLayout`](../circuit_layout.py). A `CircuitLayout`
can automatically place each detector in its SM round and stabilizer slot by analyzing the circuit;
see the [`arqade/` README](../README.md#2-circuit-layouts).

### 3.1 Adding a built-in code

1. Create `arqade/codes/<name>/__init__.py` and `arqade/codes/<name>/<name>.py` with a
   `get_code_and_circuits` implementation.
2. Add a `CodeSpec` for it to `_BUILTIN_SPECS` in [`registry.py`](registry.py):

   ```python
   CodeSpec(
       name="my_code",
       display_name="My Code",
       module=_code_module("my_code"),
       instances=Enumerated.of((72, 12, 6), (144, 12, 12)),
       data_qubit_ids=DataQubitIDs.QLDPC_BOOKKEEPING,
       default_decoder="bposd",
   ),
   ```

   Use `DistanceFamily(min_d=3, nk_from_d=lambda d: (n, k))` instead of `Enumerated` for a
   code defined at every odd distance. Use `bases=MemoryBases.of(default="X")` if only the
   X-basis memory circuit exists.
3. Add `arqade.codes.<name>` to `packages` in `pyproject.toml` (and to `package-data` if
   the module loads data files).
4. Build it from the `arqade/` folder, so the build lands in `arqade/codes/<name>/`:

   ```bash
   cd arqade
   arqade-build-predecoder -c my_code -i 72,12,6 -p
   ```

### 3.2 Adding a code from another project (plugin)

Declare an entry point in the `arqade.codes` group that names a `CodeSpec`:

```toml
# your project's pyproject.toml
[project.entry-points."arqade.codes"]
my_toric_code = "mypkg.arqade_codes:SPEC"
```

```python
# mypkg/arqade_codes.py
from pathlib import Path
from arqade.codes.registry import CodeSpec, DistanceFamily

SPEC = CodeSpec(
    name="my_toric_code",                    # the -c token
    display_name="My Toric Code",            # how figures label it
    module="mypkg.circuits",                 # provides get_code_and_circuits
    instances=DistanceFamily(min_d=3, nk_from_d=lambda d: (d * d, 1)),
    data_qubit_ids=lambda code: list(range(code.num_qubits)),
    default_decoder="mwpm",
    # Keep builds out of Arqade's installed package
    predecoder_root=Path(__file__).resolve().parent / "predecoders",
)
```

Once your package is installed, the code behaves like a built-in. It appears in
`--list-codes` (marked with the package it came from), every `-c` option accepts it, and
its instances are validated the same way. The module named in `module` is imported only
when one of its instances is built.

Check a spec before relying on it:

```python
from arqade.codes import registry
registry.check_spec(SPEC)    # returns [] when the spec is sound, otherwise a list of problems
```

When packaging is inconvenient, two alternatives to entry points are available:

```python
registry.register(SPEC)                  # at runtime, in the current process
```

```bash
export ARQADE_CODE_PLUGINS=mypkg.arqade_codes   # modules to import, path-separated
```

Registering a name that already exists raises an error unless you pass `override=True` to `register()`.
