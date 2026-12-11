# arqade

The Arqade package. Given a code's syndrome measurement (SM) circuit, it builds a predecoder:
a set of *predecoding primitives* that together correct every length-1 error of the circuit's
detector error model (DEM). It then schedules those primitives into a minimum-depth hardware
pipeline and writes the result to disk. The package also contains the predecoders themselves,
the codes, the simulation infrastructure, and the GPU and RTL back ends.

| Path | Contents |
|---|---|
| [`build_predecoder.py`](build_predecoder.py) | `build_predecoder()` and the `arqade-build-predecoder` command |
| [`arqade_builder.py`](arqade_builder.py) | `ArqadeBuilder`: primitive generation, pruning, classification, pipeline scheduling, window masks |
| [`circuit_layout.py`](circuit_layout.py) | `CircuitLayout`: where each detector sits in the syndrome buffer, and which qubits hold data |
| [`dem_classes.py`](dem_classes.py) | The class of every DEM error, stored with each build |
| [`build_files.py`](build_files.py) | Reading and writing a build's files |
| [`predecoders.py`](predecoders.py) | The predecoders: `Arqade` (software and hardware) and `Pinball` |
| [`noise_models.py`](noise_models.py) | The noise model registry: the built-in models, and how to add one |
| [`utils.py`](utils.py) | Graph coloring (SMT and greedy), clique search, and DEM helpers |
| [`codes/`](codes/README.md) | The supported codes, the code registry, and the built predecoders |
| [`sim/`](sim/README.md) | Simulation infrastructure shared by the experiments |
| [`gpu/`](gpu/README.md) | The batched GPU predecoder and its CUDA-Q QEC plugin |
| [`rtl/`](rtl/README.md) | SystemVerilog generation and testbench |

**Contents**

- [1. Building a predecoder](#1-building-a-predecoder)
  - [1.1 What the builder does](#11-what-the-builder-does)
  - [1.2 DEM error classes](#12-dem-error-classes)
- [2. Circuit layouts](#2-circuit-layouts)
- [3. Predecoders](#3-predecoders)
- [4. Noise models](#4-noise-models)
  - [4.1 Adding a noise model](#41-adding-a-noise-model)

## 1. Building a predecoder

From the command line:

```bash
cd arqade
arqade-build-predecoder -c bb_code -i 72,12,6 -m si1000 -p
```

| Option | Meaning |
|---|---|
| `-c` | Code name (see `--list-codes`) |
| `-i` | One or more `n,k,d` instances |
| `-m` | Noise model of the circuit the DEM is taken from: `si1000` (default), `uniform_depolarizing`, or one added by a plugin ([Noise models](#4-noise-models)) |
| `-p` | Also schedule the primitives into a pipeline (hardware Arqade). Without it, only the primitives are built |
| `--list-codes` | Print the supported codes and instances |

The command writes to `codes/<code>/[[n,k,d]]/` under the current directory, so running it
from `arqade/` updates the package's own builds. From Python, choose the folder:

```python
from arqade.build_predecoder import build_predecoder

build_predecoder("surface_code", [(9, 1, 3), (25, 1, 5)], "si1000",
                 pipeline=True, output_dir="out/surface_code/")
```

Every instance is checked against the code registry before anything is built, so a mistyped
`[[n,k,d]]` fails right away. Building runs on all CPU cores. Small codes take seconds. The
largest pipelines can take hours, almost all of it in the SMT solver.

### 1.1 What the builder does

`ArqadeBuilder` (in [`arqade_builder.py`](arqade_builder.py)) works through these steps:

1. **Circuit and layout.** It takes the code's X-basis memory circuit and a `CircuitLayout`
   that places each detector it tracks at an (SM round, slot) in the syndrome buffer. Only the
   X-check detectors, which see the Z errors this circuit models, are tracked.
2. **One primitive per DEM error.** For each error in the circuit's DEM, the syndrome set S is
   the error's tracked detectors and the observable set O is the observables it flips. Errors
   whose detectors are all untracked get no primitive. Each primitive is rewritten in
   two-round window coordinates: `(0, slot)` is the previous round and `(1, slot)` the current
   round. A primitive fires when all of S is active; it then clears S and flips O.
3. **Pruning.** Two passes remove primitives:
   - Primitives that are identical up to a shift in rounds are merged. The same primitive
     then runs in every decode window, which removes roughly a factor of d.
   - *Composite* primitives are removed: those whose syndrome set is the disjoint union of
     smaller primitives' sets with the same net observable flips.
4. **Classification and priorities.** Each primitive gets a class (below), and classes run in
   order of how common their errors are. Within a class, a primitive whose syndrome set is a
   proper superset of another's gets higher priority, so the more specific primitive fires
   first. A subset primitive whose superset is in a class that runs later (or spans two rounds
   while it spans one) moves to the final `subset` class, so it always runs after its
   superset.
5. **Pipeline scheduling** (`-p`). For each class, the builder makes a *conflict graph*: one
   node per primitive, with an edge between primitives that share a syndrome. Coloring this
   graph assigns primitives to stages, so primitives in the same stage never conflict:
   - Z3 searches for a coloring with ω colors, where ω is the size of the largest clique (a
     lower bound on the stage count), under the within-class priority constraints and
     constraints from the 16 largest cliques.
   - If a search times out (10 minutes) or proves ω colors impossible, it retries with one
     more color, up to 10 times.
   - If every attempt fails, it falls back to the best of several greedy colorings.

   The stages of each class are concatenated in class order.
6. **Window masks** (`-p`). Some circuits repeat only every few SM rounds; for example, rounds
   may alternate between a schedule and its time reversal. For these circuits, the builder
   finds the period (up to 4 rounds) and records the windows in which each primitive matches
   a real error, so hardware Arqade enables it only there. Circuits that repeat every round
   get period 1, and every primitive runs in every window.

Then it writes the four build files described in
[`codes/README.md`](codes/README.md#2-build-folder-contents).

### 1.2 DEM error classes

Each DEM error is classified by explaining it in terms of circuit faults (Stim's
`explain_detector_error_model_errors`) and looking at the qubit the fault hits:

| Class | Errors it covers | Rule | Order |
|---|---|---|---|
| `time_like` | Measurement errors on check qubits | Every syndrome is the same stabilizer (same slot), in different rounds | 1st |
| `bulk_space_like` | Errors on one data qubit, seen within one round | A single data qubit is flipped and every syndrome is in the same round | 2nd |
| `spacetime_like` | Errors on one data qubit, seen across rounds | A single data qubit is flipped and the syndromes span rounds | 3rd |
| `hook_like` | Check-qubit errors that spread to several data qubits | A single non-data qubit is flipped | 4th |
| `subset` | Primitives that must run after a superset in a later class | Assigned during prioritization, not from the circuit | 5th |
| `untracked` | Errors the predecoder never sees | None of their detectors is tracked, e.g. errors only the other basis's checks detect | no primitive |

The order follows how common each class's errors are under SI1000 noise: time-like errors are
the most likely and hook-like errors the least.

Every build stores the class of every DEM error in `dem_error_classes.json`, in the order of
`dem.flattened()`, together with a hash of the errors, so a file is never paired with the
wrong DEM. Read it with:

```python
from arqade.dem_classes import load_dem_error_classes

pairs = load_dem_error_classes(build_dir, dem)   # [(stim.DemInstruction, class), ...]
```

The `error_frequencies` experiment uses it to break a DEM down by class.

## 2. Circuit layouts

A predecoder works on a syndrome buffer of shape (SM rounds, slots), one slot per
stabilizer. `CircuitLayout` ([`circuit_layout.py`](circuit_layout.py)) maps a Stim circuit's
detectors onto that buffer. It derives everything from what the circuit does (which qubits
are measured when, and which errors each detector sees), not from detector coordinates or
declaration order, which differ between circuit authors.

It is built in one of three ways:

| Constructor | Use it when |
|---|---|
| `CircuitLayout.regular(circuit, syndromes_per_round, data_qubit_ids)` | The circuit declares the same number of detectors every round, in the same stabilizer order. Detector i goes to round i // N, slot i % N. Most generated circuits do this |
| `CircuitLayout(circuit, data_qubit_ids)` | The order is irregular. Each detector goes in the round of its newest measurement, and in the slot of its stabilizer (basis plus data-qubit support), found from its detecting region |
| `CircuitLayout.placed(circuit, stabilizers, placement, data_qubit_ids)` | Rounds cannot be told apart by timing, e.g. different checks measured in different ticks. The caller gives each detector's (round, slot) |

`data_qubit_ids` may be a list, or a dictionary keyed by tick for circuits that move data
between qubit IDs with swapping gates.

What a layout provides:

| Query | Returns |
|---|---|
| `locate(det)` | The (round, slot) of a detector, or None if it is not tracked |
| `detector(det)` | A `DetectorInfo`: id, basis (the Pauli type of its check), data-qubit support, tick, round and slot |
| `detectors(basis=, round=, tracked=)`, `detectors_in_round(r)` | Detectors matching filters, or one round's detectors in slot order |
| `num_rounds`, `num_slots`, `rounds()` | The buffer's shape |
| `data_qubits(tick)`, `is_data_qubit(q, tick)`, `ancilla_qubits()` | Which qubits hold data, tick by tick |
| `num_observables`, `observable_qubits(i)` | The qubits whose measurements make up each observable |
| `to_syndrome_buffer(detection_events)` | One shot's detection events as a (rounds, slots) buffer |
| `with_detectors(ids)`, `with_bases(bases)` | A copy that tracks only the given detectors or bases |
| `to_dict()`, `from_dict(circuit, data)` | Serialization; every build saves its layout in `code.json` |

The simulations ([`arqade/sim/syndromes.py`](sim/syndromes.py)), the GPU predecoder and the
RTL generator all place detectors with the layout saved in the build. A predecoder therefore
always sees the syndromes exactly as it was built against them.

## 3. Predecoders

[`predecoders.py`](predecoders.py) holds the predecoders. Each takes one shot's syndrome
rounds and returns the observable flips it predicts and whether the shot is *complex* (some
syndrome is left, so it must go to the main decoder):

```python
from arqade.build_files import load_code, load_pipeline, load_window_masks
from arqade.predecoders import Arqade

build = "arqade/codes/surface_code/[[25,1,5]]"
code = load_code(build)
predecoder = Arqade(distance=5, syndrome_rounds=6,      # d + 1 rounds per shot
                    num_syndromes=code["num_syndromes"],
                    num_data_qubits=code["num_qubits"],
                    observables=code["observables"],
                    hardware=True, primitives=load_pipeline(build),
                    window_masks=load_window_masks(build))

observable_flips, is_complex = predecoder.decode_batch(syndrome_rounds)  # (rounds, syndromes)
```

| Predecoder | What it is |
|---|---|
| `Arqade(hardware=True)` | **Hardware Arqade**, the pipeline as the hardware runs it. Each decode window passes through the stages in order. Primitives in a stage are applied together (numba-compiled), window masks are honored, and the trailing subset stages run once more on the last round. This is the predecoder the experiments, the GPU code and the RTL implement |
| `Arqade(hardware=False)` | **Software Arqade**: the primitives applied one at a time, by class and priority, with no pipeline. Useful for studying the primitives independently of scheduling |
| `Pinball` | The hand-designed surface code predecoder from Pinball (Knapen et al., HPCA 2026), for comparison. Surface code only |

`Arqade(..., debug=True)` records which primitives fired in the last `decode_batch` call
(`get_last_fired_primitives()`). The experiments use this to write a report for each shot
the predecoder gets wrong when `DEBUG_PREDECODER` is set.

[`arqade/sim/instance.py`](sim/instance.py) builds all of these from a build folder in one
call (`CodeInstance.load(code, instance).load_predecoder("Arqade")`). The batched GPU
version of hardware Arqade is in [`arqade/gpu`](gpu/README.md).

## 4. Noise models

| Name (`-m`) | Model |
|---|---|
| `si1000` | Superconducting-inspired SI1000 noise ([Gidney et al.](https://arxiv.org/abs/2108.10457)): single- and two-qubit gate, measurement, reset and idling errors, all scaled from the base error rate p. The default, and the model used in the paper |
| `uniform_depolarizing` | Depolarizing noise of strength p after every operation, including idling |

At build time, the noise model determines which error mechanisms the DEM contains, and so
which primitives exist. In simulations, each build's stored circuit has its noise replaced by
the requested model at each error rate ([`arqade/sim/noise.py`](sim/noise.py)).

### 4.1 Adding a noise model

A noise model is any object with a `noisy_circuit(circuit)` method that returns the circuit
with noise added, such as a subclass of qLDPC's `NoiseModel`. Register a factory that takes
the error rate p, and the name becomes available to `-m` in the builder and every experiment.
From another package, declare an entry point:

```toml
# your project's pyproject.toml
[project.entry-points."arqade.noise_models"]
my_noise = "mypkg.noise:MyNoiseModel"     # called as MyNoiseModel(p)
```

Or register it in Python:

```python
from arqade.noise_models import register

register("my_noise", MyNoiseModel)
```

To use a `register` call from the command line without packaging anything, put it in a module
and name that module in the `ARQADE_NOISE_PLUGINS` environment variable (a path-separated list
of modules to import).
