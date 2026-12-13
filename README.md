# Arqade

[![arXiv](https://img.shields.io/badge/Paper-2512.09807-B31B1B?style=flat-square)](https://arxiv.org/abs/2605.03180)

Arqade automatically builds hardware **predecoders** for arbitrary qLDPC codes.

A predecoder is a small, fast first decoding stage. It corrects common, simple error
patterns (length-1 in the decoding graph) by itself and passes rare, complex ones to a full decoder such as BP-OSD
or Relay-BP. Until now, predecoders were designed by hand, and mainly for the surface code. Arqade
starts from any code's syndrome measurement circuit and automatically builds a predecoder from its
detector error model (DEM) using the following steps:

1. **Primitive generation.** One *predecoding primitive* per DEM error: a unit of logic
   that, when all of its syndromes are active, clears them and flips the logical
   observables the error flips. Together the primitives cover every length-1 error.
2. **Pruning.** Primitives that repeat across rounds, or that are combinations of smaller
   ones, are removed, leaving an irreducible set.
3. **Prioritization.** Primitives are grouped into classes (time-like, space-like,
   spacetime-like, hook-like), ordered by how common their errors are. Moreover, primitives whose syndromes are a subset of another primitive are always fired later, ensuring more specific primitives are always used first.
4. **Pipeline scheduling.** Primitives that share a syndrome conflict. Arqade constructs a
   conflict graph capturing these conflicts and uses an SMT solver to pack non-conflicting primitives into as few
   pipeline stages as possible.
5. **Hardware.** The pipeline is emitted as synthesizable SystemVerilog for an FPGA or a
   cryogenic ASIC.

This repository holds the framework, the predecoders it built for eight code families, CPU
and GPU simulators, an RTL generator, a browser-based viewer, and every experiment in the
paper.

**Contents**

- [1. Results](#1-results)
  - [1.1 Faster simulations](#11-faster-simulations)
- [2. Installation](#2-installation)
- [3. Repository layout](#3-repository-layout)
- [4. Quick start](#4-quick-start)
  - [4.1 Build a predecoder](#41-build-a-predecoder)
  - [4.2 View a predecoder](#42-view-a-predecoder)
  - [4.3 Run a logical error rate experiment](#43-run-a-logical-error-rate-experiment)
- [5. Using Arqade from another project](#5-using-arqade-from-another-project)
- [6. Adding a new code](#6-adding-a-new-code)
- [7. Tests](#7-tests)
- [8. Citing this work]()

## 1. Results

The paper evaluates **70 code instances across eight code families**: the surface, color, bivariate
bicycle (BB), generalized bicycle (GB), random Quantum Tanner (RQT), directional, directional tile, and vine codes. See
[`arqade/codes/`](arqade/codes/README.md) for the full list.

The paper's headline results, under SI1000 circuit-level noise:

| | |
|---|---|
| **Coverage** | Arqade fully decodes up to **99.98%** of shots on its own, and at least 95% for every code at p = 10⁻⁴ |
| **Decoder invocations** | Reduced by up to **4,090×** (surface), **750×** (color) and **232×** (BB) at p = 10⁻⁴ |
| **Accuracy** | Logical error rate on par with the decoder alone (MWPM, BP-OSD or Relay-BP) |
| **Expensive post-processing** | Up to **81%** fewer OSD calls in BP-OSD, and up to **60%** fewer extra Relay-BP legs |
| **Decoder sharing** | One Relay-BP decoder serves up to **22.5×** more logical patches before its backlog grows ([[144,12,12]] BB code, p = 10⁻⁴) |
| **FPGA** | Under 1% of a ZCU102's LUTs and registers per instance: about **900 BB-code logical qubits** per FPGA |
| **Cryogenic ASIC** | At most 0.35 mW at 100 ns latency (35 µW at 1 µs) in 22 nm FDSOI: **~41,000–400,000 BB-code logical qubits** in a 1.5 W budget at 4 K |
| **Stage removal** | Removing tail pipeline stages saves up to 32% area and 39% power, for at most 4.7% coverage and no change in logical error rate |

### 1.1 Faster simulations

Because Arqade resolves most shots before they reach the decoder, Arqade + decoder
simulations run much faster than decoder-only simulations with BP decoders. Shots per second
at p = 10⁻⁴ (from [`experiments/gpu_profiling`](experiments/gpu_profiling/report/REPORT.md),
on a 20-core CPU and one NVIDIA GB10 GPU):

| Code | Decoder | CPU engine (20 cores) | GPU engine (1 GPU) |
|---|---|---|---|
| BB [[144,12,12]] | Relay-BP | 8.92k → 74.8k (**8.4×**) | 8.48k → 103k (**12×**) |
| BB [[144,12,12]] | BP-OSD | 10.6k → 67.8k (**6.4×**) | 4.24k → 50.6k (**12×**) |
| BB [[72,12,6]] | Relay-BP | 88.0k → 438k (**5.0×**) | 76.7k → 649k (**8.5×**) |
| GB [[128,16,8]] | Relay-BP | 4.66k → 31.2k (**6.7×**) | 6.85k → 47.2k (**6.9×**) |
| Surface [[121,1,11]] | Relay-BP | 48.5k → 250k (**5.2×**) | 21.9k → 150k (**6.8×**) |

On its own, the GPU predecoder runs 21–263× faster than the CPU predecoder on one core, and
1.4–18× faster than on 20 cores. The GPU engine matches a 20-core CPU node while keeping only
1–3 cores busy. See [`arqade/gpu`](arqade/gpu/README.md#4-throughput-gains) for the full tables.

## 2. Installation

Arqade requires Python 3.11 or later.

```bash
git clone --recurse-submodules https://github.com/aknapen/arqade.git
cd arqade
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

This is enough to build predecoders and run them from Python. For running experiments, add the
`experiments` extra (PyMatching, stimbposd) and the RelayBP fork in `relay/`:

```bash
pip install -e ".[experiments]" -e relay/
```

The RelayBP fork is written in Rust and compiled during installation, so it needs a Rust
toolchain (`cargo`). Install one with [rustup](https://rustup.rs) if `cargo --version` fails;
on a cluster, a `rust` module may provide it.

For the GPU engine (Linux, NVIDIA GPU, driver r580 or newer), also add the `gpu` extra,
which installs CUDA-Q QEC and CuPy (about 2.4 GB). For a CUDA 12 driver, install
`cudaq-qec-cu12` and `cupy-cuda12x` instead.

```bash
pip install -e ".[experiments,gpu]" -e relay/
```

If you cloned without `--recurse-submodules`, fetch RelayBP with
`git submodule update --init --recursive`. The `relay/` submodule is a fork of
[RelayBP](https://github.com/trmue/relay) that also reports the iteration and leg statistics
the experiments record.

## 3. Repository layout

```
arqade/                 the Python package
├── build_predecoder.py     build a predecoder (arqade-build-predecoder)
├── arqade_builder.py       primitive generation, pruning, classification, pipeline scheduling
├── circuit_layout.py       where each detector sits in the syndrome buffer
├── dem_classes.py          class of every DEM error, stored with each build
├── predecoders.py          Arqade (software and hardware) and Pinball
├── noise_models.py         extra noise models
├── codes/                  supported codes, the code registry, and every built predecoder
├── sim/                    simulation infrastructure shared by the experiments
├── gpu/                    batched GPU predecoder and CUDA-Q QEC plugin
└── rtl/                    SystemVerilog generator and testbench (arqade-gen-rtl)
docs/viz/               browser-based predecoder viewer
experiments/            every experiment in the paper
tests/                  pytest suite
relay/                  RelayBP fork (git submodule)
```

Each folder has its own README:

| README | Covers |
|---|---|
| [`arqade/`](arqade/README.md) | The predecoder builder, DEM error classes, circuit layouts, predecoders, noise models |
| [`arqade/codes/`](arqade/codes/README.md) | Supported codes and instances, build files, adding a code |
| [`arqade/sim/`](arqade/sim/README.md) | Simulation infrastructure: engines, sampling, checkpointing, output layout |
| [`arqade/gpu/`](arqade/gpu/README.md) | GPU predecoder, shot batching, CPU/GPU split, throughput |
| [`arqade/rtl/`](arqade/rtl/README.md) | RTL generation and the testbench |
| [`docs/viz/`](docs/viz/README.md) | Launching and using the viewer |
| [`experiments/`](experiments/README.md) | Every experiment, what it measures, and its outputs |
| [`tests/`](tests/README.md) | The test suite |

## 4. Quick start

### 4.1 Build a predecoder

Every supported instance already has a build in `arqade/codes/<code>/[[n,k,d]]/`. To build
one yourself:

```bash
arqade-build-predecoder --list-codes                     # supported codes and instances
cd arqade
arqade-build-predecoder -c surface_code -i 169,1,13 -p  # -p also builds the pipeline
```

This writes `circuit.stim`, `code.json`, `primitives.json` and `dem_error_classes.json` to
`codes/surface_code/[[169,1,13]]/` under the current directory. See
[`arqade/README.md`](arqade/README.md) for what each step does.

### 4.2 View a predecoder

Open **<https://aknapen.github.io/arqade/viz/>** to browse every build in the repository. You
can also open `docs/viz/index.html` locally and drag in a build folder. For builds on a
remote machine, run `python docs/viz/serve.py` there and forward its port. The viewer draws
the pipeline at three levels: stage registers, primitives, and the gates of each stage. See
[`docs/viz/README.md`](docs/viz/README.md).

### 4.3 Run a logical error rate experiment

On the CPU (one worker per core):

```bash
cd experiments/logical_error_rate
python logical_error_rate.py -c bb_code -i 72,12,6 -e 1e-3 5e-4 1e-4 -n 1000000 \
    -l1 Arqade -l2 bposd
```

On a GPU, where the predecoder and BP-OSD run on the GPU and sampling stays on the CPU:

```bash
python logical_error_rate.py -c bb_code -i 72,12,6 -e 1e-3 5e-4 1e-4 -n 10000000 \
    -l1 Arqade -l2 bposd --engine gpu
```

`-l2` picks the decoder (`mwpm`, `bposd` or `relaybp5`), and `-l1 None` runs the
decoder-only baseline. Results go to
`stats/bb_code/bposd/Arqade/si1000/[[72,12,6]]/e=<p>/ler_<sim_id>.json`, with shot counts,
logical errors and coverage. Runs checkpoint and resume. Runs with different `-s` sim IDs use
independent seeds and write separate files, so you can split a point over several processes
or machines and pool the files afterwards:

```python
import json
from pathlib import Path

def pooled_ler(point_dir):
    '''Logical error rate and coverage of one point, over all its sim IDs.'''
    runs = [json.loads(f.read_text()) for f in Path(point_dir).glob("ler_*.json")]
    shots = sum(r["num_shots"] for r in runs)
    errors = sum(r["num_l1_errors"] + r["num_l2_errors"] for r in runs)
    resolved = sum(r["num_l1_shots"] for r in runs)  # shots Arqade resolved by itself
    return errors / shots, resolved / shots

print(pooled_ler("stats/bb_code/bposd/Arqade/si1000/[[72,12,6]]/e=0.0010"))
print(pooled_ler("stats/bb_code/bposd/None/si1000/[[72,12,6]]/e=0.0010"))  # with -l1 None
```

See [`experiments/README.md`](experiments/README.md) for every option and experiment.

## 5. Using Arqade from another project

Arqade is an installable package, so another project can depend on a checkout of it:

```bash
pip install -e /path/to/arqade
```

Load a built predecoder and run it on sampled shots:

```python
from arqade.sim.instance import CodeInstance
from arqade.sim.noise import apply_noise

inst = CodeInstance.load("bb_code", "72,12,6")
predecoder = inst.load_predecoder("Arqade")            # hardware Arqade, with the build's pipeline

circuit = apply_noise(inst.circuit, "si1000", 1e-3)
dets, obs = circuit.compile_detector_sampler().sample(1, separate_observables=True)
observable_flips, is_complex = predecoder.decode_batch(inst.layout.to_rounds(dets[0]))
# if is_complex, send the shot's original syndrome to your decoder
```

Arqade also plugs into CUDA-Q QEC as a decoder named `"arqade"`, which predecodes on the GPU
and forwards the complex shots to any other CUDA-Q QEC decoder (see
[`arqade/gpu`](arqade/gpu/README.md)).

## 6. Adding a new code

A code is a Python module with one function, `get_code_and_circuits(params, p, noise_model)`,
that returns the code and its noisy Stim syndrome measurement circuits, plus a `CodeSpec`
entry in the code registry. You can add it to `arqade/codes/` as a built-in, or register it
from your own package through the `arqade.codes` entry point group, without changing this
repository:

```toml
# your project's pyproject.toml
[project.entry-points."arqade.codes"]
my_code = "mypkg.arqade_codes:SPEC"
```

Once registered, the code is accepted by `arqade-build-predecoder -c my_code` and by every
experiment. Circuits whose detectors are not declared in a regular round-by-round order can
provide a `CircuitLayout` that places them. See [`arqade/codes/README.md`](arqade/codes/README.md)
for the full guide.

## 7. Tests

```bash
pytest tests/
```

GPU and RTL tests are skipped automatically when no GPU or HDL simulator is available. See
[`tests/README.md`](tests/README.md).


## 8. Citing this work

If you find this work useful in your own work, please cite our paper:

```bibtex
@misc{knapen2026mitigating,
  title={Mitigating Classical Resource Costs in Quantum Error Correction via Generalized qLDPC Predecoding},
  author={Alexander Knapen and Junyi Luo and Guanchen Tao and Yuxuan Wang and Tomas Bruno and Qirui Zhang and Dennis Sylvester and Mehdi Saligane and Gokul Subramanian Ravi},
  year={2026},
  eprint={2605.03180},
  archivePrefix={arXiv},
  primaryClass={quant-ph},
  url={https://arxiv.org/abs/2605.03180}
}
```