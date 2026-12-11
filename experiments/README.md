# experiments

The scripts behind Arqade's evaluation. Each directory holds one experiment's script and,
for most, an example argument file (`sim_args.json`).

Running them needs the `experiments` extra (`pip install -e ".[experiments]" -e relay/`);
GPU runs also need the `gpu` extra. Every registered code instance already has a build in
`arqade/codes/`; build others with `arqade-build-predecoder` (see the top-level
[README](../README.md)).

**Contents**

- [1. Overview](#1-overview)
- [2. Common structure](#2-common-structure)
  - [2.1 Running experiments](#21-running-experiments)
- [3. Experiments](#3-experiments)
  - [3.1 logical_error_rate](#31-logical_error_rate)
  - [3.2 remove_stages](#32-remove_stages)
  - [3.3 osd_reduction](#33-osd_reduction)
  - [3.4 bp_hierarchical_decoding](#34-bp_hierarchical_decoding)
  - [3.5 relay_reduction](#35-relay_reduction)
  - [3.6 decoder_latency](#36-decoder_latency)
  - [3.7 gpu_profiling](#37-gpu_profiling)
  - [3.8 graph_coloring](#38-graph_coloring)
  - [3.9 error_lengths](#39-error_lengths)
  - [3.10 error_frequencies](#310-error_frequencies)
- [4. Tests](#4-tests)

## 1. Overview

| Experiment | What it measures | Paper result |
|---|---|---|
| [`logical_error_rate`](#31-logical_error_rate) | LER and coverage of predecoder + decoder vs decoder alone; paired comparisons on the same shots | Fig. 8, Fig. 9 (vs Pinball), Table III |
| [`remove_stages`](#32-remove_stages) | LER and coverage as pipeline stages are removed from the tail | Fig. 11 |
| [`osd_reduction`](#33-osd_reduction) | How often BP-OSD still needs OSD once Arqade has resolved what it can | Fig. 10 (top) |
| [`relay_reduction`](#35-relay_reduction) | Extra Relay-BP legs saved by Arqade | Fig. 10 (bottom) |
| [`bp_hierarchical_decoding`](#34-bp_hierarchical_decoding) | BP-OSD on the complex shots, given the original or the predecoded syndrome | Supplementary |
| [`decoder_latency`](#36-decoder_latency) | Decoder latency per shot, and many patches sharing one decoder | Fig. 12 |
| [`graph_coloring`](#38-graph_coloring) | Pipeline depth, solver runtime and priority violations of the conflict-graph coloring | Table II |
| [`error_lengths`](#39-error_lengths) | Distribution of the longest error chain per shot | Fig. 3 |
| [`error_frequencies`](#310-error_frequencies) | Share of DEM errors and probability per primitive class | Table I |
| [`gpu_profiling`](#37-gpu_profiling) | Throughput of every predecoder/decoder/engine combination on CPU and GPU | [`arqade/gpu` README](../arqade/gpu/README.md#4-throughput-gains) |

## 2. Common structure

Most simulation scripts are built on [`arqade/sim`](../arqade/sim/README.md). They all take:

| Option | Meaning |
|---|---|
| `-c`, `-i` | Code name and `n,k,d` instances (validated against the code registry) |
| `-e` | Physical error rates |
| `-m` | Noise model: `si1000` (default), `uniform_depolarizing`, or one added by a plugin (see [Noise models](../arqade/README.md#4-noise-models)) |
| `-n` | Shots per (instance, error rate) point |
| `-o` | Output directory (default `stats/`) |
| `-s`, `--seed` | Simulation ID and base seed. Separate sim IDs get independent seeds and results files, which can be pooled |
| `-t` | Worker processes (default: one per CPU) |
| `-f` | A JSON argument file in place of the options above (see each `sim_args.json`) |
| `--no_resume`, `--checkpoint_interval` | By default, a point that already has results is skipped, and a point that was cut short resumes from its checkpoint |

Experiments with a GPU engine also take these options:

| Option | Meaning |
|---|---|
| `--engine cpu\|gpu` | Where to run |
| `--device` | The GPU to use |
| `--chunk_shots` | Shots per GPU batch |
| `--array_module` | `cupy`, or `numpy` for testing |
| `--cuda_graph_shots` | Shots per CUDA-graph replay; `0` turns the CUDA graph off |
| `--decoder_impl` | LER experiments only: `cpu` or `cudaq` decoders; `auto` (default) uses CUDA-Q QEC for BP-OSD and Relay-BP and CPU PyMatching for MWPM |
| `--bp_batch_size` | LER experiments only: shots CUDA-Q's BP decodes at once; lower it if a large code runs out of GPU memory |

The GPU engine runs only hardware Arqade (or no predecoder). Software Arqade and Pinball are
CPU only.

### 2.1 Running experiments

Run a script from its own directory:

```bash
cd experiments/logical_error_rate
python logical_error_rate.py -c bb_code -i 72,12,6 -e 1e-3 5e-4 1e-4 -n 1000000 -l2 bposd
python logical_error_rate.py -f sim_args.json         # the same options from a JSON file
```

Results go to `stats/`, which git ignores. Each results file is JSON and records the settings
it was produced under.

Every run checkpoints. A run that is interrupted (Ctrl-C, or SIGTERM, e.g. at a batch job's
time limit) saves its progress, and rerunning the same command resumes it. To spread a large
point over several processes or machines, give each run its own sim ID (`-s 0`, `-s 1`, ...)
and pool the results files afterwards; the top-level [README](../README.md#43-run-a-logical-error-rate-experiment)
shows how for the LER files.

## 3. Experiments

### 3.1 logical_error_rate
[`logical_error_rate.py`](logical_error_rate/logical_error_rate.py) measures the logical error
rate (LER) of a predecoder followed by a decoder. The predecoder is `-l1 Arqade|Pinball|None`
(hardware Arqade by default) and the decoder is `-l2 mwpm|bposd|relaybp5`. A shot the
predecoder resolves takes its prediction; every other shot goes to the decoder with its
original syndrome.

- **Engines:** CPU and GPU (`arqade.sim.ler`). On the GPU engine, `--decoder_impl auto` runs
  BP-OSD and Relay-BP through CUDA-Q QEC, and MWPM stays native PyMatching.
- **Results:** `stats/<code>/<decoder>/<predecoder>/<noise>/[[n,k,d]]/e=<p>/ler_<s>.json`.
  Each file has the L1/L2 shot and error counts, undetectable errors, and a `predecoder`
  block (weight histograms, phase timings, and, on the GPU engine, primitive fire counts).
  Detail arrays go under `predecoder_detail/`.

[`compare_logical_error_rate.py`](logical_error_rate/compare_logical_error_rate.py) compares
predecoder+decoder (setup A, `-l1 Arqade|Pinball`) with the decoder alone (setup B) on the
same shots. The decoder runs on every shot with detection events, so each shot's outcome is
known for both setups, and the LERs are compared from the paired counts, with a Bayesian
credible interval on their ratio. `--max_errors` stops a point early once both setups have
failed that many shots.

- **Engines:** CPU and GPU, as for `logical_error_rate` (Pinball: CPU only).
- **Results:** `stats/compare_ler/<code>/<decoder>/<predecoder>/<noise>/[[n,k,d]]/e=<p>/ler_comp_<s>.json`,
  with the paired statistics (`cells`, `ratio_ci`, ...) and `stopped_on`, next to the
  hierarchy's usual LER counts.

### 3.2 remove_stages
[`remove_stages.py`](remove_stages/remove_stages.py) measures how much each pipeline stage
contributes. It finds the LER and coverage of hardware Arqade with the last `-r` stages of its
pipeline removed, followed by `-l2 mwpm|bposd|relaybp5`. The trailing subset stages are
always kept. The script runs the same engines as `logical_error_rate`.

- **Results:** `stats/<code>/<decoder>/<noise>/[[n,k,d]]/e=<p>/r=<r>/ler_<s>.json`.

### 3.3 osd_reduction
[`osd_reduction.py`](osd_reduction/osd_reduction.py) measures how often BP-OSD still needs
OSD (BP fails to converge) once hardware Arqade has resolved the shots it can. BP-OSD decodes
every shot with detection events. Its iterations and convergence are recorded separately for
shots Arqade resolves ("trivial", including empty shots) and the rest ("complex"). The OSD
reduction is the share of OSD calls that the predecoder removes. BP gets 10× its usual
iteration budget, to give it the best chance to converge.

- **Engines:** CPU (stimbposd) and GPU (CUDA-Q QEC's BP-OSD), via `arqade.sim.bp_stats`.
  The two BPs differ slightly, so iteration counts can differ. Each results file records
  which implementation ran (`settings.decoder_impl`).
- **Results:** `stats/<code>/<noise>/[[n,k,d]]/e=<p>/results_<s>.json`.

### 3.4 bp_hierarchical_decoding
[`bp_hierarchical_decoding.py`](bp_hierarchical_decoding/bp_hierarchical_decoding.py)
measures how BP-OSD does on the complex shots in two settings:
- **unmodified:** BP-OSD decodes the shot's original syndrome;
- **modified:** BP-OSD decodes the residual syndrome Arqade leaves, and its prediction is
  combined with the observable flips of the primitives Arqade fired.

For each setting it records the LER, BP convergence, BP iteration distributions and OSD
reduction. BP-OSD also decodes the trivial shots, for comparison.

- **Engines:** CPU and GPU, as for `osd_reduction`, with the normal BP iteration budget.
- **Results:** `stats/<code>/<noise>/[[n,k,d]]/e=<p>/results_<s>.json`.

### 3.5 relay_reduction
[`relay_reduction.py`](relay_reduction/relay_reduction.py) is the Relay-BP counterpart of
`osd_reduction`. It counts the Relay-BP ensembles ("relay legs") run beyond the
`RELAY_STOP_NCONV` that every shot needs, split into trivial and complex shots. The relay
reduction is the share of those extra legs that the predecoder removes. It uses the `relay/`
fork of relay-bp, which reports iterations and legs.

- **Engines:** CPU only (`-l2 relaybp5`).
- **Results:** `stats/<code>/<decoder>/<noise>/[[n,k,d]]/e=<p>/results_<s>.json`.

### 3.6 decoder_latency
[`decoder_latency.py`](decoder_latency/decoder_latency.py) measures the distribution of the
decoder's latency per shot (`-l2 mwpm|bposd|relaybp5`), timed one shot at a time on the CPU.
The decoder is timed on every shot. A single run therefore gives the latency both without the
predecoder (all shots) and with it (only the shots `-l1` passes on), on the same syndromes.
The latencies are kept as sparse histograms with bin width `-b`. For the BP decoders the
script also records BP iterations, so that latency can be modelled from them.

- **Engines:** CPU only. Use one worker per physical core (e.g. `-t 128` on a 128-core
  node), so that hyperthreads sharing a core don't inflate the timings.
- **Results:** `stats/<code>/<decoder>/<predecoder>/<noise>/[[n,k,d]]/e=<p>/latency_<s>.json`.

### 3.7 gpu_profiling
[`profile_gpu_backend.py`](gpu_profiling/profile_gpu_backend.py) profiles the LER engines
(`arqade.sim.ler`) on one machine. It records how fast each component runs on the CPU and the
GPU, where a whole simulation's time goes, and how much of the CPU and GPU each keeps busy.
For each point it measures:

- sampling, on one core and over the worker pool;
- hardware Arqade:
  - the CPU predecoder, on one core and over the pool;
  - the batched predecoder on NumPy;
  - GPU Tier A and Tier B at several batch sizes (`--batch_sizes`), with host-to-device
    copies, predecoding and device-to-host copies timed apart;
- the global decoders on shots with detection events (`-d mwpm bposd relaybp5`): the CPU
  libraries on one core and over the pool, and CUDA-Q QEC's BP-OSD and Relay-BP on the GPU;
- whole simulations through the real engines: the CPU engine, and the GPU engine (Tier A
  and Tier B, with CPU or CUDA-Q decoders, with or without Arqade). Thin timers are wrapped
  around the GPU predecoder, the `"arqade"` decoder and the CUDA-Q decoders.

Every measurement records:
- each core's busy time;
- the CPU time of the main process and of the workers;
- the GPU's utilization (`nvidia-smi`).

Helper modules: [`resources.py`](gpu_profiling/resources.py). Rates are steady state, with
start-up reported separately. `-n` is the number of shots sampled per point
(default 262,144). The `--*_seconds` options set the time per measurement, so the shot
count does not need to grow with the code.

- **Engines:** both, on one GPU and the cores the process may use (one worker per core).
- **Results:** `stats/<code>/<noise>/[[n,k,d]]/e=<p>/profile_<s>.json`.
- **Report:** [`report/REPORT.md`](gpu_profiling/report/REPORT.md) summarizes a full
  profiling run (two instances of each of five code families, at p = 10⁻³ and 10⁻⁴, on an
  NVIDIA GB10): predecoder and decoder throughputs on the CPU and the GPU, each
  configuration's time split and bottleneck, and how busy the GPU, the main process and the
  workers each are. The throughput tables in the [`arqade/gpu` README](../arqade/gpu/README.md#4-throughput-gains)
  come from it.

### 3.8 graph_coloring
[`graph_coloring.py`](graph_coloring/graph_coloring.py) measures the conflict-graph coloring
that groups each primitive class into pipeline stages (`ArqadeBuilder.generate_pipeline_stages`).
Primitives are regenerated with the current builder, not loaded from a built predecoder.
`-x` selects the experiment:

| `-x` | Measures |
|---|---|
| `coloring` | Per class: the clique lower bound, the SMT coloring (colors, runtime, retries, greedy fallback), the final color count, and a comparison with the best greedy heuristic |
| `lower_bound` | SMT runtime and colors without the clique lower bound (`unbounded`, or `climb` from a fixed start) |
| `symmetry` | SMT runtime and colors under each symmetry-breaking mode, against none |

- **Results:** `stats/<code>/<experiment>/[[n,k,d]].json`.

### 3.9 error_lengths
[`error_lengths.py`](error_lengths/error_lengths.py) samples errors from the DEM and records,
for each shot, the length of its longest chain of connected errors, measured in DEM edges.
A hook error is one edge, so its chain has length 1. The script reports the distribution of
that length. It is a standalone script, not built on `arqade/sim`.

- **Results:** `stats/<code>/<noise>/[[n,k,d]]/e=<p>.json` (percent of shots per length).
  The error-to-detector map is regenerated under `metadata/` on every run.

### 3.10 error_frequencies
Standalone scripts that break a DEM down by primitive class (subset, time-like, bulk
space-like, spacetime-like, hook-like). The code, instance and error rate are set in
each script's `main`.

- [`error_frequencies.py`](error_frequencies/error_frequencies.py) writes each class's
  number of DEM edges and its share of the total error probability to
  `stats/<code>/[[n,k,d]]/e=<p>/error_class_frequency.json`. It reads the class of every
  DEM error from the built instance's `dem_error_classes.json` (see `arqade/dem_classes.py`).
- [`dem_explanations.py`](error_frequencies/dem_explanations.py) prints stim's circuit-level
  explanation of each hook-like DEM error.

## 4. Tests

The tests in [`tests/`](../tests/README.md) run the experiments built on `arqade/sim`
(`logical_error_rate`, `remove_stages`, `osd_reduction`, `bp_hierarchical_decoding`,
`relay_reduction`, `decoder_latency`) on small instances. The standalone scripts have no tests.
