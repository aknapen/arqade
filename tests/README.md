# tests

Run the whole suite from the repository root:

```bash
pytest tests/
```

or a single file or test:

```bash
pytest tests/test_batched_predecoder.py
pytest tests/test_rtl.py -k one_subset_stage
```

**Requirements.** Most tests need only the base install plus the `experiments` extra and
RelayBP (`pip install -e ".[experiments]" -e relay/`). Some tests are skipped automatically
when what they need is missing:

| Marked as needing | Skipped unless |
|---|---|
| a GPU | CuPy, CUDA-Q QEC and an NVIDIA GPU are available (`gpu` extra) |
| CUDA-Q QEC | CUDA-Q QEC is installed (some of these run without a GPU) |
| a simulator | Verilator 5+ or Icarus Verilog is on PATH (RTL tests) |

Many tests load the builds in `arqade/codes/`, mostly `surface_code/[[9,1,3]]` and
`[[25,1,5]]`. The GPU tests also use `color_code/[[37,1,7]]`, `bb_code/[[72,12,6]]` and
`gb_code/[[128,16,8]]`. Tests marked "every built pipeline" run on every build on disk.

**Contents**

- [1. Codes and the registry](#1-codes-and-the-registry)
- [2. Building a predecoder](#2-building-a-predecoder)
- [3. Predecoders](#3-predecoders)
- [4. Simulation infrastructure and experiments](#4-simulation-infrastructure-and-experiments)
- [5. RTL](#5-rtl)

## 1. Codes and the registry

| File | What it checks |
|---|---|
| [`test_registry.py`](test_registry.py) | The code registry: every advertised instance can be built, built folders match registered instances, the surface and color code formulas reproduce every build, and bad requests (unknown codes, unsupported or malformed instances, missing builds) give actionable error messages |
| [`test_registry_plugins.py`](test_registry_plugins.py) | Registering codes from outside the package: at runtime, through entry points, and through `ARQADE_CODE_PLUGINS`; plugin builds stored outside the package; and `check_spec` catching broken specs |
| [`test_directional_code.py`](test_directional_code.py) | The directional codes' published circuits: the registry lists exactly the instances on disk, each circuit measures the `[[n,k]]` code its folder names, and each detector is placed with its check and SM round |
| [`test_directional_tile_code.py`](test_directional_tile_code.py) | The directional tile codes (square and hex): data qubits followed through swaps, detector placement surviving noise models that add ticks, routing qubits reset rather than measured, and `CircuitLayout.placed` |
| [`test_vine_code.py`](test_vine_code.py) | The vine codes: checks and logical operators read off the circuits, both bases agreeing, detector placement, X-basis-only instances, and the figure circuits repeated to d rounds |
| [`test_noise_models.py`](test_noise_models.py) | The noise model registry: the built-in models and aliases, models registered at runtime (used by `apply_noise` and the code modules alike), name clashes, and plugins loaded from `ARQADE_NOISE_PLUGINS` |

## 2. Building a predecoder

| File | What it checks |
|---|---|
| [`test_build_predecoder.py`](test_build_predecoder.py) | `build_predecoder` validates every instance before building any, builds the smallest surface code, accepts instances in any form, and the `-c/-i/--list-codes` options come from the registry |
| [`test_build_files.py`](test_build_files.py) | A build's files: layouts of every kind round-trip, a build is text only and loads as an instance, and a circuit or pipeline that doesn't belong to the build is refused |
| [`test_dem_classes.py`](test_dem_classes.py) | `dem_error_classes.json`: errors listed in `dem.flattened()` order, classes matching per-error classification, round trips, and refusal of a file made for another DEM |
| [`test_subset_stages.py`](test_subset_stages.py) | Counting a pipeline's trailing subset stages, refusing subset stages outside the tail, and removing stages while keeping the subset stages |
| [`test_window_masks.py`](test_window_masks.py) | Window masks: period 1 for circuits that repeat every round, period 2 for alternating schedules, each primitive enabled exactly where it matches a real error, and the same masks applied by the CPU and batched predecoders |

## 3. Predecoders

| File | What it checks |
|---|---|
| [`test_subset_pass.py`](test_subset_pass.py) | The final subset pass in `Arqade.decode_batch`, on tiny hand-built pipelines, in hardware and software mode |
| [`test_batched_predecoder.py`](test_batched_predecoder.py) | The batched predecoder matches the CPU `Arqade` bit for bit (predictions, complex flags, residuals, firings): NumPy on every built pipeline; CuPy Tier A and the CUDA graph (Tier B) on surface, color, BB and GB codes (GPU) |
| [`test_circuit_layouts.py`](test_circuit_layouts.py) | Predecoders built against a non-regular `CircuitLayout` (Stim's generated surface code circuits, which declare detectors of both bases, registered as a plugin from [`layout_code.py`](layout_code.py)): the saved layout, CPU/batched/GPU agreement, untracked detectors kept in residuals, and identical CPU and GPU engine counts |
| [`test_cudaq_decoder.py`](test_cudaq_decoder.py) | The `"arqade"` CUDA-Q QEC decoder: alone it matches the batched predecoder; complex shots go to the global decoder with their original syndrome; single-shot and batch decoding agree; CuPy matches NumPy |

## 4. Simulation infrastructure and experiments

| File | What it checks |
|---|---|
| [`test_sim_infra.py`](test_sim_infra.py) | `arqade.sim`: syndrome layouts, error counting (including undetectable logical errors), task splitting and seeding, progress summing and checkpoints, resuming after SIGTERM, loading each predecoder, batch vs shot-by-shot decoding, and the CLI |
| [`test_logical_error_rate_engines.py`](test_logical_error_rate_engines.py) | The CPU and GPU engines of `logical_error_rate` count exactly the same errors on the same seeded shots, with and without Arqade and the CUDA graph |
| [`test_remove_stages.py`](test_remove_stages.py) | Removing tail stages (CPU and batched predecoders agree), results stored under `r=<r>/`, coverage dropping as stages are removed, and engine agreement |
| [`test_bp_experiments.py`](test_bp_experiments.py) | `osd_reduction`, `bp_hierarchical_decoding` and `relay_reduction`: shot classification, histograms covering every shot, the 10× BP budget, CPU/GPU agreement, and Relay-BP legs counted correctly |
| [`test_decoder_latency.py`](test_decoder_latency.py) | `decoder_latency`: every shot timed once, with and without the predecoder, and BP iterations recorded |
| [`test_compare_ler.py`](test_compare_ler.py) | `compare_logical_error_rate`: the paired tally, each setup matching `logical_error_rate`, engine agreement, and early stopping with `--max_errors` |

## 5. RTL

[`test_rtl.py`](test_rtl.py) checks the generator in `arqade/rtl` and the module it writes.
The simulation tests run `arqade/rtl/tb/run.sh`, which compares 301 blocks of golden vectors
from `Arqade(hardware=True)` with the RTL's `corrections_out` and `complex_out`. There is one
case per structure the RTL handles differently:

| Case | Build | Covers |
|---|---|---|
| `no_subset_stages` | `bb_code/[[72,12,6]]` | No final pass: the last round ends the block |
| `one_subset_stage` | `surface_code/[[25,1,5]]` | A final pass through one subset stage |
| `many_subset_stages` | `color_code/[[19,1,5]]` | A final pass through several subset stages |
| `masks` | `directional_code/[[72,4,6]]` | Window masks (period 2), no final pass |
| `masks_subset_final_class_0` | `directional_tile_code/[[24,4,3]]` | Masks, with the final pass in window class 0 |
| `masks_subset_final_class_1` | `directional_tile_code/[[40,4,4]]` | Masks, with the final pass in window class 1 |
| `removed_stages` | `color_code/[[19,1,5]]`, 3 removed | `--remove_stages` keeps the subset stages |
| `masks_subset_removed_stages` | `directional_tile_code/[[40,4,4]]`, 5 removed | Masks looked up by primitive after removing stages |

Without a simulator, it still checks that each case's build has the structure it is meant to
cover, that the generator accepts every built pipeline, and that it refuses invalid
pipelines.
