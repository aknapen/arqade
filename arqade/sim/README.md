# arqade/sim

The simulation infrastructure behind the scripts in [`experiments/`](../../experiments/README.md).
It samples noisy shots from the
code's circuit, runs a predecoder (level 1) and a decoder (level 2) on them, and records what
each level resolved and got wrong. Experiments utilize a shared infrastructure for:
- loading built code instances;
- applying a noise model and sampling shots;
- building predecoders and decoders;
- measuring statistics;
- the CPU and GPU engines;
- common argument parsing, task splitting, checkpointing and the output layout.

The experiments are then lightweight scripts on top of this package. For example,
[`logical_error_rate.py`](../../experiments/logical_error_rate/logical_error_rate.py) adds its
own options to the shared parser and hands the result to the LER engine:

```python
from arqade.sim.cli import make_parser, parse_config
from arqade.sim.ler import ENGINE_OPTION_KEYS, add_engine_arguments, run_ler

parser = make_parser(default_output_dir="stats/")      # -c, -i, -e, -m, -n, -o, -t, ...
parser.add_argument("-l1", "--predecoder", default="Arqade")
parser.add_argument("-l2", "--decoder", default="mwpm")
parser.add_argument("-hw", "--hardware", action="store_true", default=True)
add_engine_arguments(parser)                            # --engine, --chunk_shots, ...
config = parse_config(parser, option_keys=("predecoder", "hardware", "decoder"),
                      optional_keys=ENGINE_OPTION_KEYS)

options = config.options
run_ler(config, (options["decoder"], options["predecoder"], config.noise_model))
```

Importing the package does not import the optional decoder libraries (PyMatching, stimbposd,
relay-bp), CuPy or CUDA-Q QEC. Each is imported only by the function that uses it.

**Contents**

- [1. Predecoders, decoders and noise models](#1-predecoders-decoders-and-noise-models)
- [2. How a run works](#2-how-a-run-works)
- [3. Modules](#3-modules)
- [4. Output layout](#4-output-layout)
- [5. Important Notes](#5-important-notes)

## 1. Predecoders, decoders and noise models

| Kind | Available | Where |
|---|---|---|
| Predecoders (`-l1`) | `Arqade` (hardware or software), `Pinball` (surface code only), `None` | [`instance.py`](instance.py) |
| Decoders (`-l2`) | `mwpm` (PyMatching), `bposd` (stimbposd, or CUDA-Q QEC on the GPU), `relaybp5` (Relay-BP with 5 legs; relay-bp, or CUDA-Q QEC on the GPU) | [`decoders.py`](decoders.py) |
| Noise models (`-m`) | `si1000`, `uniform_depolarizing`, and any added by a plugin | [`arqade/noise_models.py`](../noise_models.py) |

BP-OSD's iteration limit models a d µs budget at 20 ns per BP iteration
([`constants.py`](constants.py)). Relay-BP uses its default parameters.

## 2. How a run works

1. `cli.parse_config` reads the command line or a JSON argument file (`-f`) into a `SimConfig`.
2. `points.points` yields every unfinished (code instance, error rate) point. Each point
   comes with its noisy circuit, its seeded tasks, its checkpoint and its results path. A
   point whose results already exist, and were made under the same settings, is skipped
   (unless `--no_resume` is specified).
3. An engine runs the point's tasks:
   - the **CPU engine** uses `runner.run_tasks`: a pool of CPU worker processes, each sampling,
     predecoding and decoding its tasks shot by shot;
   - the **GPU engine** uses `runner.run_batches` with `runner.overlap_batches`. CPU workers
     sample the next batch while the main process predecodes (and decodes) the current one
     on the GPU.

   Either way, detectors reach the predecoder through the code instance's `SyndromeLayout`, and
   the decoder sees all of them.
4. Each task returns additive statistics (counts, sums, histograms). `checkpoint.Progress`
   sums them and saves them periodically, and also on SIGTERM, e.g. at a SLURM time limit
   when the run was launched with `srun`. Rerunning the same command resumes the point.
5. `Point.finish` writes the results JSON, which records the settings it was produced under.

Both engines sample each task the same way from the same seeds, and the batched predecoder
is bit-exact with the CPU one. So for deterministic decoders the two engines count exactly
the same errors on the same shots.

## 3. Modules

| Module | Contents |
|---|---|
| [`cli.py`](cli.py) | `make_parser` builds the options every experiment takes: `-c/-i` (code and instances, from the code registry), `-e`, `-m`, `-n`, `-o`, `-s`, `--seed`, `--no_resume`, `--checkpoint_interval` and `-t/--num_workers`. `parse_config` reads the command line or a JSON file (`-f`) into a `SimConfig`. Also defines `ConfigError`. |
| [`instance.py`](instance.py) | `CodeInstance.load(code_name, instance)` loads a built instance (`circuit.stim`, `code.json`, `primitives.json`; see `arqade/build_files.py`). `load_pipeline(num_stages_removed)` and `load_predecoder(name, hardware, debug, num_stages_removed)` build its predecoders. `PREDECODERS = ("Arqade", "Pinball", "None")`. `remove_tail_stages` removes the last r stages of a pipeline but always keeps its trailing subset stages; it raises `StageRemovalError` if r is too large. Each instance has a `layout` (below): the one saved with its build, or the regular layout for builds that saved none. Pinball needs the regular layout. |
| [`noise.py`](noise.py) | `apply_noise(circuit, name, p)` replaces a stored noiseless circuit's noise with the named model. `noise_model_names()` lists the models, including those added by plugins (see [`arqade/noise_models.py`](../noise_models.py)). |
| [`sampling.py`](sampling.py) | `StimSampler` (seeded stim sampling from a DEM). `sample_task(dem, task)` is the one way every engine samples a task, which is what makes the engines' shots identical. Also defines `TaskArgs` and `CHUNK_SHOTS`. |
| [`syndromes.py`](syndromes.py) | `SyndromeLayout`: the (round, slot) of each of stim's detectors in the per-round syndrome buffers the predecoders take. Detectors the predecoder doesn't track (e.g. the other basis's) have none and are left out. `to_rounds` lays out detector vectors as buffers; `to_detectors` turns buffers (e.g. residual syndromes) back into detector vectors, keeping the untracked detectors' values; `tracked_detectors` is what the predecoder sees. `SyndromeLayout.regular` is the convention most circuits follow (detector j goes to round j // N, slot j % N, missing detectors left empty); `from_circuit_layout` takes the `arqade.circuit_layout.CircuitLayout` a predecoder was built against. |
| [`decoders.py`](decoders.py) | `build_decoder(name, ...)` returns the level-2 decoder (`DECODERS = ("mwpm", "bposd", "relaybp5")`) as a `DecoderHandle`, configured the same way in every experiment. `bp_iteration_budget` sets the BP iteration limit, and `BpInfo` records what BP did on the last decode (iterations, convergence, Relay-BP legs). `cudaq_decoder_config` gives the equivalent CUDA-Q QEC decoder, and `dem_matrices` the matrix form of a DEM. |
| [`constants.py`](constants.py) | Latency constants (20 ns per BP iteration, 1 µs per round) and the BP iteration limits derived from them: `get_max_bp_iters` and `get_relay_max_bp_iters`. |
| [`tally.py`](tally.py) | `tally_ler` counts the shots each level resolved and the logical errors each level made. A shot the predecoder resolves takes the predecoder's prediction; every other shot takes the decoder's. A shot with no detection events but a flipped observable counts as a logical error. `tally_paired` compares the hierarchy with the decoder alone shot by shot (shots both, only the hierarchy, or only the decoder get wrong), for `compare_logical_error_rate`. |
| [`predecoder_stats.py`](predecoder_stats.py) | Additive predecoder statistics gathered alongside the error counts: input and residual weight histograms, phase timings, and (GPU engine only) primitive fire counts by class and stage. `summarize` turns them into the `"predecoder"` block of a results file and an `.npz` detail file. |
| [`runner.py`](runner.py) | Task splitting: `split_tasks` makes tasks of at most `MAX_TASK_SHOTS = 2048` shots, and the split depends only on the shot count, so a checkpoint resumes with any number of workers. `task_seed` gives each task its own seed. Also `make_pool` (fork-start workers that leave SIGTERM to the main process), `run_tasks` and `run_batches` (either can stop a point early, when a `stop` condition on its statistics so far holds), `overlap_batches`, `Interrupted`, and the output paths `results_dir`, `checkpoint_path` and `detail_path`. |
| [`checkpoint.py`](checkpoint.py) | `Progress` holds the finished tasks and their summed statistics. Numbers are added, lists elementwise, dicts key by key; `min_`/`max_` keys keep the extreme value, and None takes the other operand. `Checkpoint` saves and loads a point's progress and refuses (`CheckpointMismatch`) a checkpoint made under other settings. Also `write_results` and `results_match`. |
| [`points.py`](points.py) | `points(config, parts, settings, result_stem, ...)` yields a `Point` for every unfinished (instance, error rate) pair, with its circuit, tasks, checkpoint and output paths. `Point.finish` writes its results. |
| [`ler.py`](ler.py) | The engines of the experiments that measure logical error rates (`logical_error_rate`, `remove_stages`, `compare_logical_error_rate`). `run_ler(config, parts, point_subdir, num_stages_removed, extra_settings, paired, result_stem, stop, extra_results)` runs every point. Paired, the decoder also runs on the shots the predecoder resolves, and the statistics gain `tally_paired`'s counts; `stop` ends a point early, and its results then count the shots run. CPU-engine tasks are `sim` (with `predecode_chunk` and `decode_chunk`); `GpuEngine` runs the batched predecoder through the `"arqade"` CUDA-Q plugin. `add_engine_arguments` adds `--engine`, `--decoder_impl`, `--chunk_shots`, `--device`, `--array_module` and `--cuda_graph_shots`. `resolve_decoder_impl` decides between CPU decoders and CUDA-Q (`auto` uses CUDA-Q for the BP decoders on the GPU engine). `dump_failures` writes a report for each shot the predecoder gets wrong, when `DEBUG_PREDECODER` is set. |
| [`bp_stats.py`](bp_stats.py) | The engines of the BP convergence experiments (`osd_reduction`, `bp_hierarchical_decoding`, `relay_reduction`). The decoder runs on every shot with detection events, and the experiments record its BP iterations, convergence and Relay-BP legs. Results are split into shots Arqade resolves ("trivial") and the rest ("complex"). `BpShots` holds a batch, with histogram helpers. `decode_on_cpu` is the CPU engine (stimbposd or relay-bp). `GpuEngine` is the GPU engine (batched Arqade plus CUDA-Q's `nv-qldpc-decoder` BP-OSD; Relay-BP is refused). `run_bp_experiment` runs a whole experiment from an experiment's own `tally` and `summarize`. |
| [`debug.py`](debug.py) | `build_dem_error_explanations` and `format_predecoder_failure`, for a self-contained report of a shot the predecoder gets wrong. Explanations place each error's detectors with the instance's layout and list the untracked ones separately. |

## 4. Output layout

Each (code instance, error rate) point writes one results file. For example, a
`logical_error_rate` run of the [[72,12,6]] BB code with BP-OSD, Arqade and SI1000 noise at
p = 10⁻³ and the default `-o stats/`, `-s 0` produces:

```
stats/
├── bb_code/bposd/Arqade/si1000/[[72,12,6]]/e=0.0010/
│   └── ler_0.json                  results
├── checkpoints/
│   └── bb_code/bposd/Arqade/si1000/[[72,12,6]]/e=0.0010/
│       └── ler_0.json              checkpoint (while the point is running)
└── predecoder_detail/
    └── bb_code/bposd/Arqade/si1000/[[72,12,6]]/e=0.0010/
        └── ler_0.npz               detailed predecoder statistics
```

The general pattern is
`<output_dir>/<code_name>/<parts...>/[[n,k,d]]/e=<p>/<stem>_<sim_id>.json`, where:

- `<parts...>` are subfolders the experiment chooses. `logical_error_rate` uses the decoder,
  predecoder and noise model (`bposd/Arqade/si1000` above).
- `<stem>` names the experiment's results, e.g. `ler`, or `ler_comp` for
  `compare_logical_error_rate`. Some experiments add one more subfolder before the file
  (`point_subdir`): `remove_stages` writes to `r=<R>/` for R stages removed.
- `<sim_id>` is `-s/--sim_id`. Runs with different IDs use independent seeds and write
  separate files, which the graph scripts pool.

Checkpoints and detail files mirror the same folders under `checkpoints/` and
`predecoder_detail/`. They live outside the results tree because the graph scripts read every
file there.

## 5. Important Notes

- CPU worker processes always start with `fork`. With `spawn` or `forkserver`, every worker
  re-imports the main module, which is slow on compute nodes. Importing `cudaq_qec` changes
  Python's default start method, so `make_pool` always passes `fork` explicitly.
- A pool whose workers crash at startup keeps respawning them, which can look like a hang.
  If a run makes no progress, check the job's error output for a worker traceback.
- On the GPU engine, `seconds_sampling` is the time spent waiting for samples, since sampling
  overlaps the GPU work.
