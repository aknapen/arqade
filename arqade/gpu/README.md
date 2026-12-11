# arqade/gpu

GPU implementations of the **hardware** (pipelined) Arqade predecoder. Instead of predecoding one shot at a time, they predecode a whole batch of shots at once with matrix operations. They are written against a NumPy-compatible array module, so the same code can run on an NVIDIA GPU (CuPy) and on the CPU (NumPy, used for testing).

The batched predecoder gives exactly the same results as the CPU `Arqade` predecoder for every shot:
- the same observable predictions;
- the same simple/complex decisions;
- the same residual syndromes;
- the same primitives firing in the same decode windows.

[`tests/test_batched_predecoder.py`](../../tests/test_batched_predecoder.py) checks this on
every built pipeline.

To use the GPU, install the `gpu` extra (`pip install -e ".[experiments,gpu]"`), which
provides CuPy and CUDA-Q QEC. The package itself imports without them.

**Contents**

- [1. How it works](#1-how-it-works)
- [2. Shot batching](#2-shot-batching)
- [3. What runs where](#3-what-runs-where)
- [4. Throughput gains](#4-throughput-gains)
  - [4.1 The predecoder alone: GPU vs CPU](#41-the-predecoder-alone-gpu-vs-cpu)
  - [4.2 Arqade + decoder vs the decoder alone](#42-arqade--decoder-vs-the-decoder-alone)
- [5. Modules](#5-modules)
- [6. Using it directly](#6-using-it-directly)
- [7. Important Notes](#7-important-notes)

## 1. How it works

A pipeline stage is a set of primitives that never share a syndrome. Firing one primitive never changes what another primitive in the same stage reads, so a whole stage can be applied to every shot at once with a few matrix products. Let a stage have:
- **H**: a primitive matrix, in which each row corresponds to a primitive and each column to a syndrome bit from the two-round window. A row has non-zero entries for the syndromes that the primitive checks
- **w**: a vector of weights indicating the number of syndromes checked by each primitive
- **O**: an observable matrix, indicating which observables each primitive flips with its corrections
- **S**: the window state, storing the syndrome bits from the two rounds the predecoder is processing

```
F = [S Hᵀ == w]     which primitives fire (all of their syndromes must be active)
S = S - F H         clear the syndromes of the fired primitives
L = L + F O         accumulate their observable flips (mod 2 at the end)
```

A shot's syndrome rounds sit side by side in one buffer row. Window r is the slice holding rounds r-1 and r. The predecoder runs every stage on window 0, then window 1, and so on, so each window's current round becomes the next window's previous round. Pipelines that end in subset stages finish with one more window holding the last round and an empty round, and only the subset stages run on it. A shot is *resolved* when no syndrome is left at the end. Otherwise it is *complex* and goes to the decoder with its original syndrome.

There are two GPU implementations one can choose from:

| Class | How it runs |
|---|---|
| `BatchedPredecoder` ([`batched.py`](batched.py)) | Ordinary CuPy (or NumPy) calls: a few kernels per stage per window |
| `GraphedPredecoder` ([`graphed.py`](graphed.py)) | The same updates captured once as a CUDA graph and replayed. Every array is allocated before capture, and the products are cuBLAS GEMMs on strided views of the shot buffer, so a replay launches the whole pipeline with no allocation and no Python overhead |

`GraphedPredecoder` is 2.2–4.1× faster than `BatchedPredecoder` on the codes we profiled, and it is the default.

## 2. Shot batching

A GPU run processes its shots in batches of `--chunk_shots` shots (65,536 by default):

1. **Sampling (CPU).** Worker processes sample the batch with Stim, in tasks of up to 2,048
   shots. Each task has its own seed, and the tasks are split exactly as on the CPU engine,
   so both engines see the same shots.
2. **Overlap.** While the GPU works on batch *i*, the workers are already sampling batch
   *i*+1, so sampling stays out of the critical path as much as possible.
3. **Predecoding (GPU).** The batch's detection events are copied to the GPU as one
   shots × detectors array and placed into the per-round syndrome buffer (inside the CUDA
   graph for circuits with a non-regular detector layout). The `GraphedPredecoder` replays its graph once for
   every 65,536-shot sub-batch (`--cuda_graph_shots`); the last sub-batch is padded with
   empty shots.
4. **Decoding the complex shots.** Only the complex shots go on to the decoder, either:
   - on the GPU, through CUDA-Q QEC's `nv-qldpc-decoder` (BP-OSD or Relay-BP), in BP
     batches of `--bp_batch_size` shots; or
   - on the CPU, handed back to the worker processes (PyMatching, stimbposd or relay-bp).
5. **Tallying (CPU).** The main process copies the predictions back, counts logical errors,
   gathers predecoder statistics, and checkpoints the run.

## 3. What runs where

| Step | CPU engine | GPU engine |
|---|---|---|
| Sampling shots (Stim) | Worker processes | Worker processes, overlapped with GPU work |
| Arqade predecoder | Worker processes, shot by shot | GPU, a batch at a time |
| MWPM (PyMatching) | Worker processes | Worker processes (CPU PyMatching) |
| BP-OSD, Relay-BP | Worker processes (stimbposd, relay-bp) | GPU (CUDA-Q QEC) by default, or worker processes with `--decoder_impl cpu` |
| Counting errors, statistics, checkpoints | Main process | Main process |

Only hardware Arqade runs on the GPU. Software Arqade and Pinball run on the CPU engine only.

## 4. Throughput gains

All statistics below come from the [`gpu_profiling`](../../experiments/gpu_profiling/)
experiment (full report: [`REPORT.md`](../../experiments/gpu_profiling/report/REPORT.md)).
It ran on an NVIDIA GB10 system with 20 Arm CPU cores and an integrated GPU, under SI1000
noise. Throughput is simulated shots per second, counting every shot, including shots with
no detection events.

### 4.1 The predecoder alone: GPU vs CPU

The below table compares the `GraphedPredecoder` Arqade implementation at 65,536-shot batches (including copies to and from the GPU) with the CPU Arqade implementation on one core, and over 20 worker processes:

| Code | p | CPU, 1 core | CPU, 20 workers | `GraphedPredecoder` | `GraphedPredecoder` vs 20 workers |
|---|---|---|---|---|---|
| Surface [[25,1,5]] | 10⁻³ | 41.8k | 622k | 11.0M | 18× |
| Surface [[121,1,11]] | 10⁻⁴ | 20.8k | 301k | 551k | 1.8× |
| Color [[37,1,7]] | 10⁻³ | 11.1k | 164k | 1.79M | 11× |
| BB [[72,12,6]] | 10⁻³ | 14.8k | 218k | 948k | 4.3× |
| BB [[144,12,12]] | 10⁻⁴ | 8.28k | 120k | 243k | 2.0× |
| GB [[72,8,10]] | 10⁻³ | 2.98k | 45.1k | 205k | 4.6× |
| RQT [[60,2,6]] | 10⁻³ | 23.2k | 340k | 1.99M | 5.8× |

Across all 20 profiled points (10 instances, p = 10⁻³ and 10⁻⁴), one GPU predecodes
**21–263× faster than one CPU core** and **1.4–18× faster than 20 cores**. The gain is
largest at higher error rates, where the CPU predecoder has more work per shot. It is
smallest at low error rates, where the CPU predecoder skips many empty shots.

### 4.2 Arqade + decoder vs the decoder alone

Arqade resolves most shots before they reach the decoder, so a joint Arqade + decoder
simulation runs much faster than one that sends every shot to a BP decoder. The below table shows shots per second at p = 10⁻⁴, on the CPU engine (20 workers) and the GPU engine (one GPU, with BP on CUDA-Q QEC):

| Code | Decoder | CPU: decoder only | CPU: Arqade + decoder | GPU: decoder only | GPU: Arqade + decoder |
|---|---|---|---|---|---|
| Surface [[121,1,11]] | BP-OSD | 33.6k | 78.3k (**2.3×**) | 9.42k | 68.5k (**7.3×**) |
| | Relay-BP | 48.5k | 250k (**5.2×**) | 21.9k | 150k (**6.8×**) |
| Color [[91,1,11]] | BP-OSD | 7.65k | 8.39k (**1.1×**) | 7.19k | 16.2k (**2.3×**) |
| | Relay-BP | 17.5k | 55.9k (**3.2×**) | 12.2k | 40.5k (**3.3×**) |
| BB [[72,12,6]] | BP-OSD | 105k | 431k (**4.1×**) | 59.7k | 382k (**6.4×**) |
| | Relay-BP | 88.0k | 438k (**5.0×**) | 76.7k | 649k (**8.5×**) |
| BB [[144,12,12]] | BP-OSD | 10.6k | 67.8k (**6.4×**) | 4.24k | 50.6k (**11.9×**) |
| | Relay-BP | 8.92k | 74.8k (**8.4×**) | 8.48k | 103k (**12.1×**) |
| GB [[72,8,10]] | BP-OSD | 10.2k | 32.4k (**3.2×**) | 8.22k | 58.0k (**7.1×**) |
| | Relay-BP | 10.3k | 42.5k (**4.1×**) | 14.2k | 60.6k (**4.3×**) |
| GB [[128,16,8]] | BP-OSD | 7.02k | 33.7k (**4.8×**) | 5.94k | 44.8k (**7.5×**) |
| | Relay-BP | 4.66k | 31.2k (**6.7×**) | 6.85k | 47.2k (**6.9×**) |
| RQT [[108,18,4]] | BP-OSD | 79.3k | 243k (**3.1×**) | 56.1k | 274k (**4.9×**) |
| | Relay-BP | 86.8k | 352k (**4.1×**) | 78.3k | 390k (**5.0×**) |

With BP decoders, adding Arqade speeds up the simulation by **up to 8.4× on the CPU** and
**up to 12× on the GPU** at p = 10⁻⁴. At p = 10⁻³ fewer shots are resolved, and the gain
shrinks to 1.2–2.1× for the BB codes. For codes decoded with PyMatching, which is already
faster than the CPU predecoder, a decoder-only simulation is the faster choice. We expect this would change with a more optimized and fully compiled predecoder implementation.

The GPU engine also needs far fewer CPU cores. For the qLDPC codes, its fastest
configuration matches or beats the fastest 20-core CPU configuration (0.9–1.6×) while
keeping only about 1–3 CPU cores busy, which frees the rest of the node for other runs.

## 5. Modules

| Module | Contents |
|---|---|
| [`tables.py`](tables.py) | Compiles a predecoder into stage tables. `PredecoderTables` holds one `Stage` (H, weights, O over the two-round window) per pipeline stage, the trailing subset stages for the final pass, per-window enables for builds with window masks, and the code instance's detector layout. It raises `StageTableError` for a pipeline that cannot be compiled, e.g. a stage whose primitives share a syndrome. |
| [`batched.py`](batched.py) | `BatchedPredecoder` and its `decode_shots`, which returns a `PredecodeResult`. Also `build_predecoder(inst, array_module, cuda_graph_shots, num_stages_removed)`, which returns the fastest predecoder for an array module, and the helpers `get_array_module` and `to_numpy`. |
| [`graphed.py`](graphed.py) | `GraphedPredecoder`, the same updates as a CUDA graph (`DEFAULT_GRAPH_SHOTS = 65536` shots per replay). |
| [`cudaq_decoder.py`](cudaq_decoder.py) | Registers `"arqade"` as a CUDA-Q QEC decoder: the batched predecoder, followed by any CUDA-Q QEC decoder (the "global decoder") for the complex shots. Results are observable flips, and predecoder statistics are returned in `batch_opt_results`. |

`PredecodeResult` holds:
- the observable flips;
- the complex mask;
- the residual syndromes (optional);
- per-window fire counts, with an extra row for the subset pass;
- each shot's detection-event weight before and after predecoding.

## 6. Using it directly

You can specify which Arqade implementation to use in simulation via `build_predecoder`:

| Call | Predecoder |
|---|---|
| `array_module="numpy"` | `BatchedPredecoder` on the CPU |
| `array_module="cupy"`, `cuda_graph_shots=0` | `BatchedPredecoder` on the GPU |
| `array_module="cupy"`, `cuda_graph_shots=None` (default) | `GraphedPredecoder`, 65,536 shots per replay |
| `array_module="cupy"`, `cuda_graph_shots=n` | `GraphedPredecoder`, n shots per replay |

```python
from arqade.sim.instance import CodeInstance
from arqade.gpu.batched import build_predecoder

inst = CodeInstance.load("bb_code", "144,12,12")
predecoder = build_predecoder(inst, array_module="cupy")
result = predecoder.decode_shots(detection_events)   # (shots, detectors) uint8
```

You can also run the predecoder via CUDA-Q QEC as follows:

```python
import cudaq_qec as qec
import arqade.gpu.cudaq_decoder          # registers "arqade"

decoder = qec.get_decoder("arqade", H, O=O, code_name="bb_code", instance="144,12,12",
                          global_decoder="nv-qldpc-decoder",
                          global_decoder_params={...})
result = decoder.decode_batch(syndromes)
```

Experiments expose these choices as `--engine gpu`, `--array_module`,
`--cuda_graph_shots`, `--chunk_shots`, `--bp_batch_size` and `--decoder_impl` (see
[`arqade/sim`](../sim/README.md)). They use the GPU code in two places:

- [`arqade/sim/ler.py`](../sim/ler.py): the GPU engine of `logical_error_rate`,
  `remove_stages` and `compare_logical_error_rate`, through the `"arqade"` CUDA-Q decoder;
- [`arqade/sim/bp_stats.py`](../sim/bp_stats.py): the GPU engine of `osd_reduction` and
  `bp_hierarchical_decoding`, through `build_predecoder`.

## 7. Important Notes

- The engines fork their CPU workers after creating CUDA objects. The workers never touch
  CUDA, and the engines collect garbage before forking, so a worker never tries to free a
  CUDA graph.
- Large decoding graphs may not fit in GPU memory at CUDA-Q's default BP batch size. Lower
  it with `--bp_batch_size`; this changes speed, not results.
