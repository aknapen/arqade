# GPU backend profile of the LER experiments

Generated 2026-11-05 14:14 from 20 points profiled with `profile_gpu_backend.py`.

## Setup

|  |  |
|---|---|
| Machine | spark-e921 |
| CPU | aarch64, Cortex-A725, Cortex-X925; 20 usable cores: 10 × 3900 MHz (cores 5–19), 10 × 2808 MHz (cores 0–14) |
| GPU | NVIDIA GB10 (48 SMs, compute 12.1, integrated, shares system memory) |
| Memory | 122 GB |
| CPU workers | 20 (one per usable core, as the engines' default `-t`) |
| Single-core runs | pinned to core 19 (a fastest core) |
| Software | python 3.12.3, numpy 2.2.6, scipy 1.16.2, stim 1.15.0, cupy-cuda13x 13.6.0, cudaq-qec 0.8.1, PyMatching 2.3.0, stimbposd 0.1.0, ldpc 2.4.1, relay-bp 0.2.2 |
| Shots sampled per point | 262,144 |
| Budgets | 4.0 s per single-core measurement, ~4.0 s per pool measurement, 2.0 s per GPU predecoder batch size, 4.0 s per decoder, 10.0 s of steady state per whole simulation |

Every number is a steady-state rate: start-up (pools, decoder construction, CUDA graph capture, first CUDA-Q calls) is excluded and reported separately. Throughput is shots per second of wall time, counting every shot, including those without detection events. The decoder throughputs are on shots with at least one detection event.

Resource use is measured during each window: the busy time of each usable core (`/proc/stat`); the CPU time of the main process and of its worker pool (`/proc/<pid>`), given as cores used (CPU seconds per wall second); and the GPU's utilization from `nvidia-smi` every 100 ms, the share of time at least one kernel was running. Utilization shows whether the GPU is kept busy, not how much of its compute each kernel uses. Waiting for the GPU spins on the CPU, so the main process counts as one busy core while it waits.

## 1. Predecoder: GPU vs CPU hardware Arqade

Throughput of hardware Arqade over all shots of a point. CPU: the predecoder the CPU engine runs (`Arqade` with pipeline stages, shot by shot, skipping shots without detection events), on one core and over the worker pool. NumPy batched: the GPU algorithm (`BatchedPredecoder`) on the CPU, with BLAS on every core, for reference. GPU: Tier A (`BatchedPredecoder` on CuPy) and Tier B (`GraphedPredecoder`, a CUDA graph) at the GPU engine's 65,536-shot batch, including copying the detectors to the GPU and the results back.

| Point | Coverage | CPU 1 core | CPU pool (workers) | NumPy batched | GPU Tier A | GPU Tier B | Tier B / CPU pool | Tier B / Tier A |
|---|---|---|---|---|---|---|---|---|
| Surface [[25,1,5]], p = 0.001 | 98% | 41.8k | 622k (20) | 435k | 2.66M | 11M | 18× | 4.1× |
| Surface [[25,1,5]], p = 0.0001 | 100% | 272k | 3.95M (20) | 441k | 2.72M | 10.4M | 2.6× | 3.8× |
| Surface [[121,1,11]], p = 0.001 | 71% | 14k | 207k (20) | 28.5k | 233k | 605k | 2.9× | 2.6× |
| Surface [[121,1,11]], p = 0.0001 | 100% | 20.8k | 301k (20) | 29.3k | 207k | 551k | 1.8× | 2.7× |
| Color [[37,1,7]], p = 0.001 | 77% | 11.1k | 164k (20) | 105k | 555k | 1.79M | 11× | 3.2× |
| Color [[37,1,7]], p = 0.0001 | 99% | 41.9k | 609k (20) | 103k | 562k | 1.9M | 3.1× | 3.4× |
| Color [[91,1,11]], p = 0.001 | 40% | 6.72k | 97.7k (20) | 14.7k | 126k | 338k | 3.5× | 2.7× |
| Color [[91,1,11]], p = 0.0001 | 97% | 9.8k | 143k (20) | 14k | 120k | 340k | 2.4× | 2.8× |
| BB [[72,12,6]], p = 0.001 | 69% | 14.8k | 218k (20) | 42.3k | 433k | 948k | 4.3× | 2.2× |
| BB [[72,12,6]], p = 0.0001 | 100% | 35.4k | 512k (20) | 42.7k | 429k | 1.02M | 2× | 2.4× |
| BB [[144,12,12]], p = 0.001 | 23% | 7.28k | 106k (20) | 9.99k | 105k | 231k | 2.2× | 2.2× |
| BB [[144,12,12]], p = 0.0001 | 98% | 8.28k | 120k (20) | 14.1k | 109k | 243k | 2× | 2.2× |
| GB [[72,8,10]], p = 0.001 | 20% | 2.98k | 45.1k (20) | 9.77k | 88.9k | 205k | 4.6× | 2.3× |
| GB [[72,8,10]], p = 0.0001 | 97% | 4.49k | 67.3k (20) | 7.98k | 88.4k | 205k | 3× | 2.3× |
| GB [[128,16,8]], p = 0.001 | 11% | 3.71k | 55.4k (20) | 6.44k | 61.4k | 144k | 2.6× | 2.3× |
| GB [[128,16,8]], p = 0.0001 | 96% | 4.67k | 68.8k (20) | 8.49k | 60.8k | 141k | 2× | 2.3× |
| RQT [[60,2,6]], p = 0.001 | 82% | 23.2k | 340k (20) | 120k | 914k | 1.99M | 5.8× | 2.2× |
| RQT [[60,2,6]], p = 0.0001 | 100% | 66.4k | 976k (20) | 89.1k | 910k | 2.07M | 2.1× | 2.3× |
| RQT [[108,18,4]], p = 0.001 | 55% | 14.3k | 208k (20) | 20.7k | 297k | 695k | 3.3× | 2.3× |
| RQT [[108,18,4]], p = 0.0001 | 99% | 32.3k | 462k (20) | 33.6k | 292k | 666k | 1.4× | 2.3× |

Throughputs are shots/s. Coverage is the share of all shots Arqade resolves.

![Hardware Arqade throughput (log scale), p = 0.001](figures/predecoder_throughput_p0.001.png)

![Hardware Arqade throughput (log scale), p = 0.0001](figures/predecoder_throughput_p0.0001.png)

### GPU predecoder by batch size

Each batch is copied to the GPU (H2D), predecoded, and its results copied back (D2H), each step timed with a synchronization after it. *Launch* is the share of the predecode the host spends issuing kernels: near 100%, the GPU waits on Python and kernel launches rather than computing. Start-up is building the predecoder plus its first call (Tier B captures its CUDA graph then).

| Point | Tier | Batch | Predecode only | With copies | H2D | Compute | D2H | Launch | H2D per shot | GPU util | Start-up |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Surface [[25,1,5]], p = 0.001 | A | 4,096 | 852k | 837k | 1% | 98% | 1% | 100% | 72 B, 7.9 GB/s | 42% | 0.37 s |
| Surface [[25,1,5]], p = 0.001 | A | 16,384 | 2.75M | 2.69M | 1% | 98% | 1% | 76% | 72 B, 13.0 GB/s | 82% | 0.01 s |
| Surface [[25,1,5]], p = 0.001 | A | 65,536 | 2.72M | 2.66M | 1% | 98% | 1% | 19% | 72 B, 16.4 GB/s | 78% | 0.03 s |
| Surface [[25,1,5]], p = 0.001 | A | 262,144 | 1.58M | 1.54M | 1% | 97% | 2% | 3% | 72 B, 16.1 GB/s | 82% | 0.18 s |
| Surface [[25,1,5]], p = 0.001 | B | 4,096 | 2.13M | 2.05M | 2% | 96% | 2% | 15% | 72 B, 9.1 GB/s | 91% | 0.02 s |
| Surface [[25,1,5]], p = 0.001 | B | 16,384 | 6.94M | 6.57M | 3% | 95% | 2% | 6% | 72 B, 15.4 GB/s | 89% | 0.01 s |
| Surface [[25,1,5]], p = 0.001 | B | 65,536 | 11.8M | 11M | 5% | 94% | 1% | 2% | 72 B, 17.1 GB/s | 91% | 0.03 s |
| Surface [[25,1,5]], p = 0.001 | B | 262,144 | 6.03M | 5.76M | 3% | 95% | 2% | 0% | 72 B, 16.1 GB/s | 93% | 0.12 s |
| Surface [[25,1,5]], p = 0.0001 | A | 4,096 | 854k | 840k | 1% | 98% | 1% | 99% | 72 B, 9.0 GB/s | 30% | 0.01 s |
| Surface [[25,1,5]], p = 0.0001 | A | 16,384 | 2.65M | 2.59M | 2% | 98% | 1% | 73% | 72 B, 11.9 GB/s | 75% | 0.01 s |
| Surface [[25,1,5]], p = 0.0001 | A | 65,536 | 2.77M | 2.72M | 1% | 98% | 1% | 19% | 72 B, 16.6 GB/s | 90% | 0.03 s |
| Surface [[25,1,5]], p = 0.0001 | A | 262,144 | 1.47M | 1.46M | 1% | 99% | 0% | 3% | 72 B, 16.9 GB/s | 95% | 0.21 s |
| Surface [[25,1,5]], p = 0.0001 | B | 4,096 | 2.05M | 1.98M | 1% | 97% | 2% | 14% | 72 B, 9.9 GB/s | 78% | 0.02 s |
| Surface [[25,1,5]], p = 0.0001 | B | 16,384 | 6.54M | 6.24M | 3% | 95% | 2% | 6% | 72 B, 16.0 GB/s | 65% | 0.01 s |
| Surface [[25,1,5]], p = 0.0001 | B | 65,536 | 11M | 10.4M | 4% | 95% | 1% | 1% | 72 B, 18.3 GB/s | 90% | 0.02 s |
| Surface [[25,1,5]], p = 0.0001 | B | 262,144 | 5.63M | 5.5M | 2% | 98% | 0% | 0% | 72 B, 18.9 GB/s | 94% | 0.12 s |
| Surface [[121,1,11]], p = 0.001 | A | 4,096 | 384k | 375k | 2% | 98% | 1% | 85% | 720 B, 14.9 GB/s | 57% | 0.05 s |
| Surface [[121,1,11]], p = 0.001 | A | 16,384 | 416k | 407k | 2% | 98% | 0% | 23% | 720 B, 16.1 GB/s | 78% | 0.05 s |
| Surface [[121,1,11]], p = 0.001 | A | 65,536 | 236k | 233k | 1% | 99% | 0% | 17% | 720 B, 16.4 GB/s | 94% | 0.31 s |
| Surface [[121,1,11]], p = 0.001 | A | 262,144 | 126k | 125k | 1% | 99% | 0% | 17% | 720 B, 16.7 GB/s | 96% | 2.22 s |
| Surface [[121,1,11]], p = 0.001 | B | 4,096 | 1.09M | 1.03M | 5% | 94% | 1% | 2% | 720 B, 16.0 GB/s | 93% | 0.03 s |
| Surface [[121,1,11]], p = 0.001 | B | 16,384 | 1.29M | 1.22M | 5% | 94% | 0% | 1% | 720 B, 16.9 GB/s | 92% | 0.05 s |
| Surface [[121,1,11]], p = 0.001 | B | 65,536 | 623k | 605k | 3% | 97% | 0% | 0% | 720 B, 15.6 GB/s | 93% | 0.27 s |
| Surface [[121,1,11]], p = 0.001 | B | 262,144 | 612k | 592k | 3% | 97% | 0% | 0% | 720 B, 13.5 GB/s | 89% | 1.02 s |
| Surface [[121,1,11]], p = 0.0001 | A | 4,096 | 365k | 357k | 2% | 98% | 0% | 80% | 720 B, 14.8 GB/s | 43% | 0.05 s |
| Surface [[121,1,11]], p = 0.0001 | A | 16,384 | 356k | 349k | 2% | 98% | 0% | 19% | 720 B, 16.7 GB/s | 88% | 0.05 s |
| Surface [[121,1,11]], p = 0.0001 | A | 65,536 | 209k | 207k | 1% | 99% | 0% | 17% | 720 B, 17.3 GB/s | 90% | 0.36 s |
| Surface [[121,1,11]], p = 0.0001 | A | 262,144 | 115k | 115k | 0% | 99% | 0% | 16% | 720 B, 16.7 GB/s | 94% | 2.38 s |
| Surface [[121,1,11]], p = 0.0001 | B | 4,096 | 1.07M | 1M | 5% | 94% | 1% | 2% | 720 B, 15.7 GB/s | 94% | 0.03 s |
| Surface [[121,1,11]], p = 0.0001 | B | 16,384 | 1.22M | 1.15M | 5% | 95% | 0% | 1% | 720 B, 17.2 GB/s | 93% | 0.06 s |
| Surface [[121,1,11]], p = 0.0001 | B | 65,536 | 566k | 551k | 3% | 97% | 0% | 0% | 720 B, 15.7 GB/s | 94% | 0.29 s |
| Surface [[121,1,11]], p = 0.0001 | B | 262,144 | 579k | 562k | 3% | 97% | 0% | 0% | 720 B, 13.9 GB/s | 83% | 1.10 s |
| Color [[37,1,7]], p = 0.001 | A | 4,096 | 228k | 226k | 0% | 99% | 0% | 100% | 144 B, 11.6 GB/s | 30% | 0.38 s |
| Color [[37,1,7]], p = 0.001 | A | 16,384 | 645k | 639k | 1% | 99% | 0% | 67% | 144 B, 15.5 GB/s | 77% | 0.04 s |
| Color [[37,1,7]], p = 0.001 | A | 65,536 | 561k | 555k | 0% | 99% | 1% | 57% | 144 B, 16.7 GB/s | 92% | 0.14 s |
| Color [[37,1,7]], p = 0.001 | A | 262,144 | 262k | 257k | 0% | 98% | 1% | 55% | 144 B, 16.7 GB/s | 96% | 1.03 s |
| Color [[37,1,7]], p = 0.001 | B | 4,096 | 523k | 509k | 1% | 97% | 2% | 9% | 144 B, 10.1 GB/s | 92% | 0.04 s |
| Color [[37,1,7]], p = 0.001 | B | 16,384 | 1.12M | 1.1M | 1% | 98% | 1% | 2% | 144 B, 13.5 GB/s | 71% | 0.05 s |
| Color [[37,1,7]], p = 0.001 | B | 65,536 | 1.84M | 1.79M | 2% | 97% | 1% | 0% | 144 B, 16.7 GB/s | 91% | 0.09 s |
| Color [[37,1,7]], p = 0.001 | B | 262,144 | 1.1M | 1.07M | 1% | 97% | 2% | 0% | 144 B, 15.1 GB/s | 95% | 0.57 s |
| Color [[37,1,7]], p = 0.0001 | A | 4,096 | 223k | 221k | 0% | 99% | 1% | 100% | 144 B, 8.5 GB/s | 41% | 0.03 s |
| Color [[37,1,7]], p = 0.0001 | A | 16,384 | 624k | 617k | 1% | 99% | 0% | 66% | 144 B, 12.5 GB/s | 79% | 0.04 s |
| Color [[37,1,7]], p = 0.0001 | A | 65,536 | 567k | 562k | 1% | 99% | 0% | 57% | 144 B, 14.5 GB/s | 91% | 0.15 s |
| Color [[37,1,7]], p = 0.0001 | A | 262,144 | 254k | 253k | 0% | 100% | 0% | 59% | 144 B, 15.9 GB/s | 95% | 1.08 s |
| Color [[37,1,7]], p = 0.0001 | B | 4,096 | 542k | 535k | 1% | 99% | 1% | 9% | 144 B, 10.8 GB/s | 93% | 0.05 s |
| Color [[37,1,7]], p = 0.0001 | B | 16,384 | 1.15M | 1.13M | 1% | 98% | 1% | 2% | 144 B, 14.4 GB/s | 93% | 0.05 s |
| Color [[37,1,7]], p = 0.0001 | B | 65,536 | 1.94M | 1.9M | 2% | 98% | 0% | 0% | 144 B, 14.4 GB/s | 95% | 0.10 s |
| Color [[37,1,7]], p = 0.0001 | B | 262,144 | 1.02M | 1M | 1% | 98% | 1% | 0% | 144 B, 12.8 GB/s | 92% | 0.55 s |
| Color [[91,1,11]], p = 0.001 | A | 4,096 | 150k | 149k | 1% | 99% | 0% | 99% | 540 B, 15.3 GB/s | 42% | 0.05 s |
| Color [[91,1,11]], p = 0.001 | A | 16,384 | 226k | 224k | 1% | 99% | 0% | 72% | 540 B, 16.3 GB/s | 85% | 0.09 s |
| Color [[91,1,11]], p = 0.001 | A | 65,536 | 127k | 126k | 0% | 99% | 0% | 72% | 540 B, 17.3 GB/s | 95% | 0.53 s |
| Color [[91,1,11]], p = 0.001 | A | 262,144 | 66.3k | 66.1k | 0% | 100% | 0% | 72% | 540 B, 16.4 GB/s | 96% | 4.07 s |
| Color [[91,1,11]], p = 0.001 | B | 4,096 | 353k | 348k | 1% | 98% | 0% | 4% | 540 B, 16.1 GB/s | 94% | 0.07 s |
| Color [[91,1,11]], p = 0.001 | B | 16,384 | 733k | 715k | 2% | 98% | 0% | 0% | 540 B, 17.3 GB/s | 94% | 0.09 s |
| Color [[91,1,11]], p = 0.001 | B | 65,536 | 343k | 338k | 1% | 99% | 0% | 0% | 540 B, 14.0 GB/s | 95% | 0.43 s |
| Color [[91,1,11]], p = 0.001 | B | 262,144 | 303k | 299k | 1% | 99% | 0% | 0% | 540 B, 12.8 GB/s | 94% | 1.89 s |
| Color [[91,1,11]], p = 0.0001 | A | 4,096 | 147k | 146k | 1% | 99% | 0% | 99% | 540 B, 12.3 GB/s | 43% | 0.08 s |
| Color [[91,1,11]], p = 0.0001 | A | 16,384 | 223k | 220k | 1% | 99% | 0% | 72% | 540 B, 14.5 GB/s | 85% | 0.09 s |
| Color [[91,1,11]], p = 0.0001 | A | 65,536 | 121k | 120k | 0% | 99% | 0% | 72% | 540 B, 14.9 GB/s | 95% | 0.55 s |
| Color [[91,1,11]], p = 0.0001 | A | 262,144 | 65.3k | 65.2k | 0% | 100% | 0% | 72% | 540 B, 14.9 GB/s | 96% | 4.32 s |
| Color [[91,1,11]], p = 0.0001 | B | 4,096 | 356k | 350k | 1% | 98% | 0% | 4% | 540 B, 14.8 GB/s | 93% | 0.06 s |
| Color [[91,1,11]], p = 0.0001 | B | 16,384 | 739k | 718k | 3% | 97% | 0% | 1% | 540 B, 15.3 GB/s | 65% | 0.08 s |
| Color [[91,1,11]], p = 0.0001 | B | 65,536 | 345k | 340k | 1% | 99% | 0% | 0% | 540 B, 13.8 GB/s | 94% | 0.46 s |
| Color [[91,1,11]], p = 0.0001 | B | 262,144 | 307k | 302k | 1% | 98% | 0% | 0% | 540 B, 10.9 GB/s | 96% | 1.89 s |
| BB [[72,12,6]], p = 0.001 | A | 4,096 | 370k | 366k | 1% | 99% | 0% | 99% | 252 B, 13.9 GB/s | 38% | 0.35 s |
| BB [[72,12,6]], p = 0.001 | A | 16,384 | 573k | 567k | 1% | 99% | 0% | 37% | 252 B, 16.9 GB/s | 83% | 0.04 s |
| BB [[72,12,6]], p = 0.001 | A | 65,536 | 436k | 433k | 1% | 99% | 0% | 31% | 252 B, 16.7 GB/s | 93% | 0.16 s |
| BB [[72,12,6]], p = 0.001 | A | 262,144 | 176k | 176k | 0% | 100% | 0% | 31% | 252 B, 18.0 GB/s | 96% | 1.50 s |
| BB [[72,12,6]], p = 0.001 | B | 4,096 | 836k | 816k | 1% | 98% | 1% | 8% | 252 B, 14.8 GB/s | 92% | 0.03 s |
| BB [[72,12,6]], p = 0.001 | B | 16,384 | 1.61M | 1.56M | 2% | 97% | 1% | 1% | 252 B, 18.0 GB/s | 94% | 0.05 s |
| BB [[72,12,6]], p = 0.001 | B | 65,536 | 972k | 948k | 1% | 98% | 1% | 0% | 252 B, 16.6 GB/s | 94% | 0.16 s |
| BB [[72,12,6]], p = 0.001 | B | 262,144 | 765k | 732k | 1% | 96% | 3% | 0% | 252 B, 15.3 GB/s | 90% | 0.76 s |
| BB [[72,12,6]], p = 0.0001 | A | 4,096 | 372k | 367k | 1% | 98% | 1% | 99% | 252 B, 14.1 GB/s | 36% | 0.02 s |
| BB [[72,12,6]], p = 0.0001 | A | 16,384 | 592k | 584k | 1% | 99% | 0% | 38% | 252 B, 17.0 GB/s | 83% | 0.04 s |
| BB [[72,12,6]], p = 0.0001 | A | 65,536 | 432k | 429k | 1% | 99% | 0% | 31% | 252 B, 17.7 GB/s | 93% | 0.17 s |
| BB [[72,12,6]], p = 0.0001 | A | 262,144 | 180k | 179k | 0% | 99% | 0% | 31% | 252 B, 17.1 GB/s | 96% | 1.52 s |
| BB [[72,12,6]], p = 0.0001 | B | 4,096 | 841k | 821k | 1% | 98% | 1% | 8% | 252 B, 15.1 GB/s | 92% | 0.03 s |
| BB [[72,12,6]], p = 0.0001 | B | 16,384 | 1.61M | 1.57M | 2% | 97% | 1% | 1% | 252 B, 17.7 GB/s | 94% | 0.04 s |
| BB [[72,12,6]], p = 0.0001 | B | 65,536 | 1.04M | 1.02M | 1% | 98% | 0% | 0% | 252 B, 17.4 GB/s | 91% | 0.15 s |
| BB [[72,12,6]], p = 0.0001 | B | 262,144 | 817k | 804k | 1% | 98% | 0% | 0% | 252 B, 15.8 GB/s | 96% | 0.71 s |
| BB [[144,12,12]], p = 0.001 | A | 4,096 | 131k | 130k | 1% | 99% | 0% | 69% | 936 B, 15.3 GB/s | 73% | 0.04 s |
| BB [[144,12,12]], p = 0.001 | A | 16,384 | 159k | 157k | 1% | 99% | 0% | 65% | 936 B, 16.0 GB/s | 63% | 0.13 s |
| BB [[144,12,12]], p = 0.001 | A | 65,536 | 106k | 105k | 1% | 99% | 0% | 65% | 936 B, 16.5 GB/s | 96% | 0.66 s |
| BB [[144,12,12]], p = 0.001 | A | 262,144 | 45.2k | 45.1k | 0% | 100% | 0% | 64% | 936 B, 16.3 GB/s | 96% | 5.95 s |
| BB [[144,12,12]], p = 0.001 | B | 4,096 | 276k | 270k | 2% | 98% | 0% | 8% | 936 B, 15.8 GB/s | 57% | 0.06 s |
| BB [[144,12,12]], p = 0.001 | B | 16,384 | 477k | 464k | 3% | 97% | 0% | 0% | 936 B, 16.4 GB/s | 93% | 0.10 s |
| BB [[144,12,12]], p = 0.001 | B | 65,536 | 234k | 231k | 1% | 98% | 0% | 0% | 936 B, 15.3 GB/s | 96% | 0.62 s |
| BB [[144,12,12]], p = 0.001 | B | 262,144 | 222k | 218k | 1% | 98% | 0% | 0% | 936 B, 13.7 GB/s | 90% | 2.55 s |
| BB [[144,12,12]], p = 0.0001 | A | 4,096 | 136k | 135k | 1% | 99% | 0% | 71% | 936 B, 16.6 GB/s | 64% | 0.08 s |
| BB [[144,12,12]], p = 0.0001 | A | 16,384 | 164k | 162k | 1% | 99% | 0% | 65% | 936 B, 16.6 GB/s | 90% | 0.12 s |
| BB [[144,12,12]], p = 0.0001 | A | 65,536 | 110k | 109k | 1% | 99% | 0% | 65% | 936 B, 16.8 GB/s | 86% | 0.64 s |
| BB [[144,12,12]], p = 0.0001 | A | 262,144 | 46.9k | 46.7k | 0% | 100% | 0% | 65% | 936 B, 17.0 GB/s | 95% | 5.75 s |
| BB [[144,12,12]], p = 0.0001 | B | 4,096 | 286k | 280k | 1% | 98% | 1% | 8% | 936 B, 17.5 GB/s | 93% | 0.07 s |
| BB [[144,12,12]], p = 0.0001 | B | 16,384 | 504k | 490k | 3% | 97% | 0% | 0% | 936 B, 17.5 GB/s | 94% | 0.10 s |
| BB [[144,12,12]], p = 0.0001 | B | 65,536 | 246k | 243k | 1% | 99% | 0% | 0% | 936 B, 15.7 GB/s | 83% | 0.60 s |
| BB [[144,12,12]], p = 0.0001 | B | 262,144 | 232k | 228k | 2% | 98% | 0% | 0% | 936 B, 13.9 GB/s | 96% | 2.46 s |
| GB [[72,8,10]], p = 0.001 | A | 4,096 | 57.9k | 57.7k | 0% | 100% | 0% | 100% | 396 B, 15.6 GB/s | 43% | 0.42 s |
| GB [[72,8,10]], p = 0.001 | A | 16,384 | 125k | 124k | 0% | 100% | 0% | 90% | 396 B, 17.7 GB/s | 84% | 0.15 s |
| GB [[72,8,10]], p = 0.001 | A | 65,536 | 89.1k | 88.9k | 0% | 100% | 0% | 89% | 396 B, 17.2 GB/s | 85% | 0.75 s |
| GB [[72,8,10]], p = 0.001 | A | 262,144 | 35.2k | 35.2k | 0% | 100% | 0% | 89% | 396 B, 18.2 GB/s | 96% | 7.50 s |
| GB [[72,8,10]], p = 0.001 | B | 4,096 | 144k | 143k | 0% | 99% | 0% | 51% | 396 B, 15.6 GB/s | 63% | 0.15 s |
| GB [[72,8,10]], p = 0.001 | B | 16,384 | 261k | 260k | 1% | 99% | 0% | 1% | 396 B, 17.8 GB/s | 94% | 0.19 s |
| GB [[72,8,10]], p = 0.001 | B | 65,536 | 206k | 205k | 1% | 99% | 0% | 0% | 396 B, 16.0 GB/s | 96% | 0.72 s |
| GB [[72,8,10]], p = 0.001 | B | 262,144 | 162k | 160k | 0% | 99% | 1% | 0% | 396 B, 14.7 GB/s | 90% | 3.36 s |
| GB [[72,8,10]], p = 0.0001 | A | 4,096 | 57.7k | 57.5k | 0% | 100% | 0% | 100% | 396 B, 12.4 GB/s | 54% | 0.10 s |
| GB [[72,8,10]], p = 0.0001 | A | 16,384 | 124k | 124k | 0% | 100% | 0% | 90% | 396 B, 15.4 GB/s | 56% | 0.15 s |
| GB [[72,8,10]], p = 0.0001 | A | 65,536 | 88.7k | 88.4k | 0% | 100% | 0% | 89% | 396 B, 16.3 GB/s | 95% | 0.74 s |
| GB [[72,8,10]], p = 0.0001 | A | 262,144 | 34.9k | 34.9k | 0% | 100% | 0% | 89% | 396 B, 16.5 GB/s | 96% | 7.61 s |
| GB [[72,8,10]], p = 0.0001 | B | 4,096 | 144k | 143k | 0% | 99% | 0% | 51% | 396 B, 14.6 GB/s | 93% | 0.15 s |
| GB [[72,8,10]], p = 0.0001 | B | 16,384 | 260k | 258k | 1% | 99% | 0% | 1% | 396 B, 16.6 GB/s | 77% | 0.20 s |
| GB [[72,8,10]], p = 0.0001 | B | 65,536 | 206k | 205k | 1% | 99% | 0% | 0% | 396 B, 15.0 GB/s | 96% | 0.72 s |
| GB [[72,8,10]], p = 0.0001 | B | 262,144 | 162k | 161k | 0% | 99% | 0% | 0% | 396 B, 14.0 GB/s | 96% | 3.37 s |
| GB [[128,16,8]], p = 0.001 | A | 4,096 | 74.3k | 73.8k | 0% | 99% | 0% | 99% | 576 B, 14.4 GB/s | 54% | 0.08 s |
| GB [[128,16,8]], p = 0.001 | A | 16,384 | 98.1k | 97.7k | 0% | 100% | 0% | 87% | 576 B, 15.7 GB/s | 90% | 0.19 s |
| GB [[128,16,8]], p = 0.001 | A | 65,536 | 61.6k | 61.4k | 0% | 100% | 0% | 86% | 576 B, 16.5 GB/s | 94% | 1.09 s |
| GB [[128,16,8]], p = 0.001 | A | 262,144 | 24.9k | 24.9k | 0% | 100% | 0% | 86% | 576 B, 17.0 GB/s | 96% | 10.69 s |
| GB [[128,16,8]], p = 0.001 | B | 4,096 | 148k | 147k | 1% | 99% | 0% | 49% | 576 B, 15.8 GB/s | 92% | 0.14 s |
| GB [[128,16,8]], p = 0.001 | B | 16,384 | 310k | 306k | 1% | 99% | 0% | 2% | 576 B, 16.8 GB/s | 79% | 0.17 s |
| GB [[128,16,8]], p = 0.001 | B | 65,536 | 145k | 144k | 1% | 99% | 0% | 0% | 576 B, 14.5 GB/s | 96% | 1.00 s |
| GB [[128,16,8]], p = 0.001 | B | 262,144 | 132k | 132k | 1% | 99% | 0% | 0% | 576 B, 14.2 GB/s | 96% | 4.15 s |
| GB [[128,16,8]], p = 0.0001 | A | 4,096 | 73.8k | 73.4k | 0% | 99% | 0% | 100% | 576 B, 14.2 GB/s | 57% | 0.07 s |
| GB [[128,16,8]], p = 0.0001 | A | 16,384 | 96.7k | 96.1k | 0% | 99% | 0% | 87% | 576 B, 15.0 GB/s | 90% | 0.19 s |
| GB [[128,16,8]], p = 0.0001 | A | 65,536 | 61k | 60.8k | 0% | 100% | 0% | 86% | 576 B, 16.5 GB/s | 95% | 1.10 s |
| GB [[128,16,8]], p = 0.0001 | A | 262,144 | 24.9k | 24.9k | 0% | 100% | 0% | 86% | 576 B, 16.5 GB/s | 96% | 10.67 s |
| GB [[128,16,8]], p = 0.0001 | B | 4,096 | 148k | 147k | 1% | 99% | 0% | 49% | 576 B, 15.9 GB/s | 92% | 0.14 s |
| GB [[128,16,8]], p = 0.0001 | B | 16,384 | 313k | 310k | 1% | 99% | 0% | 2% | 576 B, 16.7 GB/s | 75% | 0.17 s |
| GB [[128,16,8]], p = 0.0001 | B | 65,536 | 142k | 141k | 1% | 99% | 0% | 0% | 576 B, 14.6 GB/s | 96% | 1.02 s |
| GB [[128,16,8]], p = 0.0001 | B | 262,144 | 132k | 131k | 1% | 99% | 0% | 0% | 576 B, 13.1 GB/s | 96% | 4.16 s |
| RQT [[60,2,6]], p = 0.001 | A | 4,096 | 637k | 626k | 1% | 98% | 1% | 100% | 210 B, 13.5 GB/s | 59% | 0.36 s |
| RQT [[60,2,6]], p = 0.001 | A | 16,384 | 1.07M | 1.05M | 1% | 98% | 0% | 42% | 210 B, 16.3 GB/s | 51% | 0.02 s |
| RQT [[60,2,6]], p = 0.001 | A | 65,536 | 926k | 914k | 1% | 99% | 0% | 10% | 210 B, 16.6 GB/s | 92% | 0.08 s |
| RQT [[60,2,6]], p = 0.001 | A | 262,144 | 403k | 401k | 1% | 99% | 0% | 1% | 210 B, 16.2 GB/s | 94% | 0.69 s |
| RQT [[60,2,6]], p = 0.001 | B | 4,096 | 1.53M | 1.47M | 2% | 96% | 2% | 12% | 210 B, 14.4 GB/s | 90% | 0.02 s |
| RQT [[60,2,6]], p = 0.001 | B | 16,384 | 2.45M | 2.36M | 3% | 96% | 1% | 4% | 210 B, 17.7 GB/s | 91% | 0.04 s |
| RQT [[60,2,6]], p = 0.001 | B | 65,536 | 2.06M | 1.99M | 2% | 96% | 1% | 1% | 210 B, 16.8 GB/s | 85% | 0.08 s |
| RQT [[60,2,6]], p = 0.001 | B | 262,144 | 1.81M | 1.73M | 2% | 95% | 2% | 0% | 210 B, 15.4 GB/s | 61% | 0.34 s |
| RQT [[60,2,6]], p = 0.0001 | A | 4,096 | 634k | 623k | 1% | 98% | 1% | 100% | 210 B, 13.8 GB/s | 54% | 0.03 s |
| RQT [[60,2,6]], p = 0.0001 | A | 16,384 | 1.05M | 1.03M | 1% | 98% | 1% | 40% | 210 B, 18.0 GB/s | 87% | 0.02 s |
| RQT [[60,2,6]], p = 0.0001 | A | 65,536 | 922k | 910k | 1% | 99% | 0% | 9% | 210 B, 18.2 GB/s | 66% | 0.08 s |
| RQT [[60,2,6]], p = 0.0001 | A | 262,144 | 402k | 399k | 0% | 99% | 0% | 1% | 210 B, 18.0 GB/s | 96% | 0.69 s |
| RQT [[60,2,6]], p = 0.0001 | B | 4,096 | 1.52M | 1.46M | 2% | 96% | 2% | 11% | 210 B, 15.0 GB/s | 91% | 0.02 s |
| RQT [[60,2,6]], p = 0.0001 | B | 16,384 | 2.45M | 2.37M | 3% | 97% | 1% | 4% | 210 B, 18.2 GB/s | 92% | 0.03 s |
| RQT [[60,2,6]], p = 0.0001 | B | 65,536 | 2.13M | 2.07M | 2% | 97% | 0% | 1% | 210 B, 18.6 GB/s | 94% | 0.08 s |
| RQT [[60,2,6]], p = 0.0001 | B | 262,144 | 1.8M | 1.76M | 2% | 98% | 0% | 0% | 210 B, 16.8 GB/s | 94% | 0.34 s |
| RQT [[108,18,4]], p = 0.001 | A | 4,096 | 319k | 315k | 1% | 99% | 1% | 99% | 240 B, 10.5 GB/s | 52% | 0.02 s |
| RQT [[108,18,4]], p = 0.001 | A | 16,384 | 445k | 440k | 1% | 99% | 0% | 41% | 240 B, 14.3 GB/s | 88% | 0.04 s |
| RQT [[108,18,4]], p = 0.001 | A | 65,536 | 299k | 297k | 0% | 99% | 0% | 40% | 240 B, 15.3 GB/s | 94% | 0.23 s |
| RQT [[108,18,4]], p = 0.001 | A | 262,144 | 126k | 125k | 0% | 100% | 0% | 40% | 240 B, 14.9 GB/s | 96% | 2.09 s |
| RQT [[108,18,4]], p = 0.001 | B | 4,096 | 696k | 680k | 1% | 98% | 1% | 9% | 240 B, 12.3 GB/s | 92% | 0.03 s |
| RQT [[108,18,4]], p = 0.001 | B | 16,384 | 1.45M | 1.41M | 2% | 97% | 1% | 2% | 240 B, 15.5 GB/s | 93% | 0.04 s |
| RQT [[108,18,4]], p = 0.001 | B | 65,536 | 704k | 695k | 1% | 99% | 0% | 0% | 240 B, 14.7 GB/s | 92% | 0.21 s |
| RQT [[108,18,4]], p = 0.001 | B | 262,144 | 624k | 616k | 1% | 99% | 0% | 0% | 240 B, 14.2 GB/s | 96% | 0.89 s |
| RQT [[108,18,4]], p = 0.0001 | A | 4,096 | 319k | 315k | 1% | 99% | 0% | 99% | 240 B, 12.2 GB/s | 46% | 0.06 s |
| RQT [[108,18,4]], p = 0.0001 | A | 16,384 | 433k | 429k | 1% | 99% | 0% | 41% | 240 B, 14.0 GB/s | 82% | 0.04 s |
| RQT [[108,18,4]], p = 0.0001 | A | 65,536 | 294k | 292k | 0% | 99% | 0% | 40% | 240 B, 15.7 GB/s | 91% | 0.23 s |
| RQT [[108,18,4]], p = 0.0001 | A | 262,144 | 125k | 125k | 0% | 100% | 0% | 40% | 240 B, 15.6 GB/s | 94% | 2.10 s |
| RQT [[108,18,4]], p = 0.0001 | B | 4,096 | 708k | 689k | 1% | 97% | 1% | 9% | 240 B, 11.5 GB/s | 76% | 0.04 s |
| RQT [[108,18,4]], p = 0.0001 | B | 16,384 | 1.43M | 1.39M | 2% | 97% | 1% | 2% | 240 B, 15.5 GB/s | 93% | 0.04 s |
| RQT [[108,18,4]], p = 0.0001 | B | 65,536 | 674k | 666k | 1% | 99% | 0% | 0% | 240 B, 14.9 GB/s | 94% | 0.23 s |
| RQT [[108,18,4]], p = 0.0001 | B | 262,144 | 645k | 638k | 1% | 99% | 0% | 0% | 240 B, 14.6 GB/s | 94% | 0.89 s |

![GPU predecoder throughput vs batch size, including host↔GPU copies](figures/gpu_predecoder_batch.png)

![GPU predecoder throughput vs batch size, GPU compute only (no copies)](figures/gpu_predecoder_batch_compute.png)

## 2. Global decoders

Throughput on the shots with detection events (the decoder's work without a predecoder). CPU: PyMatching, stimbposd BP-OSD and relay-bp Relay-BP as `build_decoder` configures them, on one core and over the worker pool (one decoder per worker). GPU: CUDA-Q QEC's `nv-qldpc-decoder` as `cudaq_decoder_config` configures it, in calls of up to 65,536 shots. Main cores is the CPU the main process uses while the GPU decodes.

| Point | Decoder | CPU 1 core | CPU pool | GPU | GPU / CPU pool | Main cores (GPU) | GPU util | GPU converged | Note |
|---|---|---|---|---|---|---|---|---|---|
| Surface [[25,1,5]], p = 0.001 | PyMatching | 3.07M | 40.8M | n/a |  |  |  |  |  |
| Surface [[25,1,5]], p = 0.001 | BP-OSD | 8.49k | 119k | 66.2k | 0.56× | 1.2 | 78% | 98.3% |  |
| Surface [[25,1,5]], p = 0.001 | Relay-BP | 17.3k | 254k | 78.9k | 0.31× | 1.0 | 75% | 100.0% |  |
| Surface [[25,1,5]], p = 0.0001 | PyMatching | 5.95M | 64.6M | n/a |  |  |  |  |  |
| Surface [[25,1,5]], p = 0.0001 | BP-OSD | 27.3k | 394k | 104k | 0.27× | 1.1 | 39% | 99.9% |  |
| Surface [[25,1,5]], p = 0.0001 | Relay-BP | 25.2k | 368k | 128k | 0.35× | 1.0 | 52% | 100.0% |  |
| Surface [[121,1,11]], p = 0.001 | PyMatching | 368k | 5.41M | n/a |  |  |  |  |  |
| Surface [[121,1,11]], p = 0.001 | BP-OSD | 68 | 883 | 936 | 1.1× | 1.3 | 2% | 88.6% |  |
| Surface [[121,1,11]], p = 0.001 | Relay-BP | 542 | 8.36k | 3.55k | 0.42× | 1.0 | 69% | 100.0% |  |
| Surface [[121,1,11]], p = 0.0001 | PyMatching | 2.1M | 29.5M | n/a |  |  |  |  |  |
| Surface [[121,1,11]], p = 0.0001 | BP-OSD | 1.97k | 24k | 6.69k | 0.28× | 1.1 | 70% | 99.9% |  |
| Surface [[121,1,11]], p = 0.0001 | Relay-BP | 2.38k | 33.9k | 15.5k | 0.46× | 1.0 | 66% | 100.0% |  |
| Color [[37,1,7]], p = 0.001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| Color [[37,1,7]], p = 0.001 | BP-OSD | 281 | 3.64k | 5.74k | 1.6× | 1.2 | 76% | 87.5% |  |
| Color [[37,1,7]], p = 0.001 | Relay-BP | 901 | 14.4k | 9.62k | 0.67× | 1.0 | 93% | 100.0% |  |
| Color [[37,1,7]], p = 0.0001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| Color [[37,1,7]], p = 0.0001 | BP-OSD | 2.57k | 31.8k | 28k | 0.88× | 1.1 | 53% | 98.9% |  |
| Color [[37,1,7]], p = 0.0001 | Relay-BP | 4.09k | 58.7k | 36.6k | 0.62× | 1.0 | 40% | 100.0% |  |
| Color [[91,1,11]], p = 0.001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| Color [[91,1,11]], p = 0.001 | BP-OSD | 17.8 | 244 | 355 | 1.5× | 1.3 | 60% | 66.7% |  |
| Color [[91,1,11]], p = 0.001 | Relay-BP | 81.5 | 1.19k | 961 | 0.81× | 1.0 | 96% | 100.0% |  |
| Color [[91,1,11]], p = 0.0001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| Color [[91,1,11]], p = 0.0001 | BP-OSD | 377 | 5.36k | 4.69k | 0.88× | 1.2 | 81% | 98.7% |  |
| Color [[91,1,11]], p = 0.0001 | Relay-BP | 855 | 12.1k | 9.06k | 0.75× | 1.0 | 86% | 100.0% |  |
| BB [[72,12,6]], p = 0.001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| BB [[72,12,6]], p = 0.001 | BP-OSD | 758 | 10.7k | 10.2k | 0.95× | 1.1 | 74% | 98.7% |  |
| BB [[72,12,6]], p = 0.001 | Relay-BP | 1.16k | 16.5k | 14.5k | 0.87× | 1.0 | 72% | 100.0% |  |
| BB [[72,12,6]], p = 0.0001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| BB [[72,12,6]], p = 0.0001 | BP-OSD | 3.26k | 46.5k | 27.4k | 0.59× | 1.0 | 27% | 100.0% |  |
| BB [[72,12,6]], p = 0.0001 | Relay-BP | 2.68k | 38.8k | 31.9k | 0.82× | 1.0 | 80% | 100.0% |  |
| BB [[144,12,12]], p = 0.001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| BB [[144,12,12]], p = 0.001 | BP-OSD | 54.2 | 669 | 773 | 1.2× | 1.3 | 20% | 95.7% |  |
| BB [[144,12,12]], p = 0.001 | Relay-BP | 156 | 2.19k | 2.06k | 0.94× | 1.0 | 4% | 100.0% |  |
| BB [[144,12,12]], p = 0.0001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| BB [[144,12,12]], p = 0.0001 | BP-OSD | 677 | 10k | 3.56k | 0.36× | 1.0 | 58% | 100.0% |  |
| BB [[144,12,12]], p = 0.0001 | Relay-BP | 554 | 8.08k | 7.14k | 0.88× | 1.0 | 71% | 100.0% |  |
| GB [[72,8,10]], p = 0.001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| GB [[72,8,10]], p = 0.001 | BP-OSD | 29.3 | 442 | 866 | 2× | 1.2 | 3% | 90.3% |  |
| GB [[72,8,10]], p = 0.001 | Relay-BP | 45.2 | 953 | 1.34k | 1.4× | 1.0 | 96% | 99.8% |  |
| GB [[72,8,10]], p = 0.0001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| GB [[72,8,10]], p = 0.0001 | BP-OSD | 457 | 7.56k | 5.9k | 0.78× | 1.1 | 51% | 99.8% |  |
| GB [[72,8,10]], p = 0.0001 | Relay-BP | 484 | 7.2k | 9.69k | 1.3× | 1.0 | 84% | 100.0% |  |
| GB [[128,16,8]], p = 0.001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| GB [[128,16,8]], p = 0.001 | BP-OSD | 36.7 | 500 | 910 | 1.8× | 1.2 | 56% | 95.3% |  |
| GB [[128,16,8]], p = 0.001 | Relay-BP | 55.7 | 789 | 1.05k | 1.3× | 1.0 | 3% | 99.9% |  |
| GB [[128,16,8]], p = 0.0001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| GB [[128,16,8]], p = 0.0001 | BP-OSD | 461 | 5.86k | 4.56k | 0.78× | 1.0 | 71% | 100.0% |  |
| GB [[128,16,8]], p = 0.0001 | Relay-BP | 264 | 3.84k | 5.51k | 1.4× | 1.0 | 65% | 100.0% |  |
| RQT [[60,2,6]], p = 0.001 | PyMatching | 880k | 13M | n/a |  |  |  |  |  |
| RQT [[60,2,6]], p = 0.001 | BP-OSD | 747 | 11.2k | 11.7k | 1× | 1.2 | 77% | 95.6% |  |
| RQT [[60,2,6]], p = 0.001 | Relay-BP | 3.26k | 47.7k | 23.4k | 0.49× | 1.0 | 67% | 100.0% |  |
| RQT [[60,2,6]], p = 0.0001 | PyMatching | 3.9M | 52.4M | n/a |  |  |  |  |  |
| RQT [[60,2,6]], p = 0.0001 | BP-OSD | 6.97k | 99.8k | 35.9k | 0.36× | 1.0 | 35% | 99.9% |  |
| RQT [[60,2,6]], p = 0.0001 | Relay-BP | 8.36k | 123k | 62.1k | 0.51× | 1.0 | 0% | 100.0% |  |
| RQT [[108,18,4]], p = 0.001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| RQT [[108,18,4]], p = 0.001 | BP-OSD | 236 | 3.51k | 6.25k | 1.8× | 1.3 | 87% | 92.3% |  |
| RQT [[108,18,4]], p = 0.001 | Relay-BP | 887 | 12.7k | 11k | 0.87× | 1.0 | 78% | 100.0% |  |
| RQT [[108,18,4]], p = 0.0001 | PyMatching | – | – | n/a |  |  |  |  | CPU: not applicable (no matching; hyperedges) |
| RQT [[108,18,4]], p = 0.0001 | BP-OSD | 2.59k | 35.7k | 25.5k | 0.71× | 1.0 | 42% | 99.8% |  |
| RQT [[108,18,4]], p = 0.0001 | Relay-BP | 2.77k | 39.6k | 34.6k | 0.87× | 1.0 | 56% | 100.0% |  |

![Decoder throughput, shots with detection events (log scale), p = 0.001](figures/decoder_throughput_p0.001.png)

![Decoder throughput, shots with detection events (log scale), p = 0.0001](figures/decoder_throughput_p0.0001.png)

### Predecoders and decoders side by side

Every rate here is in simulated shots per second: how fast a simulation could go if this component were the only one. The predecoders are timed on every sampled shot. The decoders are timed only on shots with detection events (the shots they decode without a predecoder), so their rates are divided by the fraction of shots with detection events. The GPU Tier B predecoder is at the GPU engine's 65,536-shot batch, including host↔GPU copies. CPU worker pool rates use all worker cores; GPU rates use the GPU and about one core of the main process. Color shows the algorithm; hatched bars ran on the GPU.

![Predecoder and decoder throughput (log scale), p = 0.001](figures/components_throughput_p0.001.png)

![Predecoder and decoder throughput (log scale), p = 0.0001](figures/components_throughput_p0.0001.png)

## 3. Whole simulations: throughput and where the time goes

Each configuration runs through the real engines of `arqade.sim.ler`. The CPU engine's workers each sample, predecode and decode their own tasks. In the GPU engine, the workers sample the next batch while the main process predecodes the current one on the GPU. The shots Arqade cannot resolve go to CUDA-Q on the GPU (GPU decoder) or to the workers (CPU decoder). GPU-engine batches are sized so a few fit in the budget (65,536 shots, the engine's default, unless the decoder is slow). Tier B's graph is captured for that batch size.

The GPU engine's wall time splits into:
- **Sampling wait:** sampling not hidden behind the previous batch.
- **Host↔GPU copies:** detectors to the GPU, results back, and the plugin's host-side work. CUDA-Q's own copies are inside *GPU decoder*.
- **GPU predecoder**, **GPU decoder:** the CUDA-Q calls.
- **CPU decoders:** handing the unresolved shots to the workers and waiting for them.
- **Main-process host work:** counting errors, statistics, concatenating samples, handing out the next batch.

For the CPU engine the split is the workers' time (summed over workers) in each phase.

### Surface [[25,1,5]], p = 0.001

Coverage 98%, 72 detectors, 433 error mechanisms, 1.91 detection events per shot. Fastest: **CPU engine: PyMatching (CPU)**, 20.8M shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + PyMatching (CPU) | 614k | 0.029× | 2048/task | Predecoding 99% | CPU predecoder (workers) | 19.7 / 20 | 0.2 | 19.3 | 8% |
| CPU engine: PyMatching (CPU) | 20.8M | 1× | 2048/task | Sampling 27%, Predecoding 11%, Decoding 62% | main process (task hand-off) | 13.3 / 20 | 0.9 | 11.9 | 5% |
| CPU engine: Arqade + BP-OSD (CPU) | 242k | 0.012× | 2048/task | Predecoding 39%, Decoding 61% | CPU decoder (workers) | 19.9 / 20 | 0.1 | 19.6 | 6% |
| CPU engine: BP-OSD (CPU) | 185k | 0.0089× | 2048/task | Decoding 100% | CPU decoder (workers) | 19.9 / 20 | 0.1 | 19.6 | 6% |
| CPU engine: Arqade + Relay-BP (CPU) | 472k | 0.023× | 2048/task | Predecoding 77%, Decoding 23% | CPU predecoder (workers) | 19.9 / 20 | 0.2 | 19.4 | 6% |
| CPU engine: Relay-BP (CPU) | 380k | 0.018× | 2048/task | Decoding 100% | CPU decoder (workers) | 19.8 / 20 | 0.1 | 19.5 | 6% |
| GPU engine, Tier A: Arqade + PyMatching (CPU) | 2.05M | 0.098× | 65,536 | Host↔GPU copies 2%, GPU predecoder 83%, CPU decoders 7%, Main-process host work 8% | GPU predecoder | 2.2 / 20 | 1.2 | 0.7 | 77% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 262k | 0.013× | 65,536 | GPU predecoder 12%, CPU decoders 86%, Main-process host work 2% | CPU decoders | 12.2 / 20 | 0.2 | 11.7 | 14% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 686k | 0.033× | 65,536 | Host↔GPU copies 1%, GPU predecoder 29%, CPU decoders 66%, Main-process host work 4% | CPU decoders | 8.2 / 20 | 0.4 | 7.5 | 24% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 268k | 0.013× | 65,536 | GPU predecoder 9%, GPU decoder 89%, Main-process host work 1% | GPU decoder | 1.7 / 20 | 1.3 | 0.1 | 87% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 326k | 0.016× | 65,536 | GPU predecoder 11%, GPU decoder 87%, Main-process host work 1% | GPU decoder | 1.4 / 20 | 1.0 | 0.1 | 87% |
| GPU engine, Tier B: Arqade + PyMatching (CPU) | 4.02M | 0.19× | 65,536 | Host↔GPU copies 5%, GPU predecoder 39%, CPU decoders 38%, Main-process host work 18% | GPU predecoder | 3.1 / 20 | 1.3 | 1.5 | 41% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 285k | 0.014× | 65,536 | Host↔GPU copies 1%, GPU predecoder 3%, CPU decoders 95%, Main-process host work 2% | CPU decoders | 13.2 / 20 | 0.1 | 12.7 | 8% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 908k | 0.044× | 65,536 | Host↔GPU copies 1%, GPU predecoder 8%, CPU decoders 84%, Main-process host work 6% | CPU decoders | 10.1 / 20 | 0.4 | 9.4 | 12% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 286k | 0.014× | 65,536 | GPU predecoder 3%, GPU decoder 96%, Main-process host work 1% | GPU decoder | 1.7 / 20 | 1.3 | 0.1 | 87% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 341k | 0.016× | 65,536 | Sampling wait 3%, Host↔GPU copies 1%, GPU predecoder 3%, GPU decoder 92%, Main-process host work 2% | GPU decoder | 1.5 / 20 | 1.0 | 0.1 | 86% |
| GPU engine: BP-OSD (GPU) | 96.2k | 0.0046× | 65,536 | GPU decoder 99%, Main-process host work 1% | GPU decoder | 1.5 / 20 | 1.2 | 0.0 | 89% |
| GPU engine: Relay-BP (GPU) | 111k | 0.0053× | 65,536 | Sampling wait 1%, GPU decoder 97%, Main-process host work 1% | GPU decoder | 1.4 / 20 | 1.0 | 0.0 | 78% |

![GPU engine time split, Surface [[25,1,5]], p = 0.001](figures/breakdown_surface_code_25-1-5_p0.001.png)

### Surface [[25,1,5]], p = 0.0001

Coverage 100%, 72 detectors, 433 error mechanisms, 0.20 detection events per shot. Fastest: **CPU engine: PyMatching (CPU)**, 30.1M shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + PyMatching (CPU) | 3.66M | 0.12× | 2048/task | Sampling 2%, Predecoding 98% | CPU predecoder (workers) | 19.2 / 20 | 0.5 | 18.4 | 2% |
| CPU engine: PyMatching (CPU) | 30.1M | 1× | 2048/task | Sampling 55%, Predecoding 25%, Decoding 20% | main process (task hand-off) | 10.4 / 20 | 1.0 | 8.9 | 2% |
| CPU engine: Arqade + BP-OSD (CPU) | 3.24M | 0.11× | 2048/task | Sampling 2%, Predecoding 90%, Decoding 8% | CPU predecoder (workers) | 18.6 / 20 | 0.4 | 17.8 | 1% |
| CPU engine: BP-OSD (CPU) | 3.32M | 0.11× | 2048/task | Sampling 2%, Predecoding 1%, Decoding 97% | CPU decoder (workers) | 18.3 / 20 | 0.4 | 17.4 | 2% |
| CPU engine: Arqade + Relay-BP (CPU) | 3.59M | 0.12× | 2048/task | Sampling 2%, Predecoding 96%, Decoding 2% | CPU predecoder (workers) | 19.2 / 20 | 0.5 | 18.5 | 1% |
| CPU engine: Relay-BP (CPU) | 3.25M | 0.11× | 2048/task | Sampling 2%, Predecoding 1%, Decoding 97% | CPU decoder (workers) | 19.3 / 20 | 0.5 | 18.6 | 2% |
| GPU engine, Tier A: Arqade + PyMatching (CPU) | 2.37M | 0.079× | 65,536 | Host↔GPU copies 2%, GPU predecoder 84%, CPU decoders 5%, Main-process host work 9% | GPU predecoder | 2.2 / 20 | 1.2 | 0.7 | 73% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 1.74M | 0.058× | 65,536 | Host↔GPU copies 2%, GPU predecoder 61%, CPU decoders 31%, Main-process host work 6% | GPU predecoder | 2.5 / 20 | 0.9 | 1.5 | 52% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 2.33M | 0.077× | 65,536 | Host↔GPU copies 2%, GPU predecoder 75%, CPU decoders 15%, Main-process host work 8% | GPU predecoder | 2.2 / 20 | 1.1 | 1.0 | 67% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 1.54M | 0.051× | 65,536 | Host↔GPU copies 1%, GPU predecoder 49%, GPU decoder 44%, Main-process host work 6% | GPU predecoder | 1.9 / 20 | 1.2 | 0.4 | 84% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 1.58M | 0.052× | 65,536 | Host↔GPU copies 1%, GPU predecoder 53%, GPU decoder 40%, Main-process host work 6% | GPU predecoder | 1.9 / 20 | 1.1 | 0.4 | 81% |
| GPU engine, Tier B: Arqade + PyMatching (CPU) | 4.08M | 0.14× | 65,536 | Host↔GPU copies 5%, GPU predecoder 37%, CPU decoders 39%, Main-process host work 20% | CPU decoders | 2.6 / 20 | 1.3 | 1.2 | 36% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 2.93M | 0.097× | 65,536 | Host↔GPU copies 3%, GPU predecoder 26%, CPU decoders 57%, Main-process host work 13% | CPU decoders | 3.7 / 20 | 0.9 | 2.5 | 26% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 4.03M | 0.13× | 65,536 | Host↔GPU copies 5%, GPU predecoder 39%, CPU decoders 39%, Main-process host work 17% | CPU decoders | 3.3 / 20 | 1.2 | 1.7 | 40% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 2.16M | 0.072× | 65,536 | Sampling wait 4%, Host↔GPU copies 2%, GPU predecoder 21%, GPU decoder 63%, Main-process host work 10% | GPU decoder | 2.1 / 20 | 1.3 | 0.6 | 77% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 2.11M | 0.07× | 65,536 | Sampling wait 13%, Host↔GPU copies 2%, GPU predecoder 20%, GPU decoder 55%, Main-process host work 10% | GPU decoder | 2.1 / 20 | 1.2 | 0.6 | 69% |
| GPU engine: BP-OSD (GPU) | 852k | 0.028× | 65,536 | Sampling wait 6%, GPU decoder 87%, Main-process host work 8% | GPU decoder | 1.5 / 20 | 1.1 | 0.2 | 54% |
| GPU engine: Relay-BP (GPU) | 911k | 0.03× | 65,536 | Sampling wait 13%, GPU decoder 79%, Main-process host work 8% | GPU decoder | 1.5 / 20 | 1.0 | 0.2 | 52% |

![GPU engine time split, Surface [[25,1,5]], p = 0.0001](figures/breakdown_surface_code_25-1-5_p0.0001.png)

### Surface [[121,1,11]], p = 0.001

Coverage 71%, 720 detectors, 5341 error mechanisms, 20.83 detection events per shot. Fastest: **CPU engine: PyMatching (CPU)**, 3.23M shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + PyMatching (CPU) | 197k | 0.061× | 2048/task | Sampling 1%, Predecoding 97%, Decoding 1% | CPU predecoder (workers) | 20.0 / 20 | 0.1 | 19.8 | 3% |
| CPU engine: PyMatching (CPU) | 3.23M | 1× | 2048/task | Sampling 25%, Predecoding 7%, Decoding 68% | CPU decoder (workers) | 19.4 / 20 | 0.5 | 18.5 | 2% |
| CPU engine: Arqade + BP-OSD (CPU) | 909 | 0.00028× | 69/task | Predecoding 1%, Decoding 99% | CPU decoder (workers) | 19.5 / 20 | 0.0 | 19.3 | 1% |
| CPU engine: BP-OSD (CPU) | 791 | 0.00025× | 20/task | Decoding 100% | CPU decoder (workers) | 17.1 / 20 | 0.0 | 16.6 | 5% |
| CPU engine: Arqade + Relay-BP (CPU) | 12.1k | 0.0038× | 497/task | Predecoding 7%, Decoding 93% | CPU decoder (workers) | 19.9 / 20 | 0.0 | 19.7 | 4% |
| CPU engine: Relay-BP (CPU) | 7.65k | 0.0024× | 162/task | Decoding 100% | CPU decoder (workers) | 19.5 / 20 | 0.0 | 19.2 | 2% |
| GPU engine, Tier A: Arqade + PyMatching (CPU) | 187k | 0.058× | 65,536 | Host↔GPU copies 1%, GPU predecoder 87%, CPU decoders 6%, Main-process host work 6% | GPU predecoder | 2.5 / 20 | 1.1 | 0.7 | 83% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 879 | 0.00027× | 4,100 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 13.8 / 20 | 0.0 | 13.4 | 6% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 10.2k | 0.0032× | 32,780 | GPU predecoder 4%, CPU decoders 95% | CPU decoders | 13.9 / 20 | 0.1 | 13.5 | 6% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 1.15k | 0.00036× | 4,100 | GPU decoder 100% | GPU decoder | 1.8 / 20 | 1.3 | 0.0 | 87% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 4.57k | 0.0014× | 16,400 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.4 / 20 | 1.0 | 0.0 | 93% |
| GPU engine, Tier B: Arqade + PyMatching (CPU) | 399k | 0.12× | 65,536 | Host↔GPU copies 3%, GPU predecoder 71%, CPU decoders 13%, Main-process host work 12% | GPU predecoder | 3.9 / 20 | 1.4 | 1.6 | 70% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 882 | 0.00027× | 4,100 | CPU decoders 100% | CPU decoders | 14.1 / 20 | 0.0 | 13.6 | 5% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 10.9k | 0.0034× | 65,536 | GPU predecoder 2%, CPU decoders 98% | CPU decoders | 14.5 / 20 | 0.0 | 14.2 | 4% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 1.16k | 0.00036× | 4,100 | GPU decoder 100% | GPU decoder | 1.7 / 20 | 1.3 | 0.0 | 96% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 4.85k | 0.0015× | 16,400 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.3 / 20 | 1.0 | 0.0 | 96% |
| GPU engine: BP-OSD (GPU) | 872 | 0.00027× | 2,060 | GPU decoder 100% | GPU decoder | 1.8 / 20 | 1.3 | 0.0 | 93% |
| GPU engine: Relay-BP (GPU) | 2.59k | 0.0008× | 8,200 | GPU decoder 100% | GPU decoder | 1.5 / 20 | 1.0 | 0.0 | 96% |

![GPU engine time split, Surface [[121,1,11]], p = 0.001](figures/breakdown_surface_code_121-1-11_p0.001.png)

### Surface [[121,1,11]], p = 0.0001

Coverage 100%, 720 detectors, 5341 error mechanisms, 2.14 detection events per shot. Fastest: **CPU engine: PyMatching (CPU)**, 6.76M shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + PyMatching (CPU) | 288k | 0.043× | 2048/task | Sampling 2%, Predecoding 98% | CPU predecoder (workers) | 19.8 / 20 | 0.1 | 19.0 | 11% |
| CPU engine: PyMatching (CPU) | 6.76M | 1× | 2048/task | Sampling 55%, Predecoding 18%, Decoding 26% | sampling (CPU workers) | 18.5 / 20 | 0.7 | 17.1 | 3% |
| CPU engine: Arqade + BP-OSD (CPU) | 78.3k | 0.012× | 2048/task | Sampling 1%, Predecoding 31%, Decoding 69% | CPU decoder (workers) | 18.3 / 20 | 0.0 | 17.9 | 2% |
| CPU engine: BP-OSD (CPU) | 33.6k | 0.005× | 873/task | Decoding 100% | CPU decoder (workers) | 18.7 / 20 | 0.0 | 18.3 | 5% |
| CPU engine: Arqade + Relay-BP (CPU) | 250k | 0.037× | 2048/task | Sampling 2%, Predecoding 85%, Decoding 14% | CPU predecoder (workers) | 19.9 / 20 | 0.1 | 19.5 | 2% |
| CPU engine: Relay-BP (CPU) | 48.5k | 0.0072× | 1056/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.6 | 2% |
| GPU engine, Tier A: Arqade + PyMatching (CPU) | 201k | 0.03× | 65,536 | Host↔GPU copies 1%, GPU predecoder 92%, CPU decoders 1%, Main-process host work 6% | GPU predecoder | 1.9 / 20 | 1.2 | 0.4 | 83% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 53.2k | 0.0079× | 65,536 | GPU predecoder 25%, CPU decoders 73%, Main-process host work 2% | CPU decoders | 8.6 / 20 | 0.3 | 7.8 | 27% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 160k | 0.024× | 65,536 | Host↔GPU copies 1%, GPU predecoder 74%, CPU decoders 20%, Main-process host work 5% | GPU predecoder | 3.4 / 20 | 1.0 | 2.0 | 70% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 57.3k | 0.0085× | 65,536 | GPU predecoder 26%, GPU decoder 72%, Main-process host work 2% | GPU decoder | 1.7 / 20 | 1.2 | 0.1 | 86% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 97.6k | 0.014× | 65,536 | Host↔GPU copies 1%, GPU predecoder 47%, GPU decoder 50%, Main-process host work 3% | GPU decoder | 2.0 / 20 | 1.1 | 0.2 | 93% |
| GPU engine, Tier B: Arqade + PyMatching (CPU) | 465k | 0.069× | 65,536 | Host↔GPU copies 3%, GPU predecoder 81%, CPU decoders 2%, Main-process host work 14% | GPU predecoder | 3.2 / 20 | 1.6 | 1.0 | 81% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 62.6k | 0.0093× | 65,536 | GPU predecoder 11%, CPU decoders 87%, Main-process host work 2% | CPU decoders | 9.8 / 20 | 0.2 | 9.2 | 10% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 294k | 0.044× | 65,536 | Host↔GPU copies 2%, GPU predecoder 52%, CPU decoders 37%, Main-process host work 9% | GPU predecoder | 5.6 / 20 | 1.0 | 3.8 | 52% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 68.5k | 0.01× | 65,536 | GPU predecoder 12%, GPU decoder 85%, Main-process host work 2% | GPU decoder | 1.9 / 20 | 1.3 | 0.1 | 96% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 150k | 0.022× | 65,536 | Host↔GPU copies 1%, GPU predecoder 26%, GPU decoder 68%, Main-process host work 5% | GPU decoder | 2.1 / 20 | 1.2 | 0.3 | 92% |
| GPU engine: BP-OSD (GPU) | 9.42k | 0.0014× | 16,400 | GPU decoder 99%, Main-process host work 1% | GPU decoder | 1.4 / 20 | 1.1 | 0.0 | 87% |
| GPU engine: Relay-BP (GPU) | 21.9k | 0.0032× | 32,780 | Sampling wait 1%, GPU decoder 97%, Main-process host work 2% | GPU decoder | 1.4 / 20 | 1.0 | 0.0 | 69% |

![GPU engine time split, Surface [[121,1,11]], p = 0.0001](figures/breakdown_surface_code_121-1-11_p0.0001.png)

### Color [[37,1,7]], p = 0.001

Coverage 77%, 144 detectors, 1045 error mechanisms, 6.60 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (CPU)**, 18.3k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 4.67k | 0.26× | 327/task | Predecoding 3%, Decoding 97% | CPU decoder (workers) | 19.8 / 20 | 0.0 | 19.5 | 7% |
| CPU engine: BP-OSD (CPU) | 3.72k | 0.2× | 89/task | Decoding 100% | CPU decoder (workers) | 19.1 / 20 | 0.0 | 18.6 | 7% |
| CPU engine: Arqade + Relay-BP (CPU) | 17.8k | 0.98× | 861/task | Predecoding 12%, Decoding 88% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.2 | 4% |
| CPU engine: Relay-BP (CPU) | 14.6k | 0.8× | 285/task | Decoding 100% | CPU decoder (workers) | 19.8 / 20 | 0.0 | 19.5 | 2% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 4.83k | 0.26× | 32,780 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 15.5 / 20 | 0.0 | 15.1 | 4% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 17.7k | 0.97× | 65,536 | GPU predecoder 3%, CPU decoders 96% | CPU decoders | 15.1 / 20 | 0.0 | 14.7 | 4% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 9.19k | 0.5× | 32,780 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.6 / 20 | 1.2 | 0.0 | 90% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 15.6k | 0.85× | 65,536 | GPU predecoder 3%, GPU decoder 97% | GPU decoder | 1.5 / 20 | 1.0 | 0.0 | 96% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 4.82k | 0.26× | 32,780 | CPU decoders 100% | CPU decoders | 15.6 / 20 | 0.0 | 15.1 | 2% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 18.3k | 1× | 65,536 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 15.5 / 20 | 0.0 | 15.2 | 4% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 9.28k | 0.51× | 32,780 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.6 / 20 | 1.2 | 0.0 | 96% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 16.3k | 0.89× | 65,536 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.4 / 20 | 1.0 | 0.0 | 96% |
| GPU engine: BP-OSD (GPU) | 6.25k | 0.34× | 8,200 | GPU decoder 100% | GPU decoder | 1.6 / 20 | 1.2 | 0.0 | 83% |
| GPU engine: Relay-BP (GPU) | 10.1k | 0.55× | 16,400 | GPU decoder 99% | GPU decoder | 1.3 / 20 | 1.0 | 0.0 | 90% |

![GPU engine time split, Color [[37,1,7]], p = 0.001](figures/breakdown_color_code_37-1-7_p0.001.png)

### Color [[37,1,7]], p = 0.0001

Coverage 99%, 144 detectors, 1045 error mechanisms, 0.69 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (CPU)**, 450k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 143k | 0.32× | 2048/task | Predecoding 26%, Decoding 74% | CPU decoder (workers) | 19.1 / 20 | 0.1 | 18.2 | 9% |
| CPU engine: BP-OSD (CPU) | 113k | 0.25× | 2048/task | Decoding 100% | CPU decoder (workers) | 19.4 / 20 | 0.0 | 18.8 | 4% |
| CPU engine: Arqade + Relay-BP (CPU) | 399k | 0.89× | 2048/task | Sampling 1%, Predecoding 69%, Decoding 31% | CPU predecoder (workers) | 19.5 / 20 | 0.1 | 18.9 | 4% |
| CPU engine: Relay-BP (CPU) | 219k | 0.49× | 2048/task | Decoding 100% | CPU decoder (workers) | 19.9 / 20 | 0.1 | 19.1 | 7% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 114k | 0.25× | 65,536 | GPU predecoder 21%, CPU decoders 78%, Main-process host work 1% | CPU decoders | 10.6 / 20 | 0.3 | 9.7 | 27% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 284k | 0.63× | 65,536 | GPU predecoder 55%, CPU decoders 43%, Main-process host work 2% | GPU predecoder | 5.5 / 20 | 0.6 | 4.4 | 56% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 181k | 0.4× | 65,536 | GPU predecoder 31%, GPU decoder 68%, Main-process host work 1% | GPU decoder | 1.7 / 20 | 1.2 | 0.1 | 89% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 222k | 0.49× | 65,536 | GPU predecoder 37%, GPU decoder 61%, Main-process host work 1% | GPU decoder | 1.5 / 20 | 1.0 | 0.1 | 92% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 130k | 0.29× | 65,536 | GPU predecoder 7%, CPU decoders 91%, Main-process host work 1% | CPU decoders | 11.9 / 20 | 0.1 | 11.0 | 11% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 450k | 1× | 65,536 | Host↔GPU copies 1%, GPU predecoder 24%, CPU decoders 70%, Main-process host work 5% | CPU decoders | 8.9 / 20 | 0.5 | 7.1 | 23% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 224k | 0.5× | 65,536 | GPU predecoder 12%, GPU decoder 85%, Main-process host work 2% | GPU decoder | 2.6 / 20 | 1.2 | 0.1 | 90% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 281k | 0.62× | 65,536 | GPU predecoder 15%, GPU decoder 82%, Main-process host work 2% | GPU decoder | 2.4 / 20 | 1.1 | 0.1 | 90% |
| GPU engine: BP-OSD (GPU) | 104k | 0.23× | 65,536 | GPU decoder 98%, Main-process host work 2% | GPU decoder | 2.3 / 20 | 1.1 | 0.0 | 72% |
| GPU engine: Relay-BP (GPU) | 131k | 0.29× | 65,536 | Sampling wait 1%, GPU decoder 97%, Main-process host work 2% | GPU decoder | 2.2 / 20 | 1.0 | 0.1 | 83% |

![GPU engine time split, Color [[37,1,7]], p = 0.0001](figures/breakdown_color_code_37-1-7_p0.0001.png)

### Color [[91,1,11]], p = 0.001

Coverage 40%, 540 detectors, 4381 error mechanisms, 26.94 detection events per shot. Fastest: **CPU engine: Arqade + Relay-BP (CPU)**, 1.08k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 237 | 0.22× | 8/task | Decoding 100% | CPU decoder (workers) | 17.1 / 20 | 0.0 | 16.7 | 1% |
| CPU engine: BP-OSD (CPU) | 225 | 0.21× | 8/task | Decoding 100% | CPU decoder (workers) | 18.6 / 20 | 0.0 | 18.2 | 1% |
| CPU engine: Arqade + Relay-BP (CPU) | 1.08k | 1× | 39/task | Predecoding 1%, Decoding 99% | CPU decoder (workers) | 19.0 / 20 | 0.0 | 18.6 | 1% |
| CPU engine: Relay-BP (CPU) | 1.01k | 0.93× | 24/task | Decoding 100% | CPU decoder (workers) | 17.8 / 20 | 0.0 | 17.4 | 1% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 204 | 0.19× | 1,040 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 13.9 / 20 | 0.0 | 13.5 | 1% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 1.02k | 0.95× | 4,100 | GPU predecoder 2%, CPU decoders 98% | CPU decoders | 14.0 / 20 | 0.0 | 13.6 | 1% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 363 | 0.34× | 1,040 | GPU predecoder 1%, GPU decoder 98% | GPU decoder | 1.6 / 20 | 1.3 | 0.0 | 92% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 719 | 0.67× | 2,060 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.3 / 20 | 1.0 | 0.0 | 96% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 199 | 0.18× | 1,040 | CPU decoders 100% | CPU decoders | 13.6 / 20 | 0.0 | 13.3 | 1% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 1.01k | 0.93× | 4,100 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 14.1 / 20 | 0.0 | 13.8 | 1% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 360 | 0.34× | 1,040 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.7 / 20 | 1.3 | 0.0 | 96% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 706 | 0.66× | 2,060 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.4 / 20 | 1.0 | 0.0 | 96% |
| GPU engine: BP-OSD (GPU) | 322 | 0.3× | 1,040 | GPU decoder 100% | GPU decoder | 1.7 / 20 | 1.3 | 0.0 | 96% |
| GPU engine: Relay-BP (GPU) | 649 | 0.6× | 2,060 | GPU decoder 100% | GPU decoder | 1.5 / 20 | 1.0 | 0.0 | 94% |

![GPU engine time split, Color [[91,1,11]], p = 0.001](figures/breakdown_color_code_91-1-11_p0.001.png)

### Color [[91,1,11]], p = 0.0001

Coverage 97%, 540 detectors, 4381 error mechanisms, 2.82 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (CPU)**, 58.7k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 8.39k | 0.14× | 1546/task | Predecoding 8%, Decoding 91% | CPU decoder (workers) | 19.6 / 20 | 0.0 | 19.3 | 4% |
| CPU engine: BP-OSD (CPU) | 7.65k | 0.13× | 166/task | Decoding 100% | CPU decoder (workers) | 18.3 / 20 | 0.0 | 17.8 | 2% |
| CPU engine: Arqade + Relay-BP (CPU) | 55.9k | 0.95× | 2048/task | Predecoding 42%, Decoding 57% | CPU decoder (workers) | 19.7 / 20 | 0.0 | 19.4 | 2% |
| CPU engine: Relay-BP (CPU) | 17.5k | 0.3× | 376/task | Decoding 100% | CPU decoder (workers) | 19.6 / 20 | 0.0 | 19.2 | 2% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 9.42k | 0.16× | 65,536 | GPU predecoder 8%, CPU decoders 92% | CPU decoders | 12.7 / 20 | 0.1 | 12.3 | 4% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 44.3k | 0.76× | 65,536 | GPU predecoder 36%, CPU decoders 62%, Main-process host work 1% | CPU decoders | 8.7 / 20 | 0.4 | 7.8 | 30% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 14.9k | 0.25× | 65,536 | GPU predecoder 12%, GPU decoder 88% | GPU decoder | 1.6 / 20 | 1.2 | 0.0 | 88% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 33k | 0.56× | 65,536 | GPU predecoder 26%, GPU decoder 73%, Main-process host work 1% | GPU decoder | 1.5 / 20 | 1.0 | 0.1 | 95% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 11.1k | 0.19× | 65,536 | GPU predecoder 4%, CPU decoders 96% | CPU decoders | 15.5 / 20 | 0.1 | 14.7 | 8% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 58.7k | 1× | 65,536 | GPU predecoder 17%, CPU decoders 81%, Main-process host work 2% | CPU decoders | 10.9 / 20 | 0.3 | 10.2 | 30% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 16.2k | 0.28× | 65,536 | GPU predecoder 5%, GPU decoder 95% | GPU decoder | 1.6 / 20 | 1.3 | 0.0 | 96% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 40.5k | 0.69× | 65,536 | GPU predecoder 12%, GPU decoder 86%, Main-process host work 1% | GPU decoder | 1.5 / 20 | 1.0 | 0.1 | 96% |
| GPU engine: BP-OSD (GPU) | 7.19k | 0.12× | 16,400 | GPU decoder 99% | GPU decoder | 1.5 / 20 | 1.1 | 0.0 | 84% |
| GPU engine: Relay-BP (GPU) | 12.2k | 0.21× | 32,780 | Sampling wait 1%, GPU decoder 99%, Main-process host work 1% | GPU decoder | 1.4 / 20 | 1.0 | 0.0 | 86% |

![GPU engine time split, Color [[91,1,11]], p = 0.0001](figures/breakdown_color_code_91-1-11_p0.0001.png)

### BB [[72,12,6]], p = 0.001

Coverage 69%, 252 detectors, 2772 error mechanisms, 14.14 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (GPU)**, 31.3k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 15.1k | 0.48× | 624/task | Predecoding 8%, Decoding 92% | CPU decoder (workers) | 19.4 / 20 | 0.0 | 19.2 | 3% |
| CPU engine: BP-OSD (CPU) | 10.1k | 0.32× | 228/task | Decoding 100% | CPU decoder (workers) | 19.3 / 20 | 0.0 | 19.0 | 1% |
| CPU engine: Arqade + Relay-BP (CPU) | 28.5k | 0.91× | 888/task | Predecoding 14%, Decoding 86% | CPU decoder (workers) | 19.9 / 20 | 0.0 | 19.3 | 9% |
| CPU engine: Relay-BP (CPU) | 16k | 0.51× | 348/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.7 | 2% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 14.7k | 0.47× | 65,536 | GPU predecoder 4%, CPU decoders 96% | CPU decoders | 14.4 / 20 | 0.0 | 14.2 | 7% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 28.8k | 0.92× | 65,536 | GPU predecoder 7%, CPU decoders 92% | CPU decoders | 15.2 / 20 | 0.1 | 14.7 | 10% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 19.6k | 0.63× | 65,536 | GPU predecoder 5%, GPU decoder 95% | GPU decoder | 1.5 / 20 | 1.1 | 0.0 | 81% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 28.8k | 0.92× | 65,536 | GPU predecoder 7%, GPU decoder 92% | GPU decoder | 1.7 / 20 | 1.0 | 0.0 | 94% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 14.9k | 0.48× | 65,536 | GPU predecoder 2%, CPU decoders 98% | CPU decoders | 14.8 / 20 | 0.0 | 14.3 | 6% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 29.2k | 0.93× | 65,536 | GPU predecoder 3%, CPU decoders 96% | CPU decoders | 15.6 / 20 | 0.1 | 15.1 | 8% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 20k | 0.64× | 65,536 | GPU predecoder 2%, GPU decoder 98% | GPU decoder | 1.7 / 20 | 1.1 | 0.0 | 89% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 31.3k | 1× | 65,536 | GPU predecoder 3%, GPU decoder 96% | GPU decoder | 1.5 / 20 | 1.0 | 0.0 | 86% |
| GPU engine: BP-OSD (GPU) | 10.4k | 0.33× | 16,400 | Sampling wait 1%, GPU decoder 99% | GPU decoder | 1.3 / 20 | 1.1 | 0.0 | 88% |
| GPU engine: Relay-BP (GPU) | 14.9k | 0.48× | 32,780 | GPU decoder 99% | GPU decoder | 1.3 / 20 | 1.0 | 0.0 | 80% |

![GPU engine time split, BB [[72,12,6]], p = 0.001](figures/breakdown_bb_code_72-12-6_p0.001.png)

### BB [[72,12,6]], p = 0.0001

Coverage 100%, 252 detectors, 2772 error mechanisms, 1.49 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (GPU)**, 649k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 431k | 0.66× | 2048/task | Sampling 1%, Predecoding 85%, Decoding 14% | CPU predecoder (workers) | 19.6 / 20 | 0.1 | 19.2 | 3% |
| CPU engine: BP-OSD (CPU) | 105k | 0.16× | 2048/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.7 | 1% |
| CPU engine: Arqade + Relay-BP (CPU) | 438k | 0.68× | 2048/task | Sampling 1%, Predecoding 87%, Decoding 12% | CPU predecoder (workers) | 19.8 / 20 | 0.2 | 19.4 | 1% |
| CPU engine: Relay-BP (CPU) | 88k | 0.14× | 1896/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.6 | 4% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 288k | 0.44× | 65,536 | Host↔GPU copies 1%, GPU predecoder 68%, CPU decoders 27%, Main-process host work 4% | GPU predecoder | 3.4 / 20 | 0.9 | 2.2 | 59% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 331k | 0.51× | 65,536 | Host↔GPU copies 1%, GPU predecoder 78%, CPU decoders 17%, Main-process host work 4% | GPU predecoder | 3.5 / 20 | 1.0 | 2.3 | 80% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 241k | 0.37× | 65,536 | Host↔GPU copies 1%, GPU predecoder 58%, GPU decoder 38%, Main-process host work 3% | GPU predecoder | 1.8 / 20 | 1.1 | 0.2 | 88% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 347k | 0.53× | 65,536 | Host↔GPU copies 1%, GPU predecoder 82%, GPU decoder 13%, Main-process host work 4% | GPU predecoder | 1.9 / 20 | 1.1 | 0.4 | 89% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 470k | 0.72× | 65,536 | Host↔GPU copies 1%, GPU predecoder 48%, CPU decoders 44%, Main-process host work 6% | GPU predecoder | 4.9 / 20 | 0.9 | 3.6 | 39% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 577k | 0.89× | 65,536 | Host↔GPU copies 1%, GPU predecoder 61%, CPU decoders 30%, Main-process host work 8% | GPU predecoder | 6.1 / 20 | 1.1 | 4.0 | 63% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 382k | 0.59× | 65,536 | Host↔GPU copies 1%, GPU predecoder 39%, GPU decoder 55%, Main-process host work 5% | GPU decoder | 2.1 / 20 | 1.2 | 0.4 | 86% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 649k | 1× | 65,536 | Host↔GPU copies 1%, GPU predecoder 66%, GPU decoder 25%, Main-process host work 8% | GPU predecoder | 2.4 / 20 | 1.4 | 0.7 | 82% |
| GPU engine: BP-OSD (GPU) | 59.7k | 0.092× | 65,536 | Sampling wait 2%, GPU decoder 97%, Main-process host work 2% | GPU decoder | 1.3 / 20 | 1.0 | 0.0 | 66% |
| GPU engine: Relay-BP (GPU) | 76.7k | 0.12× | 65,536 | Sampling wait 2%, GPU decoder 96%, Main-process host work 2% | GPU decoder | 1.2 / 20 | 1.0 | 0.1 | 68% |

![GPU engine time split, BB [[72,12,6]], p = 0.0001](figures/breakdown_bb_code_72-12-6_p0.0001.png)

### BB [[144,12,12]], p = 0.001

Coverage 23%, 936 detectors, 11160 error mechanisms, 53.65 detection events per shot. Fastest: **CPU engine: Arqade + Relay-BP (CPU)**, 2.52k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 618 | 0.25× | 20/task | Predecoding 1%, Decoding 99% | CPU decoder (workers) | 16.3 / 20 | 0.0 | 16.0 | 0% |
| CPU engine: BP-OSD (CPU) | 513 | 0.2× | 16/task | Decoding 100% | CPU decoder (workers) | 15.9 / 20 | 0.0 | 15.5 | 0% |
| CPU engine: Arqade + Relay-BP (CPU) | 2.52k | 1× | 59/task | Predecoding 3%, Decoding 97% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.7 | 1% |
| CPU engine: Relay-BP (CPU) | 2.19k | 0.87× | 46/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.8 | 1% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 614 | 0.24× | 2,060 | GPU predecoder 2%, CPU decoders 98% | CPU decoders | 13.9 / 20 | 0.0 | 13.8 | 0% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 2.23k | 0.88× | 4,100 | GPU predecoder 4%, CPU decoders 96% | CPU decoders | 15.3 / 20 | 0.0 | 15.2 | 1% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 783 | 0.31× | 2,060 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.4 / 20 | 1.3 | 0.0 | 88% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 1.88k | 0.75× | 4,100 | GPU predecoder 2%, GPU decoder 98% | GPU decoder | 1.1 / 20 | 1.0 | 0.0 | 91% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 562 | 0.22× | 2,060 | CPU decoders 100% | CPU decoders | 12.6 / 20 | 0.0 | 12.5 | 0% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 2.18k | 0.86× | 4,100 | GPU predecoder 2%, CPU decoders 98% | CPU decoders | 15.2 / 20 | 0.0 | 15.0 | 0% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 790 | 0.31× | 2,060 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.4 / 20 | 1.3 | 0.0 | 88% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 2.23k | 0.89× | 4,100 | GPU predecoder 2%, GPU decoder 98% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 77% |
| GPU engine: BP-OSD (GPU) | 560 | 0.22× | 1,040 | GPU decoder 100% | GPU decoder | 1.4 / 20 | 1.3 | 0.0 | 89% |
| GPU engine: Relay-BP (GPU) | 1.88k | 0.75× | 4,100 | GPU decoder 99% | GPU decoder | 1.1 / 20 | 1.0 | 0.0 | 96% |

![GPU engine time split, BB [[144,12,12]], p = 0.001](figures/breakdown_bb_code_144-12-12_p0.001.png)

### BB [[144,12,12]], p = 0.0001

Coverage 98%, 936 detectors, 11160 error mechanisms, 5.67 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (GPU)**, 103k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 67.8k | 0.66× | 2045/task | Sampling 1%, Predecoding 60%, Decoding 39% | CPU predecoder (workers) | 19.2 / 20 | 0.0 | 19.0 | 0% |
| CPU engine: BP-OSD (CPU) | 10.6k | 0.1× | 231/task | Decoding 100% | CPU decoder (workers) | 18.7 / 20 | 0.0 | 18.6 | 0% |
| CPU engine: Arqade + Relay-BP (CPU) | 74.8k | 0.73× | 1971/task | Sampling 1%, Predecoding 64%, Decoding 35% | CPU predecoder (workers) | 20.0 / 20 | 0.0 | 19.9 | 0% |
| CPU engine: Relay-BP (CPU) | 8.92k | 0.087× | 189/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.8 | 0% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 51.2k | 0.5× | 65,536 | GPU predecoder 47%, CPU decoders 50%, Main-process host work 2% | CPU decoders | 5.3 / 20 | 0.6 | 4.6 | 28% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 65.5k | 0.64× | 65,536 | GPU predecoder 61%, CPU decoders 36%, Main-process host work 3% | GPU predecoder | 6.5 / 20 | 0.7 | 5.6 | 96% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 40.4k | 0.39× | 65,536 | GPU predecoder 37%, GPU decoder 61%, Main-process host work 2% | GPU decoder | 1.3 / 20 | 1.1 | 0.1 | 94% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 68.1k | 0.66× | 65,536 | Host↔GPU copies 1%, GPU predecoder 62%, GPU decoder 34%, Main-process host work 3% | GPU predecoder | 1.5 / 20 | 1.1 | 0.2 | 92% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 70.9k | 0.69× | 65,536 | Host↔GPU copies 1%, GPU predecoder 29%, CPU decoders 67%, Main-process host work 3% | CPU decoders | 7.3 / 20 | 0.5 | 6.6 | 26% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 98.3k | 0.95× | 65,536 | Host↔GPU copies 1%, GPU predecoder 41%, CPU decoders 54%, Main-process host work 4% | CPU decoders | 9.3 / 20 | 0.7 | 8.5 | 16% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 50.6k | 0.49× | 65,536 | GPU predecoder 21%, GPU decoder 76%, Main-process host work 2% | GPU decoder | 1.4 / 20 | 1.1 | 0.2 | 92% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 103k | 1× | 65,536 | Host↔GPU copies 1%, GPU predecoder 43%, GPU decoder 52%, Main-process host work 4% | GPU decoder | 1.7 / 20 | 1.2 | 0.3 | 91% |
| GPU engine: BP-OSD (GPU) | 4.24k | 0.041× | 8,200 | Sampling wait 1%, GPU decoder 99% | GPU decoder | 1.1 / 20 | 1.0 | 0.0 | 80% |
| GPU engine: Relay-BP (GPU) | 8.48k | 0.082× | 16,400 | Sampling wait 1%, GPU decoder 98%, Main-process host work 1% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 55% |

![GPU engine time split, BB [[144,12,12]], p = 0.0001](figures/breakdown_bb_code_144-12-12_p0.0001.png)

### GB [[72,8,10]], p = 0.001

Coverage 20%, 396 detectors, 5832 error mechanisms, 36.56 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (GPU)**, 1.15k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 375 | 0.33× | 10/task | Predecoding 1%, Decoding 99% | CPU decoder (workers) | 16.6 / 20 | 0.0 | 16.4 | 1% |
| CPU engine: BP-OSD (CPU) | 332 | 0.29× | 8/task | Decoding 100% | CPU decoder (workers) | 14.5 / 20 | 0.0 | 14.3 | 0% |
| CPU engine: Arqade + Relay-BP (CPU) | 717 | 0.62× | 16/task | Predecoding 3%, Decoding 97% | CPU decoder (workers) | 13.3 / 20 | 0.0 | 13.2 | 0% |
| CPU engine: Relay-BP (CPU) | 576 | 0.5× | 13/task | Decoding 100% | CPU decoder (workers) | 11.6 / 20 | 0.0 | 11.5 | 0% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 304 | 0.26× | 1,040 | GPU predecoder 4%, CPU decoders 96% | CPU decoders | 11.8 / 20 | 0.0 | 11.6 | 0% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 690 | 0.6× | 2,060 | GPU predecoder 4%, CPU decoders 96% | CPU decoders | 11.0 / 20 | 0.0 | 10.8 | 0% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 849 | 0.74× | 2,060 | GPU predecoder 3%, GPU decoder 97% | GPU decoder | 1.3 / 20 | 1.2 | 0.0 | 90% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 1.13k | 0.98× | 4,100 | GPU predecoder 2%, GPU decoder 98% | GPU decoder | 1.1 / 20 | 1.0 | 0.0 | 92% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 308 | 0.27× | 1,040 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 11.9 / 20 | 0.0 | 11.7 | 3% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 677 | 0.59× | 2,060 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 10.5 / 20 | 0.0 | 10.3 | 2% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 867 | 0.75× | 2,060 | GPU predecoder 2%, GPU decoder 98% | GPU decoder | 1.3 / 20 | 1.2 | 0.0 | 89% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 1.15k | 1× | 4,100 | GPU predecoder 2%, GPU decoder 98% | GPU decoder | 1.1 / 20 | 1.0 | 0.0 | 94% |
| GPU engine: BP-OSD (GPU) | 851 | 0.74× | 2,060 | GPU decoder 100% | GPU decoder | 1.3 / 20 | 1.2 | 0.0 | 96% |
| GPU engine: Relay-BP (GPU) | 868 | 0.75× | 2,060 | GPU decoder 100% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 91% |

![GPU engine time split, GB [[72,8,10]], p = 0.001](figures/breakdown_gb_code_72-8-10_p0.001.png)

### GB [[72,8,10]], p = 0.0001

Coverage 97%, 396 detectors, 5832 error mechanisms, 4.01 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (CPU)**, 61.5k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 32.4k | 0.53× | 1033/task | Predecoding 56%, Decoding 44% | CPU predecoder (workers) | 18.4 / 20 | 0.0 | 18.3 | 0% |
| CPU engine: BP-OSD (CPU) | 10.2k | 0.17× | 203/task | Decoding 100% | CPU decoder (workers) | 18.0 / 20 | 0.0 | 17.8 | 0% |
| CPU engine: Arqade + Relay-BP (CPU) | 42.5k | 0.69× | 1047/task | Predecoding 66%, Decoding 33% | CPU predecoder (workers) | 20.0 / 20 | 0.0 | 19.8 | 0% |
| CPU engine: Relay-BP (CPU) | 10.3k | 0.17× | 215/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.8 | 0% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 29.4k | 0.48× | 65,536 | GPU predecoder 33%, CPU decoders 66%, Main-process host work 1% | CPU decoders | 6.9 / 20 | 0.4 | 6.4 | 34% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 43.9k | 0.71× | 65,536 | GPU predecoder 50%, CPU decoders 49%, Main-process host work 1% | GPU predecoder | 6.9 / 20 | 0.5 | 6.2 | 44% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 42.2k | 0.69× | 65,536 | GPU predecoder 49%, GPU decoder 50%, Main-process host work 1% | GPU decoder | 1.3 / 20 | 1.1 | 0.1 | 93% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 44.1k | 0.72× | 65,536 | GPU predecoder 50%, GPU decoder 49%, Main-process host work 1% | GPU predecoder | 1.3 / 20 | 1.0 | 0.1 | 95% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 37.8k | 0.62× | 65,536 | GPU predecoder 19%, CPU decoders 80%, Main-process host work 1% | CPU decoders | 8.7 / 20 | 0.2 | 8.4 | 14% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 61.5k | 1× | 65,536 | GPU predecoder 30%, CPU decoders 68%, Main-process host work 1% | CPU decoders | 9.3 / 20 | 0.4 | 8.8 | 17% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 58k | 0.94× | 65,536 | GPU predecoder 29%, GPU decoder 70%, Main-process host work 1% | GPU decoder | 1.3 / 20 | 1.1 | 0.1 | 90% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 60.6k | 0.99× | 65,536 | GPU predecoder 30%, GPU decoder 69%, Main-process host work 1% | GPU decoder | 1.4 / 20 | 1.1 | 0.1 | 95% |
| GPU engine: BP-OSD (GPU) | 8.22k | 0.13× | 16,400 | Sampling wait 1%, GPU decoder 99% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 94% |
| GPU engine: Relay-BP (GPU) | 14.2k | 0.23× | 32,780 | Sampling wait 1%, GPU decoder 99%, Main-process host work 1% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 83% |

![GPU engine time split, GB [[72,8,10]], p = 0.0001](figures/breakdown_gb_code_72-8-10_p0.0001.png)

### GB [[128,16,8]], p = 0.001

Coverage 11%, 576 detectors, 8312 error mechanisms, 53.53 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + BP-OSD (GPU)**, 854 shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 452 | 0.53× | 12/task | Predecoding 1%, Decoding 99% | CPU decoder (workers) | 17.2 / 20 | 0.0 | 17.0 | 0% |
| CPU engine: BP-OSD (CPU) | 402 | 0.47× | 10/task | Decoding 100% | CPU decoder (workers) | 15.9 / 20 | 0.0 | 15.6 | 0% |
| CPU engine: Arqade + Relay-BP (CPU) | 670 | 0.78× | 18/task | Predecoding 2%, Decoding 98% | CPU decoder (workers) | 15.9 / 20 | 0.0 | 15.7 | 0% |
| CPU engine: Relay-BP (CPU) | 630 | 0.74× | 16/task | Decoding 100% | CPU decoder (workers) | 15.3 / 20 | 0.0 | 15.1 | 0% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 336 | 0.39× | 1,040 | GPU predecoder 3%, CPU decoders 97% | CPU decoders | 11.8 / 20 | 0.0 | 11.6 | 0% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 609 | 0.71× | 2,060 | GPU predecoder 3%, CPU decoders 97% | CPU decoders | 13.0 / 20 | 0.0 | 12.8 | 0% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 836 | 0.98× | 2,060 | GPU predecoder 3%, GPU decoder 97% | GPU decoder | 1.3 / 20 | 1.2 | 0.0 | 96% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 682 | 0.8× | 2,060 | GPU predecoder 2%, GPU decoder 98% | GPU decoder | 1.1 / 20 | 1.0 | 0.0 | 91% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 330 | 0.39× | 1,040 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 11.6 / 20 | 0.0 | 11.4 | 0% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 618 | 0.72× | 2,060 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 12.8 / 20 | 0.0 | 12.7 | 0% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 854 | 1× | 2,060 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.3 / 20 | 1.2 | 0.0 | 88% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 706 | 0.83× | 2,060 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 96% |
| GPU engine: BP-OSD (GPU) | 814 | 0.95× | 2,060 | GPU decoder 100% | GPU decoder | 1.3 / 20 | 1.2 | 0.0 | 86% |
| GPU engine: Relay-BP (GPU) | 671 | 0.79× | 2,060 | GPU decoder 100% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 84% |

![GPU engine time split, GB [[128,16,8]], p = 0.001](figures/breakdown_gb_code_128-16-8_p0.001.png)

### GB [[128,16,8]], p = 0.0001

Coverage 96%, 576 detectors, 8312 error mechanisms, 5.89 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (GPU)**, 47.2k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 33.7k | 0.71× | 1011/task | Predecoding 54%, Decoding 46% | CPU predecoder (workers) | 18.7 / 20 | 0.0 | 18.5 | 0% |
| CPU engine: BP-OSD (CPU) | 7.02k | 0.15× | 173/task | Decoding 100% | CPU decoder (workers) | 19.2 / 20 | 0.0 | 19.0 | 0% |
| CPU engine: Arqade + Relay-BP (CPU) | 31.2k | 0.66× | 842/task | Predecoding 48%, Decoding 52% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.8 | 0% |
| CPU engine: Relay-BP (CPU) | 4.66k | 0.099× | 99/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.8 | 0% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 27.5k | 0.58× | 65,536 | GPU predecoder 48%, CPU decoders 51%, Main-process host work 1% | CPU decoders | 7.3 / 20 | 0.5 | 6.6 | 52% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 27.7k | 0.59× | 65,536 | GPU predecoder 45%, CPU decoders 54%, Main-process host work 1% | CPU decoders | 8.6 / 20 | 0.5 | 8.0 | 40% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 31.4k | 0.66× | 65,536 | GPU predecoder 53%, GPU decoder 46%, Main-process host work 1% | GPU predecoder | 1.3 / 20 | 1.0 | 0.1 | 84% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 33.7k | 0.71× | 65,536 | GPU predecoder 56%, GPU decoder 43%, Main-process host work 1% | GPU predecoder | 1.3 / 20 | 1.0 | 0.1 | 92% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 37.6k | 0.8× | 65,536 | GPU predecoder 27%, CPU decoders 72%, Main-process host work 1% | CPU decoders | 9.4 / 20 | 0.3 | 8.9 | 35% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 37.8k | 0.8× | 65,536 | GPU predecoder 27%, CPU decoders 71%, Main-process host work 1% | CPU decoders | 11.4 / 20 | 0.3 | 10.8 | 37% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 44.8k | 0.95× | 65,536 | GPU predecoder 32%, GPU decoder 67%, Main-process host work 1% | GPU decoder | 1.4 / 20 | 1.1 | 0.1 | 87% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 47.2k | 1× | 65,536 | GPU predecoder 34%, GPU decoder 65%, Main-process host work 1% | GPU decoder | 1.4 / 20 | 1.1 | 0.1 | 93% |
| GPU engine: BP-OSD (GPU) | 5.94k | 0.13× | 8,200 | Sampling wait 1%, GPU decoder 99% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 69% |
| GPU engine: Relay-BP (GPU) | 6.85k | 0.15× | 16,400 | Sampling wait 1%, GPU decoder 99% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 83% |

![GPU engine time split, GB [[128,16,8]], p = 0.0001](figures/breakdown_gb_code_128-16-8_p0.0001.png)

### RQT [[60,2,6]], p = 0.001

Coverage 82%, 210 detectors, 1500 error mechanisms, 8.26 detection events per shot. Fastest: **CPU engine: PyMatching (CPU)**, 8.19M shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + PyMatching (CPU) | 337k | 0.041× | 2048/task | Sampling 1%, Predecoding 98%, Decoding 1% | CPU predecoder (workers) | 19.9 / 20 | 0.1 | 19.7 | 0% |
| CPU engine: PyMatching (CPU) | 8.19M | 1× | 2048/task | Sampling 21%, Predecoding 6%, Decoding 73% | CPU decoder (workers) | 18.1 / 20 | 0.7 | 17.2 | 0% |
| CPU engine: Arqade + BP-OSD (CPU) | 11.4k | 0.0014× | 1041/task | Predecoding 4%, Decoding 96% | CPU decoder (workers) | 19.8 / 20 | 0.0 | 19.7 | 0% |
| CPU engine: BP-OSD (CPU) | 10.6k | 0.0013× | 227/task | Decoding 100% | CPU decoder (workers) | 19.1 / 20 | 0.0 | 19.0 | 0% |
| CPU engine: Arqade + Relay-BP (CPU) | 76.5k | 0.0093× | 2048/task | Predecoding 24%, Decoding 76% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.8 | 0% |
| CPU engine: Relay-BP (CPU) | 46.9k | 0.0057× | 990/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.8 | 0% |
| GPU engine, Tier A: Arqade + PyMatching (CPU) | 725k | 0.089× | 65,536 | Host↔GPU copies 1%, GPU predecoder 80%, CPU decoders 11%, Main-process host work 8% | GPU predecoder | 2.4 / 20 | 1.2 | 1.0 | 77% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 11.7k | 0.0014× | 65,536 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 15.1 / 20 | 0.0 | 14.9 | 3% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 76.4k | 0.0093× | 65,536 | GPU predecoder 8%, CPU decoders 91%, Main-process host work 1% | CPU decoders | 13.7 / 20 | 0.1 | 13.4 | 13% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 17.1k | 0.0021× | 65,536 | GPU predecoder 2%, GPU decoder 98% | GPU decoder | 1.4 / 20 | 1.3 | 0.0 | 95% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 54.4k | 0.0066× | 65,536 | GPU predecoder 6%, GPU decoder 93%, Main-process host work 1% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 89% |
| GPU engine, Tier B: Arqade + PyMatching (CPU) | 1.32M | 0.16× | 65,536 | Host↔GPU copies 2%, GPU predecoder 65%, CPU decoders 18%, Main-process host work 14% | GPU predecoder | 3.4 / 20 | 1.4 | 1.7 | 61% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 11.9k | 0.0015× | 65,536 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 15.4 / 20 | 0.0 | 15.3 | 0% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 79.3k | 0.0097× | 65,536 | GPU predecoder 4%, CPU decoders 95%, Main-process host work 1% | CPU decoders | 14.2 / 20 | 0.1 | 13.9 | 7% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 17.2k | 0.0021× | 65,536 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.4 / 20 | 1.3 | 0.0 | 90% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 56.8k | 0.0069× | 65,536 | GPU predecoder 3%, GPU decoder 96%, Main-process host work 1% | GPU decoder | 1.2 / 20 | 1.0 | 0.1 | 79% |
| GPU engine: BP-OSD (GPU) | 11.9k | 0.0014× | 16,400 | GPU decoder 100% | GPU decoder | 1.4 / 20 | 1.2 | 0.0 | 86% |
| GPU engine: Relay-BP (GPU) | 23.9k | 0.0029× | 32,780 | Sampling wait 1%, GPU decoder 98%, Main-process host work 1% | GPU decoder | 1.1 / 20 | 1.0 | 0.0 | 70% |

![GPU engine time split, RQT [[60,2,6]], p = 0.001](figures/breakdown_rqt_code_60-2-6_p0.001.png)

### RQT [[60,2,6]], p = 0.0001

Coverage 100%, 210 detectors, 1500 error mechanisms, 0.86 detection events per shot. Fastest: **CPU engine: PyMatching (CPU)**, 17M shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + PyMatching (CPU) | 943k | 0.055× | 2048/task | Sampling 2%, Predecoding 98% | CPU predecoder (workers) | 19.6 / 20 | 0.2 | 19.2 | 0% |
| CPU engine: PyMatching (CPU) | 17M | 1× | 2048/task | Sampling 55%, Predecoding 20%, Decoding 25% | main process (task hand-off) | 13.6 / 20 | 0.8 | 12.5 | 0% |
| CPU engine: Arqade + BP-OSD (CPU) | 548k | 0.032× | 2048/task | Sampling 1%, Predecoding 63%, Decoding 36% | CPU predecoder (workers) | 18.2 / 20 | 0.1 | 17.9 | 0% |
| CPU engine: BP-OSD (CPU) | 275k | 0.016× | 2048/task | Sampling 1%, Decoding 99% | CPU decoder (workers) | 19.2 / 20 | 0.1 | 18.9 | 0% |
| CPU engine: Arqade + Relay-BP (CPU) | 881k | 0.052× | 2048/task | Sampling 2%, Predecoding 92%, Decoding 6% | CPU predecoder (workers) | 19.7 / 20 | 0.2 | 19.3 | 0% |
| CPU engine: Relay-BP (CPU) | 344k | 0.02× | 2048/task | Sampling 1%, Decoding 99% | CPU decoder (workers) | 19.9 / 20 | 0.1 | 19.7 | 0% |
| GPU engine, Tier A: Arqade + PyMatching (CPU) | 775k | 0.046× | 65,536 | Host↔GPU copies 1%, GPU predecoder 89%, CPU decoders 2%, Main-process host work 8% | GPU predecoder | 2.3 / 20 | 1.3 | 0.6 | 82% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 337k | 0.02× | 65,536 | Host↔GPU copies 1%, GPU predecoder 41%, CPU decoders 55%, Main-process host work 4% | CPU decoders | 5.9 / 20 | 0.6 | 4.6 | 38% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 660k | 0.039× | 65,536 | Host↔GPU copies 1%, GPU predecoder 79%, CPU decoders 13%, Main-process host work 7% | GPU predecoder | 2.9 / 20 | 1.1 | 1.5 | 69% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 418k | 0.025× | 65,536 | Host↔GPU copies 1%, GPU predecoder 50%, GPU decoder 44%, Main-process host work 5% | GPU predecoder | 1.8 / 20 | 1.2 | 0.3 | 84% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 596k | 0.035× | 65,536 | Host↔GPU copies 1%, GPU predecoder 71%, GPU decoder 22%, Main-process host work 6% | GPU predecoder | 1.9 / 20 | 1.2 | 0.4 | 84% |
| GPU engine, Tier B: Arqade + PyMatching (CPU) | 1.42M | 0.083× | 65,536 | Host↔GPU copies 3%, GPU predecoder 78%, CPU decoders 5%, Main-process host work 14% | GPU predecoder | 3.1 / 20 | 1.5 | 1.1 | 68% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 427k | 0.025× | 65,536 | Host↔GPU copies 1%, GPU predecoder 23%, CPU decoders 68%, Main-process host work 8% | CPU decoders | 6.7 / 20 | 0.5 | 5.8 | 25% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 1.12M | 0.066× | 65,536 | Host↔GPU copies 2%, GPU predecoder 63%, CPU decoders 22%, Main-process host work 12% | GPU predecoder | 4.6 / 20 | 1.3 | 2.4 | 62% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 572k | 0.034× | 65,536 | Host↔GPU copies 1%, GPU predecoder 31%, GPU decoder 61%, Main-process host work 6% | GPU decoder | 2.0 / 20 | 1.3 | 0.4 | 84% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 968k | 0.057× | 65,536 | Host↔GPU copies 2%, GPU predecoder 53%, GPU decoder 35%, Main-process host work 10% | GPU predecoder | 2.5 / 20 | 1.4 | 0.7 | 83% |
| GPU engine: BP-OSD (GPU) | 99.3k | 0.0058× | 65,536 | GPU decoder 98%, Main-process host work 2% | GPU decoder | 1.3 / 20 | 1.1 | 0.1 | 49% |
| GPU engine: Relay-BP (GPU) | 164k | 0.0096× | 65,536 | Sampling wait 3%, GPU decoder 93%, Main-process host work 4% | GPU decoder | 1.8 / 20 | 1.0 | 0.1 | 53% |

![GPU engine time split, RQT [[60,2,6]], p = 0.0001](figures/breakdown_rqt_code_60-2-6_p0.0001.png)

### RQT [[108,18,4]], p = 0.001

Coverage 55%, 240 detectors, 2432 error mechanisms, 13.98 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (GPU)**, 17.7k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 4.02k | 0.23× | 153/task | Predecoding 2%, Decoding 98% | CPU decoder (workers) | 19.8 / 20 | 0.0 | 19.4 | 2% |
| CPU engine: BP-OSD (CPU) | 3.29k | 0.19× | 71/task | Decoding 100% | CPU decoder (workers) | 18.9 / 20 | 0.0 | 18.6 | 2% |
| CPU engine: Arqade + Relay-BP (CPU) | 16.2k | 0.92× | 523/task | Predecoding 9%, Decoding 91% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.7 | 1% |
| CPU engine: Relay-BP (CPU) | 12.5k | 0.71× | 266/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.7 | 2% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 3.43k | 0.19× | 16,400 | GPU predecoder 1%, CPU decoders 99% | CPU decoders | 14.5 / 20 | 0.0 | 14.3 | 1% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 16k | 0.91× | 32,780 | GPU predecoder 4%, CPU decoders 95% | CPU decoders | 15.3 / 20 | 0.1 | 15.0 | 3% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 8k | 0.45× | 32,780 | GPU predecoder 2%, GPU decoder 98% | GPU decoder | 1.6 / 20 | 1.3 | 0.0 | 80% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 17.4k | 0.99× | 32,780 | GPU predecoder 5%, GPU decoder 95% | GPU decoder | 1.4 / 20 | 1.0 | 0.0 | 86% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 3.44k | 0.19× | 16,400 | CPU decoders 99% | CPU decoders | 14.8 / 20 | 0.0 | 14.4 | 3% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 16.6k | 0.94× | 65,536 | GPU predecoder 2%, CPU decoders 97% | CPU decoders | 16.1 / 20 | 0.0 | 15.6 | 2% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 7.96k | 0.45× | 32,780 | GPU predecoder 1%, GPU decoder 99% | GPU decoder | 1.6 / 20 | 1.3 | 0.0 | 80% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 17.7k | 1× | 32,780 | GPU predecoder 3%, GPU decoder 97% | GPU decoder | 1.2 / 20 | 1.0 | 0.0 | 92% |
| GPU engine: BP-OSD (GPU) | 6.2k | 0.35× | 8,200 | GPU decoder 100% | GPU decoder | 1.6 / 20 | 1.3 | 0.0 | 92% |
| GPU engine: Relay-BP (GPU) | 11.4k | 0.64× | 16,400 | Sampling wait 1%, GPU decoder 99% | GPU decoder | 1.4 / 20 | 1.0 | 0.0 | 87% |

![GPU engine time split, RQT [[108,18,4]], p = 0.001](figures/breakdown_rqt_code_108-18-4_p0.001.png)

### RQT [[108,18,4]], p = 0.0001

Coverage 99%, 240 detectors, 2432 error mechanisms, 1.49 detection events per shot. Fastest: **GPU engine, Tier B: Arqade + Relay-BP (GPU)**, 390k shots/s.

| Configuration | Shots/s | vs fastest | Batch | Time split | Bottleneck | Cores busy | Main | Workers | GPU util |
|---|---|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + BP-OSD (CPU) | 243k | 0.62× | 2048/task | Sampling 1%, Predecoding 55%, Decoding 44% | CPU predecoder (workers) | 18.6 / 20 | 0.1 | 18.3 | 3% |
| CPU engine: BP-OSD (CPU) | 79.3k | 0.2× | 1762/task | Decoding 100% | CPU decoder (workers) | 19.8 / 20 | 0.0 | 19.5 | 1% |
| CPU engine: Arqade + Relay-BP (CPU) | 352k | 0.9× | 2048/task | Sampling 1%, Predecoding 75%, Decoding 24% | CPU predecoder (workers) | 19.9 / 20 | 0.1 | 19.5 | 2% |
| CPU engine: Relay-BP (CPU) | 86.8k | 0.22× | 1883/task | Decoding 100% | CPU decoder (workers) | 20.0 / 20 | 0.0 | 19.8 | 2% |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | 150k | 0.38× | 65,536 | GPU predecoder 51%, CPU decoders 47%, Main-process host work 2% | GPU predecoder | 5.9 / 20 | 0.6 | 5.0 | 57% |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | 212k | 0.54× | 65,536 | Host↔GPU copies 1%, GPU predecoder 72%, CPU decoders 24%, Main-process host work 3% | GPU predecoder | 4.4 / 20 | 0.9 | 3.2 | 65% |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | 185k | 0.47× | 65,536 | GPU predecoder 63%, GPU decoder 34%, Main-process host work 2% | GPU predecoder | 1.7 / 20 | 1.1 | 0.2 | 85% |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | 229k | 0.59× | 65,536 | Host↔GPU copies 1%, GPU predecoder 76%, GPU decoder 20%, Main-process host work 3% | GPU predecoder | 1.7 / 20 | 1.1 | 0.2 | 86% |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | 210k | 0.54× | 65,536 | GPU predecoder 30%, CPU decoders 66%, Main-process host work 3% | CPU decoders | 7.9 / 20 | 0.5 | 7.1 | 40% |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | 360k | 0.92× | 65,536 | Host↔GPU copies 1%, GPU predecoder 54%, CPU decoders 41%, Main-process host work 5% | GPU predecoder | 6.9 / 20 | 0.9 | 5.4 | 51% |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | 274k | 0.7× | 65,536 | Host↔GPU copies 1%, GPU predecoder 42%, GPU decoder 53%, Main-process host work 4% | GPU decoder | 2.3 / 20 | 1.2 | 0.3 | 81% |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | 390k | 1× | 65,536 | Host↔GPU copies 1%, GPU predecoder 58%, GPU decoder 36%, Main-process host work 5% | GPU predecoder | 2.3 / 20 | 1.2 | 0.4 | 80% |
| GPU engine: BP-OSD (GPU) | 56.1k | 0.14× | 65,536 | Sampling wait 1%, GPU decoder 97%, Main-process host work 1% | GPU decoder | 1.6 / 20 | 1.0 | 0.0 | 44% |
| GPU engine: Relay-BP (GPU) | 78.3k | 0.2× | 65,536 | Sampling wait 2%, GPU decoder 96%, Main-process host work 2% | GPU decoder | 1.3 / 20 | 1.0 | 0.1 | 67% |

![GPU engine time split, RQT [[108,18,4]], p = 0.0001](figures/breakdown_rqt_code_108-18-4_p0.0001.png)

## 4. What each resource does, and how busy it is

Per configuration: what the GPU, the main CPU process and the CPU workers are responsible for, and how much of each the steady state uses (median over the points, with the range). Cores are of the usable cores; GPU utilization is the share of time a kernel runs.

| Configuration | GPU does | Main process does | Workers do | GPU util | Main (cores) | Workers (cores) | All cores busy |
|---|---|---|---|---|---|---|---|
| CPU engine: Arqade + PyMatching (CPU) | idle | hand out tasks, sum statistics | sample, predecode (CPU Arqade), decode (PyMatching) | 2% (0%–11%) | 0.1 (0.1–0.5) | 19.3 (18.4–19.8) | 99% (96%–100%) |
| CPU engine: PyMatching (CPU) | idle | hand out tasks, sum statistics | sample, decode (PyMatching) | 2% (0%–5%) | 0.8 (0.5–1.0) | 14.8 (8.9–18.5) | 79% (52%–97%) |
| CPU engine: Arqade + BP-OSD (CPU) | idle | hand out tasks, sum statistics | sample, predecode (CPU Arqade), decode (BP-OSD) | 1% (0%–9%) | 0.0 (0.0–0.4) | 18.4 (16.0–19.7) | 94% (81%–100%) |
| CPU engine: BP-OSD (CPU) | idle | hand out tasks, sum statistics | sample, decode (BP-OSD) | 1% (0%–7%) | 0.0 (0.0–0.4) | 18.6 (14.3–19.7) | 94% (73%–100%) |
| CPU engine: Arqade + Relay-BP (CPU) | idle | hand out tasks, sum statistics | sample, predecode (CPU Arqade), decode (Relay-BP) | 1% (0%–9%) | 0.0 (0.0–0.5) | 19.4 (13.2–19.9) | 100% (67%–100%) |
| CPU engine: Relay-BP (CPU) | idle | hand out tasks, sum statistics | sample, decode (Relay-BP) | 2% (0%–7%) | 0.0 (0.0–0.5) | 19.6 (11.5–19.8) | 100% (58%–100%) |
| GPU engine, Tier A: Arqade + PyMatching (CPU) | Arqade (Tier A) | drive the GPU, copy shots in and results out, tally | sample, decode (PyMatching) | 79% (73%–83%) | 1.2 (1.1–1.3) | 0.7 (0.4–1.0) | 11% (10%–12%) |
| GPU engine, Tier A: Arqade + BP-OSD (CPU) | Arqade (Tier A) | drive the GPU, copy shots in and results out, tally | sample, decode (BP-OSD) | 10% (0%–59%) | 0.1 (0.0–0.9) | 11.6 (1.5–15.1) | 59% (13%–78%) |
| GPU engine, Tier A: Arqade + Relay-BP (CPU) | Arqade (Tier A) | drive the GPU, copy shots in and results out, tally | sample, decode (Relay-BP) | 27% (0%–96%) | 0.4 (0.0–1.1) | 7.9 (1.0–15.2) | 43% (11%–77%) |
| GPU engine, Tier A: Arqade + BP-OSD (GPU) | Arqade (Tier A) + BP-OSD (CUDA-Q) | drive the GPU, copy shots in and results out, tally | sample | 88% (80%–96%) | 1.2 (1.0–1.3) | 0.0 (0.0–0.4) | 8% (6%–10%) |
| GPU engine, Tier A: Arqade + Relay-BP (GPU) | Arqade (Tier A) + Relay-BP (CUDA-Q) | drive the GPU, copy shots in and results out, tally | sample | 92% (81%–96%) | 1.0 (1.0–1.2) | 0.1 (0.0–0.4) | 7% (6%–10%) |
| GPU engine, Tier B: Arqade + PyMatching (CPU) | Arqade (Tier B) | drive the GPU, copy shots in and results out, tally | sample, decode (PyMatching) | 64% (36%–81%) | 1.4 (1.3–1.6) | 1.4 (1.0–1.7) | 16% (13%–19%) |
| GPU engine, Tier B: Arqade + BP-OSD (CPU) | Arqade (Tier B) | drive the GPU, copy shots in and results out, tally | sample, decode (BP-OSD) | 8% (0%–40%) | 0.1 (0.0–0.9) | 11.6 (2.5–15.3) | 60% (18%–78%) |
| GPU engine, Tier B: Arqade + Relay-BP (CPU) | Arqade (Tier B) | drive the GPU, copy shots in and results out, tally | sample, decode (Relay-BP) | 14% (0%–63%) | 0.3 (0.0–1.3) | 10.3 (1.7–15.6) | 54% (16%–80%) |
| GPU engine, Tier B: Arqade + BP-OSD (GPU) | Arqade (Tier B) + BP-OSD (CUDA-Q) | drive the GPU, copy shots in and results out, tally | sample | 89% (77%–96%) | 1.2 (1.1–1.3) | 0.0 (0.0–0.6) | 8% (7%–13%) |
| GPU engine, Tier B: Arqade + Relay-BP (GPU) | Arqade (Tier B) + Relay-BP (CUDA-Q) | drive the GPU, copy shots in and results out, tally | sample | 92% (69%–96%) | 1.0 (1.0–1.4) | 0.1 (0.0–0.7) | 7% (6%–13%) |
| GPU engine: BP-OSD (GPU) | BP-OSD (CUDA-Q) | drive the GPU, copy shots in and results out, tally | sample | 86% (44%–96%) | 1.1 (1.0–1.3) | 0.0 (0.0–0.2) | 7% (6%–12%) |
| GPU engine: Relay-BP (GPU) | Relay-BP (CUDA-Q) | drive the GPU, copy shots in and results out, tally | sample | 83% (52%–96%) | 1.0 (1.0–1.0) | 0.0 (0.0–0.2) | 7% (6%–11%) |

The idle-GPU baseline here includes whatever else drives the GPU (e.g. a desktop session); compare against the CPU-engine rows, during which the profiler itself does not use the GPU.

## 5. Bottlenecks at a glance

For each point: the fastest CPU-engine and GPU-engine configurations, what limits each, and the GPU engine's speedup.

| Point | Fastest CPU engine | Limited by | Fastest GPU engine | Limited by | GPU / CPU |
|---|---|---|---|---|---|
| Surface [[25,1,5]], p = 0.001 | PyMatching (CPU): 20.8M | main process (task hand-off) | Arqade + PyMatching (CPU) (Tier B): 4.02M | GPU predecoder | 0.19× |
| Surface [[25,1,5]], p = 0.0001 | PyMatching (CPU): 30.1M | main process (task hand-off) | Arqade + PyMatching (CPU) (Tier B): 4.08M | CPU decoders | 0.14× |
| Surface [[121,1,11]], p = 0.001 | PyMatching (CPU): 3.23M | CPU decoder (workers) | Arqade + PyMatching (CPU) (Tier B): 399k | GPU predecoder | 0.12× |
| Surface [[121,1,11]], p = 0.0001 | PyMatching (CPU): 6.76M | sampling (CPU workers) | Arqade + PyMatching (CPU) (Tier B): 465k | GPU predecoder | 0.069× |
| Color [[37,1,7]], p = 0.001 | Arqade + Relay-BP (CPU): 17.8k | CPU decoder (workers) | Arqade + Relay-BP (CPU) (Tier B): 18.3k | CPU decoders | 1× |
| Color [[37,1,7]], p = 0.0001 | Arqade + Relay-BP (CPU): 399k | CPU predecoder (workers) | Arqade + Relay-BP (CPU) (Tier B): 450k | CPU decoders | 1.1× |
| Color [[91,1,11]], p = 0.001 | Arqade + Relay-BP (CPU): 1.08k | CPU decoder (workers) | Arqade + Relay-BP (CPU) (Tier A): 1.02k | CPU decoders | 0.95× |
| Color [[91,1,11]], p = 0.0001 | Arqade + Relay-BP (CPU): 55.9k | CPU decoder (workers) | Arqade + Relay-BP (CPU) (Tier B): 58.7k | CPU decoders | 1× |
| BB [[72,12,6]], p = 0.001 | Arqade + Relay-BP (CPU): 28.5k | CPU decoder (workers) | Arqade + Relay-BP (GPU) (Tier B): 31.3k | GPU decoder | 1.1× |
| BB [[72,12,6]], p = 0.0001 | Arqade + Relay-BP (CPU): 438k | CPU predecoder (workers) | Arqade + Relay-BP (GPU) (Tier B): 649k | GPU predecoder | 1.5× |
| BB [[144,12,12]], p = 0.001 | Arqade + Relay-BP (CPU): 2.52k | CPU decoder (workers) | Arqade + Relay-BP (GPU) (Tier B): 2.23k | GPU decoder | 0.89× |
| BB [[144,12,12]], p = 0.0001 | Arqade + Relay-BP (CPU): 74.8k | CPU predecoder (workers) | Arqade + Relay-BP (GPU) (Tier B): 103k | GPU decoder | 1.4× |
| GB [[72,8,10]], p = 0.001 | Arqade + Relay-BP (CPU): 717 | CPU decoder (workers) | Arqade + Relay-BP (GPU) (Tier B): 1.15k | GPU decoder | 1.6× |
| GB [[72,8,10]], p = 0.0001 | Arqade + Relay-BP (CPU): 42.5k | CPU predecoder (workers) | Arqade + Relay-BP (CPU) (Tier B): 61.5k | CPU decoders | 1.4× |
| GB [[128,16,8]], p = 0.001 | Arqade + Relay-BP (CPU): 670 | CPU decoder (workers) | Arqade + BP-OSD (GPU) (Tier B): 854 | GPU decoder | 1.3× |
| GB [[128,16,8]], p = 0.0001 | Arqade + BP-OSD (CPU): 33.7k | CPU predecoder (workers) | Arqade + Relay-BP (GPU) (Tier B): 47.2k | GPU decoder | 1.4× |
| RQT [[60,2,6]], p = 0.001 | PyMatching (CPU): 8.19M | CPU decoder (workers) | Arqade + PyMatching (CPU) (Tier B): 1.32M | GPU predecoder | 0.16× |
| RQT [[60,2,6]], p = 0.0001 | PyMatching (CPU): 17M | main process (task hand-off) | Arqade + PyMatching (CPU) (Tier B): 1.42M | GPU predecoder | 0.083× |
| RQT [[108,18,4]], p = 0.001 | Arqade + Relay-BP (CPU): 16.2k | CPU decoder (workers) | Arqade + Relay-BP (GPU) (Tier B): 17.7k | GPU decoder | 1.1× |
| RQT [[108,18,4]], p = 0.0001 | Arqade + Relay-BP (CPU): 352k | CPU predecoder (workers) | Arqade + Relay-BP (GPU) (Tier B): 390k | GPU predecoder | 1.1× |

