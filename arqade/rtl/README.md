# arqade/rtl

Generates synthesizable SystemVerilog for hardware Arqade from a predecoder build, and
checks it against the Python model with a golden-vector testbench.

| File | What it is |
|---|---|
| [`gen_arqade.py`](gen_arqade.py) | Writes the `arqade` module for one build (also installed as a CLI command, `arqade-gen-rtl`) |
| [`arqade_primitive.sv`](arqade_primitive.sv) | A parameterized predecoding primitive module; every primitive in the pipeline is an instance of it |
| [`gen.sh`](gen.sh) | Runs `gen_arqade.py` on every build that has a pipeline |
| [`tb/`](tb/) | Testbench: golden vectors from the Python model ([`make_vectors.py`](tb/make_vectors.py)), the SystemVerilog bench ([`tb_arqade.sv`](tb/tb_arqade.sv)), and a script that generates the golden vectors and tests the SystemVerilog bench ([`run.sh`](tb/run.sh)) |

**Contents**

- [1. How the RTL is generated](#1-how-the-rtl-is-generated)
- [2. Generating designs](#2-generating-designs)
- [3. Interface](#3-interface)
- [4. Testing](#4-testing)

## 1. How the RTL is generated

The generator reads a build folder, `arqade/codes/<code>/[[n,k,d]]/` (`code.json` and
`primitives.json`, produced by `arqade-build-predecoder -p`), and maps the pipeline straight
into hardware:

- **Primitives.** Each primitive becomes an `arqade_primitive` instance. It fires when it is
  enabled and every syndrome bit it checks is 1 (an AND). When it fires, it clears those
  syndrome bits (XOR) and raises its `correction` bit. That one bit is wired to every
  observable the primitive flips, so a primitive that flips several observables needs no
  extra outputs.
- **Stages.** Each pipeline stage is one clock cycle. The primitives of a stage share no
  syndrome bit, so they all read the stage's input register in parallel. The generator checks
  this and refuses a stage that breaks it.
- **Observables.** Each observable's correction is the XOR of the `correction` bits of the
  primitives that flip it, accumulated over every window of a block.
- **Decode windows.** Syndromes arrive one round at a time. Round w enters as decode window w,
  whose two-round input is `[prev | curr]`: prev is round w-1 as the previous window left it
  (zero for the first window) and curr is round w. After the last stage, curr is fed back as
  the next window's prev.
- **Window masks.** For circuits that repeat only every P rounds, a one-hot window class
  travels with each window, and each primitive's `enable` is the OR of the classes it runs in
  (`1'b1` when it runs in every window).
- **Subset pass.** If the pipeline ends in subset stages, the block ends with one more window
  (the last round as prev, an empty curr), which runs through the subset stages only.
- **Complex flag.** `complex_out` is set if any syndrome bit is left once the block is done.
  In a full system, a set flag means the original syndromes go to the main decoder.

The result matches `arqade.predecoders.Arqade(hardware=True)` with the build's window masks,
which is the predecoder the simulations run. The docstring of
[`gen_arqade.py`](gen_arqade.py) gives the cycle-level details.

## 2. Generating designs

One design:

```bash
arqade-gen-rtl <build_dir> [out.sv] [--remove_stages R] [--num_rounds R]
```

For example:

```bash
arqade-gen-rtl arqade/codes/bb_code/[[144,12,12]]
```

`python -m arqade.rtl.gen_arqade` does the same thing. The output goes to
`rtl_out/<code>/[[n,k,d]]/[r=<R>/]arqade.sv` in the current directory, unless you name a
file. Git ignores every `rtl_out/` folder.

- `--remove_stages R` removes R stages from the end of the pipeline but keeps the trailing
  subset stages, as the `remove_stages` experiment does. This trades coverage for area and
  power.
- `--num_rounds R` sets the rounds per block (default: d+1, or more if the build's layout
  places detectors in more rounds).

Every design at once:

```bash
arqade/rtl/gen.sh [--remove_stages R] [code ...]
```

This writes one `arqade.sv` per build into `rtl_out/`. Pass code names to generate only
those codes. The environment variables `OUT_DIR`, `CODES_DIR` and `PYTHON` override the
output folder, the folder of builds and the interpreter.

## 3. Interface

| Port | Direction | Meaning |
|---|---|---|
| `clk`, `rstn` | in | Clock, and active-low asynchronous reset |
| `syndrome_in[NUM_SYNDROMES-1:0]` | in | One round of syndromes |
| `valid_in` | in | indicates that `syndrome_in` holds a round; high for one cycle per round |
| `ready_out` | out | Indicates no window is currently in the pipeline, so a round may be sent |
| `valid_out` | out | One-cycle pulse when a block of `NUM_ROUNDS` rounds is done |
| `corrections_out[NUM_OBSERVABLES-1:0]` | out | The block's observable corrections, valid with `valid_out` |
| `complex_out` | out | Syndromes were left once the block was done, valid with `valid_out` |

Raise `valid_in` only while `ready_out` is high. A window needs the previous window's output
as its prev round, so only one window is in the pipeline at a time, and a round takes one
cycle per stage. With subset stages, `valid_out` follows the last round by that many extra
cycles. `NUM_ROUNDS` is a parameter you may override; `NUM_SYNDROMES` and `NUM_OBSERVABLES`
are fixed by the generated logic.

## 4. Testing

[`tb/run.sh`](tb/run.sh) generates a design, writes golden vectors for it, simulates both,
and prints `PASS` or `FAIL`:

```bash
arqade/rtl/tb/run.sh <build_dir> [--remove_stages R] [--blocks B] [--p P] [--seed S]
```

For example:

```bash
arqade/rtl/tb/run.sh arqade/codes/surface_code/[[25,1,5]] --blocks 600
```

1. `make_vectors.py` writes blocks of syndrome rounds and, for each block, the
   `corrections_out` and `complex_out` that `Arqade(hardware=True)` gives. It mixes three
   kinds of block:
   - **circuit:** detection events sampled from the build's circuit at error rate `--p`
     (default 10⁻³) under `--noise` (default SI1000);
   - **injected:** the syndromes of up to `--max_primitives` random primitives, each placed in
     a random decode window, so many primitives fire close together;
   - **random:** independent syndrome bits at `--density`, which exercise stage order and
     window masks on patterns no single error makes.
2. `tb_arqade.sv` streams the rounds into the `arqade` module, honoring `ready_out`, and
   compares every block's outputs with the expected ones.

The script needs Verilator 5 or later, or Icarus Verilog, on PATH. Set `SIM=verilator` or
`SIM=iverilog` to pick one (default is whichever is found first). It works in
`rtl_out/tb/<code>/[[n,k,d]]/` in the current directory, or in `WORK_DIR` if set, and exits
with status 0 on `PASS`.

The test suite runs the testbench on one build for each structure the RTL handles
differently: with and without subset stages, with window masks, and with stages removed. It
also runs the generator's checks on every built pipeline:

```bash
pytest tests/test_rtl.py
```

See the `test_rtl.py` section of [`tests/README.md`](../../tests/README.md).
