#!/usr/bin/env python3
'''
    Generates the SystemVerilog `arqade` module for a built Arqade pipeline
    (hardware Arqade), from its build folder `arqade/codes/<code>/[[n,k,d]]/`
    (code.json and primitives.json, see `arqade.build_files`).

    Usage:
        arqade-gen-rtl <build_dir> [output.sv] [--remove_stages R]
                       [--num_rounds R] [--skip_without_pipeline]

    The output defaults to rtl_out/<code>/[[n,k,d]]/[r=<R>/]arqade.sv in the
    current directory, which the repository's .gitignore leaves out.

    The module matches `arqade.predecoders.Arqade(hardware=True)` with the
    build's window masks, as `CodeInstance.load_predecoder("Arqade")` makes it:

      - A block is NUM_ROUNDS syndrome rounds. Round w enters as decode window
        w: prev = round w-1 as the window before left it (all zero for w = 0),
        curr = round w. The window runs through every stage, then its curr
        becomes the next window's prev.
      - Each stage is one cycle. Every primitive of a stage reads the stage's
        input; no two of them share a syndrome (checked here), so running them
        in parallel matches the model's loop over them.
      - With window masks of period P, window w runs only the primitives
        enabled in class w mod P. A one-hot class travels with each window.
      - If the pipeline ends in subset stages, the block ends with one more
        window, index NUM_ROUNDS: the last round as prev and an all-zero curr,
        run through the subset stages only (the model's subset pass). It
        enters the first subset stage when the last round leaves the pipeline,
        reusing the subset stages, which are idle then.
      - corrections_out XORs the corrections of every window of the block.
        complex_out is set if any syndrome is left once the block is done.

    Only one window is in the pipeline at a time, since a window's prev is the
    previous window's output. So raise valid_in for one cycle per round, only
    while ready_out is high (no window in the pipeline).

    Every predecoding primitive is one instance of `arqade_primitive` (arqade_primitive.sv).
'''

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from arqade import build_files
from arqade.arqade_builder import count_subset_stages, window_enabled
from arqade.sim.instance import CodeInstance


# ---------------------------------------------------------------------------
# Loading a build
# ---------------------------------------------------------------------------

@dataclass
class Prim:
    '''One predecoding primitive, as the RTL needs it.'''
    syndromes: list         # sorted (round, slot) pairs; round 0 = prev, 1 = curr
    observables: list       # sorted observable indices it flips
    _class: str             # primitive class, for comments
    windows: frozenset      # window classes (window index mod period) it runs in


@dataclass
class Design:
    label: str              # where the design came from, for the header comment
    num_syndromes: int
    num_observables: int
    num_rounds: int
    period: int             # window period; 1 without window masks
    stages: list            # list[list[Prim]]
    num_subset_stages: int  # trailing subset stages (the final pass)

    @property
    def num_stages(self):
        return len(self.stages)

    @property
    def first_subset_stage(self):
        return self.num_stages - self.num_subset_stages


class GenerationError(Exception):
    '''The build cannot be turned into RTL as it is.'''


def open_instance(build_dir) -> CodeInstance:
    '''Loads the build folder `<root>/<code>/[[n,k,d]]` as a CodeInstance.'''
    build_dir = Path(build_dir).resolve()
    match = re.fullmatch(r"\[\[(\d+),(\d+),(\d+)\]\]", build_dir.name)
    if match is None:
        raise GenerationError(f"{build_dir}: expected a build folder named [[n,k,d]]")
    instance = tuple(int(x) for x in match.groups())
    return CodeInstance.load(build_dir.parent.name, instance, root=build_dir.parent.parent)


def load_design(build_dir, num_stages_removed: int = 0,
                num_rounds: int | None = None) -> Design:
    '''
        Reads a build's pipeline and window masks.

        Parameters:
            build_dir: the build folder `<root>/<code>/[[n,k,d]]`
            num_stages_removed (int): stages to remove before the trailing
                subset stages (`arqade.sim.instance.remove_tail_stages`)
            num_rounds (int | None): rounds per block; None uses the
                simulator's (`CodeInstance.syndrome_rounds`)
    '''
    inst = open_instance(build_dir)
    pipeline = inst.load_pipeline(num_stages_removed)
    masks = inst.resolve_window_masks(None)
    period, enabled = window_enabled(masks, pipeline)

    stages = []
    for s, stage in enumerate(pipeline):
        prims = []
        for i, p in enumerate(stage):
            windows = frozenset(c for c in range(period) if enabled[c][s][i])
            prims.append(Prim(sorted(tuple(int(x) for x in rs) for rs in p.syndromes),
                              sorted(int(o) for o in p.observables), p._class, windows))
        stages.append(prims)

    label = f"{inst.code_name} {inst.instance}"
    if num_stages_removed:
        label += f", {num_stages_removed} stages removed"
    design = Design(label, inst.num_syndromes, inst.num_observables,
                    num_rounds if num_rounds is not None else inst.syndrome_rounds,
                    period, stages, count_subset_stages(pipeline))
    check_design(design)
    return design


def check_design(d: Design):
    '''Checks what the generated RTL relies on.'''
    if d.num_stages == 0:
        raise GenerationError("the pipeline has no stages")
    if d.num_rounds < 1:
        raise GenerationError(f"a block needs at least one round, got {d.num_rounds}")
    for s, stage in enumerate(d.stages):
        used = set()
        for i, p in enumerate(stage):
            if not p.syndromes:
                raise GenerationError(f"stage {s} primitive {i} checks no syndromes")
            for r, slot in p.syndromes:
                if r not in (0, 1) or not 0 <= slot < d.num_syndromes:
                    raise GenerationError(f"stage {s} primitive {i} checks syndrome ({r}, {slot}), "
                                          f"outside the two rounds of {d.num_syndromes}")
                # Primitives of one stage run in parallel, so they must not
                # share a syndrome (each syndrome bit has one driver)
                if (r, slot) in used:
                    raise GenerationError(f"stage {s}: syndrome ({r}, {slot}) is checked by "
                                          f"two primitives")
                used.add((r, slot))
            for o in p.observables:
                if not 0 <= o < d.num_observables:
                    raise GenerationError(f"stage {s} primitive {i} flips observable {o}, "
                                          f"outside the {d.num_observables}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def emit(lines, indent, text=''):
    lines.append(' ' * indent + text if text else '')


def runs(indices):
    '''Splits sorted indices into (low, high) runs of consecutive values.'''
    out = []
    for i in indices:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [tuple(r) for r in out]


def bits(name, low, high):
    return f'{name}[{low}]' if low == high else f'{name}[{high}:{low}]'


def concat(parts):
    return parts[0] if len(parts) == 1 else '{' + ', '.join(parts) + '}'


def corr_wire(s, i):
    return f'st{s}_corr_{i}'


# ---------------------------------------------------------------------------
# Module header and signals
# ---------------------------------------------------------------------------

def gen_header(lines, d: Design):
    K = d.num_subset_stages
    num_prims = sum(len(stage) for stage in d.stages)
    emit(lines, 0, '`timescale 1ns/1ps')
    emit(lines, 0)
    emit(lines, 0, f'// Arqade predecoder for {d.label}, generated by gen_arqade.py.')
    emit(lines, 0, f'// {d.num_stages} stages ({K} trailing subset stages), {num_prims} primitives, '
                   f'window period {d.period}.')
    emit(lines, 0, '//')
    emit(lines, 0, '// Raise valid_in for one cycle per syndrome round, only while ready_out is high:')
    emit(lines, 0, '// a round enters only once the round before it has left the pipeline. After the')
    emit(lines, 0, '// last of NUM_ROUNDS rounds, valid_out is high for one cycle with the block\'s')
    emit(lines, 0, '// corrections_out and complex_out.')
    if K:
        emit(lines, 0, f'// The block ends with a final pass through the {K} subset stages, so valid_out')
        emit(lines, 0, f'// comes {K} cycles after the last round leaves the pipeline.')
    emit(lines, 0)
    emit(lines, 0, 'module arqade #(')
    emit(lines, 4, '// Fixed by the generated logic: do not override')
    emit(lines, 4, f'parameter NUM_SYNDROMES   = {d.num_syndromes},')
    emit(lines, 4, f'parameter NUM_OBSERVABLES = {d.num_observables},')
    emit(lines, 4, '// Rounds per block')
    emit(lines, 4, f'parameter NUM_ROUNDS      = {d.num_rounds},')
    emit(lines, 4, '// Holds 0 .. NUM_ROUNDS: NUM_ROUNDS marks the final pass')
    emit(lines, 4, 'parameter COUNT_WIDTH     = $clog2(NUM_ROUNDS + 1)')
    emit(lines, 0, ') (')
    emit(lines, 4, 'input                        clk,')
    emit(lines, 4, 'input                        rstn,')
    emit(lines, 4, 'input  [NUM_SYNDROMES-1:0]   syndrome_in,')
    emit(lines, 4, 'input                        valid_in,')
    emit(lines, 0)
    emit(lines, 4, 'output                       ready_out,')
    emit(lines, 4, 'output                       valid_out,')
    emit(lines, 4, 'output                       complex_out,')
    emit(lines, 4, 'output [NUM_OBSERVABLES-1:0] corrections_out')
    emit(lines, 0, ');')
    emit(lines, 0)


def gen_signals(lines, d: Design):
    N, K, P = d.num_stages, d.num_subset_stages, d.period

    emit(lines, 4, f'localparam NUM_STAGES = {N};')
    emit(lines, 4, 'localparam LAST_ROUND = NUM_ROUNDS - 1;')
    if K:
        emit(lines, 4, f'localparam FIRST_SUBSET_STAGE = {d.first_subset_stage};')
        emit(lines, 4, '// Window index of the final pass')
        emit(lines, 4, 'localparam [COUNT_WIDTH-1:0] FINAL_ROUND = NUM_ROUNDS;')
    if P > 1:
        emit(lines, 4, f'localparam WINDOW_PERIOD = {P};')
        emit(lines, 4, '// One-hot window class of the first window of a block, and of the final pass')
        emit(lines, 4, "localparam [WINDOW_PERIOD-1:0] FIRST_WCLS = 1;")
        if K:
            emit(lines, 4, 'localparam [WINDOW_PERIOD-1:0] FINAL_WCLS = 1 << (NUM_ROUNDS % WINDOW_PERIOD);')
    emit(lines, 0)

    emit(lines, 4, '// ----- Pipeline registers: the window each stage holds -----')
    emit(lines, 4, 'logic [NUM_STAGES-1:0]                     vld;')
    emit(lines, 4, 'logic [NUM_STAGES-1:0][NUM_SYNDROMES-1:0]  curr;')
    emit(lines, 4, 'logic [NUM_STAGES-1:0][NUM_SYNDROMES-1:0]  prev;')
    emit(lines, 4, '// Window index within the block')
    emit(lines, 4, 'logic [NUM_STAGES-1:0][COUNT_WIDTH-1:0]    rnd;')
    if P > 1:
        emit(lines, 4, '// One-hot window class (window index mod WINDOW_PERIOD)')
        emit(lines, 4, 'logic [NUM_STAGES-1:0][WINDOW_PERIOD-1:0]  wcls;')
    emit(lines, 0)

    emit(lines, 4, '// ----- Per-stage combinational outputs -----')
    emit(lines, 4, 'wire  [NUM_STAGES-1:0][NUM_SYNDROMES-1:0]   res_curr;')
    emit(lines, 4, 'wire  [NUM_STAGES-1:0][NUM_SYNDROMES-1:0]   res_prev;')
    emit(lines, 4, '// Observables each stage\'s primitives flip')
    emit(lines, 4, 'wire  [NUM_STAGES-1:0][NUM_OBSERVABLES-1:0] st_flips;')
    emit(lines, 0)

    emit(lines, 4, '// ----- Input side -----')
    emit(lines, 4, '// Window index of the next round to arrive')
    emit(lines, 4, 'logic [COUNT_WIDTH-1:0] in_round;')
    if P > 1:
        emit(lines, 4, 'logic [WINDOW_PERIOD-1:0] in_wcls;')
    emit(lines, 4, '// The previous round, as the window before left it: the next window\'s prev')
    emit(lines, 4, 'logic [NUM_SYNDROMES-1:0] prev_syndrome;')
    emit(lines, 0)

    emit(lines, 4, '// ----- Block-level signals -----')
    emit(lines, 4, 'logic [NUM_OBSERVABLES-1:0] ob;')
    emit(lines, 4, 'logic [NUM_OBSERVABLES-1:0] ob_flips;')
    emit(lines, 4, 'logic blk_vld;')
    emit(lines, 4, 'logic blk_complex;')
    emit(lines, 4, '// The window that ends a block is leaving the pipeline')
    emit(lines, 4, 'wire  blk_done;')
    if K:
        emit(lines, 4, '// The last round is leaving the pipeline: start the final pass')
        emit(lines, 4, 'wire  final_start;')
    emit(lines, 0)


# ---------------------------------------------------------------------------
# Sequential logic
# ---------------------------------------------------------------------------

def gen_input_side(lines, d: Design):
    P = d.period
    emit(lines, 4, '// ===== Window index (and class) of the arriving round =====')
    emit(lines, 4, 'always_ff @(posedge clk or negedge rstn) begin')
    emit(lines, 8, 'if (!rstn) begin')
    emit(lines, 12, "in_round <= '0;")
    if P > 1:
        emit(lines, 12, 'in_wcls  <= FIRST_WCLS;')
    emit(lines, 8, 'end')
    emit(lines, 8, 'else if (valid_in) begin')
    emit(lines, 12, 'if (in_round == LAST_ROUND) begin')
    emit(lines, 16, "in_round <= '0;")
    if P > 1:
        emit(lines, 16, 'in_wcls  <= FIRST_WCLS;')
    emit(lines, 12, 'end')
    emit(lines, 12, 'else begin')
    emit(lines, 16, "in_round <= in_round + 1'b1;")
    if P > 1:
        emit(lines, 16, 'in_wcls  <= {in_wcls[WINDOW_PERIOD-2:0], in_wcls[WINDOW_PERIOD-1]};')
    emit(lines, 12, 'end')
    emit(lines, 8, 'end')
    emit(lines, 4, 'end')
    emit(lines, 0)

    emit(lines, 4, '// ===== Previous round for the next window =====')
    emit(lines, 4, 'always_ff @(posedge clk or negedge rstn) begin')
    emit(lines, 8, 'if (!rstn)')
    emit(lines, 12, "prev_syndrome <= '0;")
    emit(lines, 8, 'else if (vld[NUM_STAGES-1] && rnd[NUM_STAGES-1] < LAST_ROUND)')
    emit(lines, 12, 'prev_syndrome <= res_curr[NUM_STAGES-1];')
    emit(lines, 8, '// The next block starts with an all-zero prev')
    emit(lines, 8, 'else if (vld[NUM_STAGES-1] && rnd[NUM_STAGES-1] == LAST_ROUND)')
    emit(lines, 12, "prev_syndrome <= '0;")
    emit(lines, 4, 'end')
    emit(lines, 0)


def gen_stage_load(lines, s, sources, has_wcls):
    '''
        Loads stage s's registers from the first of `sources` whose condition
        holds: (condition, curr, prev, rnd, wcls) expressions.
    '''
    conds = [src[0] for src in sources]
    emit(lines, 12, f'vld[{s}] <= {" | ".join(conds)};')
    for k, (cond, curr, prev, rnd, wcls) in enumerate(sources):
        emit(lines, 12, f'{"if" if k == 0 else "else if"} ({cond}) begin')
        emit(lines, 16, f'curr[{s}] <= {curr};')
        emit(lines, 16, f'prev[{s}] <= {prev};')
        emit(lines, 16, f'rnd[{s}]  <= {rnd};')
        if has_wcls:
            emit(lines, 16, f'wcls[{s}] <= {wcls};')
        emit(lines, 12, 'end')


def gen_pipeline_registers(lines, d: Design):
    N, K, P = d.num_stages, d.num_subset_stages, d.period
    has_wcls = P > 1
    emit(lines, 4, '// ===== Pipeline registers =====')
    emit(lines, 4, 'always_ff @(posedge clk or negedge rstn) begin')
    emit(lines, 8, 'if (!rstn) begin')
    emit(lines, 12, "vld  <= '0;")
    emit(lines, 12, "curr <= '0;")
    emit(lines, 12, "prev <= '0;")
    emit(lines, 12, "rnd  <= '0;")
    if has_wcls:
        emit(lines, 12, "wcls <= '0;")
    emit(lines, 8, 'end')
    emit(lines, 8, 'else begin')
    final_src = ('final_start', "'0", f'res_curr[{N - 1}]', 'FINAL_ROUND', 'FINAL_WCLS')
    for s in range(N):
        if s == 0:
            src = ('valid_in', 'syndrome_in', 'prev_syndrome', 'in_round', 'in_wcls')
        else:
            src = (f'vld[{s - 1}]', f'res_curr[{s - 1}]', f'res_prev[{s - 1}]',
                   f'rnd[{s - 1}]', f'wcls[{s - 1}]')
        if K and s == d.first_subset_stage:
            emit(lines, 12, f'// Stage {s}, the first subset stage: the final pass enters here, '
                            f'with the last round as prev')
            gen_stage_load(lines, s, [final_src, src], has_wcls)
        else:
            gen_stage_load(lines, s, [src], has_wcls)
    emit(lines, 8, 'end')
    emit(lines, 4, 'end')
    emit(lines, 0)


def gen_block_logic(lines, d: Design):
    N, K = d.num_stages, d.num_subset_stages
    emit(lines, 4, '// ===== Block end =====')
    if K:
        emit(lines, 4, f'assign final_start = vld[{N - 1}] & (rnd[{N - 1}] == LAST_ROUND);')
        emit(lines, 4, f'assign blk_done    = vld[{N - 1}] & (rnd[{N - 1}] == FINAL_ROUND);')
    else:
        emit(lines, 4, '// No subset stages, so no final pass: the last round ends the block')
        emit(lines, 4, f'assign blk_done = vld[{N - 1}] & (rnd[{N - 1}] == LAST_ROUND);')
    emit(lines, 0)

    emit(lines, 4, '// Observables flipped this cycle, by the stage holding a window')
    emit(lines, 4, 'always_comb begin')
    emit(lines, 8, "ob_flips = '0;")
    emit(lines, 8, 'for (int s = 0; s < NUM_STAGES; s++)')
    emit(lines, 12, 'if (vld[s]) ob_flips = ob_flips ^ st_flips[s];')
    emit(lines, 4, 'end')
    emit(lines, 0)

    emit(lines, 4, 'always_ff @(posedge clk or negedge rstn) begin')
    emit(lines, 8, 'if (!rstn) begin')
    emit(lines, 12, "ob          <= '0;")
    emit(lines, 12, "blk_vld     <= 1'b0;")
    emit(lines, 12, "blk_complex <= 1'b0;")
    emit(lines, 8, 'end')
    emit(lines, 8, 'else begin')
    emit(lines, 12, 'blk_vld     <= blk_done;')
    emit(lines, 12, '// The block after an output one starts from zero')
    emit(lines, 12, "ob          <= (blk_vld ? '0 : ob) ^ ob_flips;")
    emit(lines, 12, '// A window leaving the pipeline is done with its prev round; the window that')
    emit(lines, 12, '// ends the block is also done with its curr round (all zero in the final pass)')
    emit(lines, 12, "blk_complex <= (blk_vld ? 1'b0 : blk_complex)")
    emit(lines, 12, f'             | (vld[{N - 1}] & (|res_prev[{N - 1}]))')
    emit(lines, 12, f'             | (blk_done & (|res_curr[{N - 1}]));')
    emit(lines, 8, 'end')
    emit(lines, 4, 'end')
    emit(lines, 0)


# ---------------------------------------------------------------------------
# Per-stage combinational logic
# ---------------------------------------------------------------------------

def enable_expr(s, p: Prim, period):
    if len(p.windows) == period:
        return "1'b1"
    if not p.windows:
        return "1'b0"
    return ' | '.join(f'wcls[{s}][{c}]' for c in sorted(p.windows))


def gen_stage(lines, s, stage, d: Design):
    is_subset = d.num_subset_stages and s >= d.first_subset_stage
    kind = ', subset stage' if is_subset else ''
    emit(lines, 4, f'// ========== Stage {s} ({len(stage)} primitives{kind}) ==========')

    # Syndromes no primitive of the stage checks pass through
    driven = {0: set(), 1: set()}
    for p in stage:
        for r, slot in p.syndromes:
            driven[r].add(slot)
    for r, res, buf in ((1, 'res_curr', 'curr'), (0, 'res_prev', 'prev')):
        for low, high in runs(i for i in range(d.num_syndromes) if i not in driven[r]):
            emit(lines, 4, f'assign {bits(f"{res}[{s}]", low, high)} = {bits(f"{buf}[{s}]", low, high)};')

    for i, p in enumerate(stage):
        wire = corr_wire(s, i)
        buf = {0: 'prev', 1: 'curr'}
        res = {0: 'res_prev', 1: 'res_curr'}
        syn_in = concat([f'{buf[r]}[{s}][{slot}]' for r, slot in p.syndromes])
        syn_out = concat([f'{res[r]}[{s}][{slot}]' for r, slot in p.syndromes])
        obs = ', '.join(map(str, p.observables)) or 'none'
        windows = '' if len(p.windows) == d.period else \
            f', windows {{{", ".join(map(str, sorted(p.windows)))}}} mod {d.period}'
        emit(lines, 4, f'// Stage {s} primitive {i}: {p._class}, flips {obs}{windows}')
        emit(lines, 4, f'wire {wire};')
        emit(lines, 4, f'arqade_primitive #(.NUM_SYNDROME_BITS({len(p.syndromes)})) st{s}_prim_{i} (')
        emit(lines, 8, f'.enable({enable_expr(s, p, d.period)}),')
        emit(lines, 8, f'.syndrome_in({syn_in}),')
        emit(lines, 8, f'.correction({wire}),')
        emit(lines, 8, f'.syndrome_out({syn_out})')
        emit(lines, 4, ');')

    # Observables the stage flips
    terms = {}
    for i, p in enumerate(stage):
        for o in p.observables:
            terms.setdefault(o, []).append(corr_wire(s, i))
    for o in sorted(terms):
        emit(lines, 4, f'assign st_flips[{s}][{o}] = {" ^ ".join(terms[o])};')
    for low, high in runs(o for o in range(d.num_observables) if o not in terms):
        emit(lines, 4, f"assign {bits(f'st_flips[{s}]', low, high)} = '0;")
    emit(lines, 0)


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------

def generate(d: Design) -> str:
    lines = []
    gen_header(lines, d)
    gen_signals(lines, d)
    gen_input_side(lines, d)
    gen_pipeline_registers(lines, d)
    gen_block_logic(lines, d)
    for s, stage in enumerate(d.stages):
        gen_stage(lines, s, stage, d)

    emit(lines, 4, '// ===== Outputs =====')
    emit(lines, 4, "assign ready_out       = ~|vld;")
    emit(lines, 4, 'assign valid_out       = blk_vld;')
    emit(lines, 4, 'assign complex_out     = blk_complex;')
    emit(lines, 4, 'assign corrections_out = ob;')
    emit(lines, 0)
    emit(lines, 0, 'endmodule')
    return '\n'.join(lines) + '\n'


def default_output(build_dir, num_stages_removed: int = 0) -> Path:
    '''rtl_out/<code>/[[n,k,d]]/[r=<R>/]arqade.sv in the current directory, as gen.sh writes.'''
    build_dir = Path(build_dir).resolve()
    out = Path('rtl_out') / build_dir.parent.name / build_dir.name
    if num_stages_removed:
        out = out / f'r={num_stages_removed}'
    return out / 'arqade.sv'


def main():
    parser = argparse.ArgumentParser(
        description='Generate the arqade SystemVerilog module for a built pipeline')
    parser.add_argument('build_dir', help='build folder, arqade/codes/<code>/[[n,k,d]]')
    parser.add_argument('output_path', nargs='?', default=None,
                        help='output .sv path (default: '
                             'rtl_out/<code>/[[n,k,d]]/[r=<R>/]arqade.sv)')
    parser.add_argument('--remove_stages', type=int, default=0,
                        help='stages to remove before the trailing subset stages (default: 0)')
    parser.add_argument('--num_rounds', type=int, default=None,
                        help='rounds per block (default: the simulator\'s, d+1 or more for '
                             'circuits that place detectors in more rounds)')
    parser.add_argument('--skip_without_pipeline', action='store_true',
                        help='exit without error if the build has no pipeline')
    args = parser.parse_args()

    if not build_files.build_contents(args.build_dir)['pipeline']:
        message = f'{args.build_dir}: this build has no pipeline'
        if args.skip_without_pipeline:
            print(f'Skipped {message}')
            return
        sys.exit(f'Error: {message}; build it with arqade-build-predecoder -p')

    try:
        design = load_design(args.build_dir, args.remove_stages, args.num_rounds)
    except GenerationError as error:
        sys.exit(f'Error: {error}')

    output = Path(args.output_path) if args.output_path else \
        default_output(args.build_dir, args.remove_stages)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(generate(design))

    num_prims = sum(len(stage) for stage in design.stages)
    masked = sum(1 for stage in design.stages for p in stage if len(p.windows) < design.period)
    print(f'Generated {output}')
    print(f'  Design:         {design.label}')
    print(f'  Stages:         {design.num_stages} ({design.num_subset_stages} subset)')
    print(f'  Primitives:     {num_prims} ({masked} gated by window masks)')
    print(f'  Syndromes:      {design.num_syndromes}')
    print(f'  Observables:    {design.num_observables}')
    print(f'  Rounds:         {design.num_rounds}')
    print(f'  Window period:  {design.period}')


if __name__ == '__main__':
    main()
