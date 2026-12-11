#!/usr/bin/env python3
'''
    Writes golden vectors for the generated `arqade` module of a build: blocks
    of syndrome rounds and, for each block, what
    `arqade.predecoders.Arqade(hardware=True)` returns for it (the predecoder
    `CodeInstance.load_predecoder("Arqade")` makes, with the build's window
    masks).

    Usage:
        python make_vectors.py <build_dir> <out_dir> [--remove_stages R]
                               [--blocks B] [--noise si1000] [--p 0.001] [--seed S]

    The blocks are of three kinds, interleaved:
        circuit   detection events sampled from the build's circuit with noise
        injected  the syndromes of a few random primitives, each placed in a
                  random decode window (the final pass included), so many
                  primitives fire, near one another
        random    independent syndrome bits, so the window masks and stage
                  order are exercised on patterns no single error makes

    Writes into out_dir:
        syndromes.mem  one line per round (blocks one after another), binary,
                       syndrome NUM_SYNDROMES-1 first ($readmemb)
        expected.mem   one line per block: complex_out, then corrections_out
                       with observable NUM_OBSERVABLES-1 first
        tb_params.svh  the sizes tb_arqade.sv needs
'''

import argparse
from pathlib import Path

import numpy as np

from arqade.rtl.gen_arqade import load_design, open_instance
from arqade.sim.noise import apply_noise, noise_model_names


def injected_blocks(rng, design, count, max_primitives):
    R, S = design.num_rounds, design.num_syndromes
    prims = [p for stage in design.stages for p in stage]
    blocks = np.zeros((count, R, S), dtype=np.uint8)
    for block in blocks:
        for _ in range(rng.integers(1, max_primitives + 1)):
            p = prims[rng.integers(len(prims))]
            # Window w has round w-1 as prev and round w as curr; window R is
            # the final pass, whose curr is outside the block
            w = rng.integers(0, R + 1)
            for r, slot in p.syndromes:
                if 0 <= w - 1 + r < R:
                    block[w - 1 + r, slot] ^= 1
    return blocks


def circuit_blocks(inst, design, count, noise, p, seed):
    if inst.syndrome_rounds != design.num_rounds:
        raise SystemExit(f"the circuit has {inst.syndrome_rounds} rounds, the design "
                         f"{design.num_rounds}")
    noisy = apply_noise(inst.circuit, noise, p)
    dets = noisy.compile_detector_sampler(seed=seed).sample(count)
    return inst.layout.to_rounds(dets)


def bits(row):
    '''Binary text, highest index first, for $readmemb.'''
    return ''.join(str(int(b)) for b in row[::-1])


def main():
    parser = argparse.ArgumentParser(description='Golden vectors for the arqade module')
    parser.add_argument('build_dir', help='build folder, arqade/codes/<code>/[[n,k,d]]')
    parser.add_argument('out_dir', help='folder to write the vectors into')
    parser.add_argument('--remove_stages', type=int, default=0)
    parser.add_argument('--blocks', type=int, default=300,
                        help='blocks, split evenly among the three kinds (default: 300)')
    parser.add_argument('--noise', choices=noise_model_names(), default='si1000')
    parser.add_argument('--p', type=float, default=0.001,
                        help='physical error rate of the circuit blocks (default: 0.001)')
    parser.add_argument('--max_primitives', type=int, default=4,
                        help='most primitives injected into one block (default: 4)')
    parser.add_argument('--density', type=float, default=0.05,
                        help='syndrome density of the random blocks (default: 0.05)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    inst = open_instance(args.build_dir)
    design = load_design(args.build_dir, args.remove_stages)
    R, S = design.num_rounds, design.num_syndromes

    per_kind = max(1, args.blocks // 3)
    kinds = {
        'circuit': circuit_blocks(inst, design, per_kind, args.noise, args.p, args.seed),
        'injected': injected_blocks(rng, design, per_kind, args.max_primitives),
        'random': (rng.random((per_kind, R, S)) < args.density).astype(np.uint8),
    }
    # An empty block first, then the kinds interleaved
    blocks = [np.zeros((R, S), dtype=np.uint8)]
    labels = ['empty']
    order = rng.permutation([k for k in kinds for _ in range(per_kind)])
    taken = {k: 0 for k in kinds}
    for k in order:
        blocks.append(np.asarray(kinds[k][taken[k]], dtype=np.uint8))
        labels.append(k)
        taken[k] += 1

    predecoder = inst.load_predecoder('Arqade', hardware=True,
                                      num_stages_removed=args.remove_stages)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = {k: [0, 0, 0] for k in ['empty', *kinds]}   # blocks, with corrections, complex
    with open(out / 'syndromes.mem', 'w') as syn_file, open(out / 'expected.mem', 'w') as exp_file:
        for block, label in zip(blocks, labels):
            for row in block:
                syn_file.write(bits(row) + '\n')
            flips, complex_ = predecoder.decode_batch(block.copy())
            exp_file.write(str(int(bool(complex_))) + bits(np.asarray(flips)) + '\n')
            stats[label][0] += 1
            stats[label][1] += int(np.any(flips))
            stats[label][2] += int(bool(complex_))

    (out / 'tb_params.svh').write_text(
        f'localparam TB_NUM_SYNDROMES   = {S};\n'
        f'localparam TB_NUM_OBSERVABLES = {design.num_observables};\n'
        f'localparam TB_NUM_ROUNDS      = {R};\n'
        f'localparam TB_NUM_BLOCKS      = {len(blocks)};\n'
        f'localparam TB_NUM_STAGES      = {design.num_stages};\n')

    print(f'Wrote {len(blocks)} blocks of {R} rounds to {out}')
    for k, (n, corrected, complex_) in stats.items():
        print(f'  {k:9s} {n:5d} blocks, {corrected:5d} with corrections, {complex_:5d} complex')


if __name__ == '__main__':
    main()
