'''
    Debugging output for shots the predecoder gets wrong: explanations of the
    detector error model's error mechanisms, and a self-contained report of one
    failing shot.
'''

import numpy as np
import stim

def build_dem_error_explanations(circuit: stim.Circuit, layout):
    '''
        Precomputes, for every error mechanism in the circuit's flattened
        detector error model, a human-readable explanation string. The index
        into the returned list matches the error index `k` reported by
        `CompiledDemSampler.sample(..., return_errors=True)` (i.e. errs[shot][k]).

        Each explanation records the error's probability, the detectors it
        flips (as (round, index) syndrome coordinates, plus the IDs of any
        detectors the predecoder does not track), the observables it flips,
        and the physical circuit error location (the qubit/Pauli or flipped
        measurement that Stim attributes the mechanism to).

        Parameters:
            circuit (stim.Circuit): the SM circuit being simulated.
            layout (arqade.sim.syndromes.SyndromeLayout):
                the layout the predecoder was built against, used to convert
                detector IDs into (round, index) coordinates.

        Returns:
            list[str]: explanation strings indexed by DEM error mechanism.
    '''
    dem = circuit.detector_error_model()
    error_instructions = [instr for instr in dem.flattened()
                          if instr.type == 'error']

    # Explain the ENTIRE DEM in one call. The returned list is aligned with the
    # flattened DEM error order (and hence with errs[shot] indices). This single
    # batched call is orders of magnitude faster than filtering one error at a
    # time, which is important since a representative-error explanation is
    # relatively expensive.
    explained = circuit.explain_detector_error_model_errors(
        reduce_to_one_representative_error=True
    )

    explanations = []
    for error_idx, instruction in enumerate(error_instructions):
        prob = instruction.args_copy()[0]
        syndromes = []
        untracked = []
        obs = []
        for t in instruction.targets_copy():
            if t.is_relative_detector_id():
                location = layout.locate(t.val)
                if location is None:
                    untracked.append(t.val)
                else:
                    syndromes.append(location)
            elif t.is_logical_observable_id():
                obs.append(t.val)

        # Pull a representative physical error location for this mechanism
        # (which qubit/Pauli fired, or which measurement flipped)
        loc_str = ""
        try:
            err = explained[error_idx]
            error_loc = err.circuit_error_locations[0]
            if error_loc.flipped_measurement is None:
                pauli = error_loc.flipped_pauli_product[0]
                qubit = pauli.gate_target.qubit_value
                loc_str = f"pauli on qubit {qubit}"
            else:
                fm = error_loc.flipped_measurement
                qubit = fm.observable[0].gate_target.qubit_value
                loc_str = f"measurement flip on qubit {qubit}"
        except Exception as ex:
            loc_str = f"<could not explain: {ex}>"

        explanations.append(
            f"[err {error_idx}] p={prob:.5g} | syndromes(round,idx)={syndromes} | "
            f"untracked_detectors={untracked} | observables={obs} | phys={loc_str}"
        )

    return explanations

def format_predecoder_failure(thread_id, shot_global_id, error_indices,
                              dem_explanations, fired_primitives, obs_shot,
                              l1_preds, predecoder):
    '''
        Builds a single self-contained string describing one shot in which the
        predecoder introduced a logical error. Returning one string (printed in
        a single write by the caller) keeps the block from being interleaved
        with output from other worker processes.

        Parameters:
            thread_id (int): id of the worker that observed the failure.
            shot_global_id (int): a per-worker running shot index for reference.
            error_indices (np.ndarray):
                indices (into dem_explanations) of the DEM error mechanisms that
                fired during this shot.
            dem_explanations (list[str]):
                precomputed DEM error explanation strings.
            fired_primitives (list[tuple[int, Primitive]]):
                the (round, primitive) pairs the predecoder applied this shot.
            obs_shot (np.ndarray): the true observable flips for this shot.
            l1_preds (np.ndarray): the predecoder's predicted observable flips.
            predecoder (Arqade):
                the predecoder instance, used to resolve each fired primitive's
                actually-checked syndromes into absolute (round, index)
                coordinates that line up with the DEM explanations above.
    '''
    lines = []
    lines.append("################ PREDECODER LOGICAL ERROR ################")
    lines.append(f"worker={thread_id} shot={shot_global_id}")
    lines.append(f"true observable flips : {np.asarray(obs_shot).astype(int).tolist()}")
    lines.append(f"predecoder prediction : {np.asarray(l1_preds).astype(int).tolist()}")
    mismatch = [i for i in range(len(l1_preds)) if l1_preds[i] != obs_shot[i]]
    lines.append(f"mismatched observables: {mismatch}")

    lines.append("")
    lines.append(f"--- DEM error explanations for the {len(error_indices)} errors that fired this shot ---")
    if len(error_indices) == 0:
        lines.append("  (no errors fired)")
    for k in error_indices:
        lines.append(f"  {dem_explanations[k]}")

    lines.append("")
    lines.append(f"--- {len(fired_primitives)} predecoder primitives fired (in order) ---")
    if len(fired_primitives) == 0:
        lines.append("  (no primitives fired)")
    for round_idx, p in fired_primitives:
        where = "subset pass" if round_idx == -1 else f"window {round_idx}"
        # Report the syndromes the primitive ACTUALLY checked, in absolute
        # (round, index) coordinates comparable to the DEM explanations above.
        # (p.syndromes is raw builder metadata and does NOT reflect what the
        # predecoder reads at runtime — especially for edge/space-like primitives.)
        checked = sorted(predecoder.get_checked_syndromes(round_idx, p))
        lines.append(
            f"  [{where}] class={p._class} checked_syndromes(round,idx)={checked} "
            f"observables={sorted(p.observables)}"
        )
    lines.append("#########################################################")

    return "\n".join(lines)
