'''
    Statistics about what the predecoder did, gathered alongside the logical
    error counts. Every statistic is additive (a count, a sum or a histogram),
    so it pools across tasks, checkpoints and runs the way the error counts do.
'''

import numpy as np

# Wall-clock seconds spent in each phase, summed over tasks (CPU engine: over
# its worker processes; GPU engine: over its batches, where sampling is only
# the time spent waiting for samples, the rest overlapping the GPU's work)
PHASES = ("sampling", "predecoding", "decoding")

def shot_stats(dets: np.ndarray, obs: np.ndarray, complex_mask: np.ndarray,
               residual_weight: np.ndarray):
    '''
        The additive statistics of a chunk of shots.

        Parameters:
            dets (np.ndarray): (num_shots, num_detectors) detectors
            obs (np.ndarray): (num_shots, num_observables) true observable flips
            complex_mask (np.ndarray): (num_shots,) whether each shot needed the
                decoder
            residual_weight (np.ndarray): (num_shots,) detection events left
                after predecoding (without a predecoder, all of them)

        Returns:
            dict: shots with no detection events, and those among them whose
                observables flipped (undetectable logical errors); the total
                detection events before and after predecoding; and histograms,
                indexed by weight, of the input syndrome weight (all shots)
                and the residual weight (shots that needed the decoder)
    '''
    num_detectors = dets.shape[1]
    input_weight = dets.sum(axis=1, dtype=np.int64)
    residual_weight = np.asarray(residual_weight, dtype=np.int64)
    trivial = input_weight == 0
    return {
        "num_trivial_shots": int(np.count_nonzero(trivial)),
        "num_undetectable_errors": int(np.count_nonzero(trivial & np.any(obs, axis=1))),
        "input_weight_sum": int(input_weight.sum()),
        "residual_weight_sum": int(residual_weight.sum()),
        "input_weight_hist": np.bincount(input_weight, minlength=num_detectors + 1).tolist(),
        "residual_weight_hist": np.bincount(residual_weight[np.asarray(complex_mask, bool)],
                                            minlength=num_detectors + 1).tolist(),
    }

def phase_seconds(sampling: float, predecoding: float, decoding: float):
    return {f"seconds_{phase}": float(t)
            for phase, t in zip(PHASES, (sampling, predecoding, decoding))}

def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None

def summarize(stats: dict, num_shots: int, tables=None):
    '''
        Summarizes a point's pooled statistics.

        Parameters:
            stats (dict): the point's summed statistics: the `LER_COUNTS`, the
                `shot_stats`, the `phase_seconds`, and optionally "fire_counts"
                ((R+1, num_primitives) fires per decode window and in the
                subset pass, from the batched predecoder)
            num_shots (int): shots in the point
            tables (PredecoderTables | None): the compiled predecoder, which
                labels the fire counts with stages and classes

        Returns:
            tuple[dict, dict]: a JSON-serializable summary for the results
                file, and the arrays for the detail file
    '''
    trivial = stats.get("num_trivial_shots", 0)
    nontrivial = num_shots - trivial
    l1_shots, l2_shots = stats["num_l1_shots"], stats["num_l2_shots"]
    input_sum = stats.get("input_weight_sum", 0)
    residual_sum = stats.get("residual_weight_sum", 0)

    summary = {
        # Shots the predecoder resolved, of all shots and of those with
        # detection events (shots without any count as resolved)
        "coverage": _ratio(l1_shots, num_shots),
        "coverage_nontrivial": _ratio(l1_shots - trivial, nontrivial),
        "num_trivial_shots": trivial,
        "num_undetectable_errors": stats.get("num_undetectable_errors", 0),
        # Logical error rate of each level on the shots it resolved
        "ler_predecoded": _ratio(stats["num_l1_errors"], l1_shots),
        "ler_decoded": _ratio(stats["num_l2_errors"], l2_shots),
        "mean_input_weight": _ratio(input_sum, num_shots),
        "mean_residual_weight": _ratio(residual_sum, num_shots),
        # Fraction of detection events the predecoder cleared
        "density_reduction": None if not input_sum else 1 - residual_sum / input_sum,
        # Fraction of the shots that would be sent to the decoder without a
        # predecoder (those with detection events) that no longer are
        "decoder_bandwidth_reduction": None if not nontrivial else 1 - l2_shots / nontrivial,
        "seconds": {phase: stats.get(f"seconds_{phase}", 0.0) for phase in PHASES},
    }

    detail = {key: np.asarray(stats[key], dtype=np.int64)
              for key in ("input_weight_hist", "residual_weight_hist") if key in stats}

    if "fire_counts" in stats and tables is not None:
        fires = np.asarray(stats["fire_counts"], dtype=np.int64)
        R = tables.syndrome_rounds
        classes = np.asarray(tables.classes)
        stage_of = np.zeros(tables.num_primitives, dtype=np.int64)
        for k, stage in enumerate(tables.window_stages):
            stage_of[stage.offset:stage.offset + stage.num_primitives] = k
        by_stage = [int(fires[:, stage_of == k].sum()) for k in range(len(tables.window_stages))]

        summary["fires"] = {
            "decode_windows": int(fires[:R].sum()),
            "subset_pass": int(fires[R].sum()),
            "by_class": {c: int(fires[:, classes == c].sum()) for c in sorted(set(classes))},
            "by_stage": by_stage,
            "stages_never_fired": [k for k, n in enumerate(by_stage) if n == 0],
        }
        detail.update(fire_counts=fires, primitive_class=classes, primitive_stage=stage_of)

    return summary, detail
