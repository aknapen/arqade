'''
    Counting logical errors from per-shot predictions, the same way for every
    simulation engine.
'''

import numpy as np

LER_COUNTS = ("num_l1_shots", "num_l1_errors", "num_l2_shots", "num_l2_errors")
PAIRED_COUNTS = ("num_errors_both", "num_errors_hierarchy_only", "num_errors_decoder_only")

def tally_ler(complex_mask: np.ndarray, pre_obs: np.ndarray, dec_obs: np.ndarray,
              obs: np.ndarray, has_predecoder: bool):
    '''
        Counts the shots each level of the hierarchy resolved and the logical
        errors it made. With a predecoder, a shot the predecoder resolves (its
        residual syndrome is zero, which includes shots whose syndrome was
        already zero) takes the predecoder's prediction; every other shot takes
        the decoder's. Without one, the decoder handles every shot.

        A shot whose syndrome is zero but whose observables flipped is a logical
        error like any other: the hierarchy predicts no flip, which is wrong.

        Parameters:
            complex_mask (np.ndarray): (num_shots,) bool, whether each shot
                needed the decoder (without a predecoder, whether its syndrome
                was non-zero)
            pre_obs (np.ndarray): (num_shots, num_observables) predecoder
                predictions; ignored without a predecoder
            dec_obs (np.ndarray): (num_shots, num_observables) decoder
                predictions, zero for shots the decoder did not run on
            obs (np.ndarray): (num_shots, num_observables) true observable flips
            has_predecoder (bool): whether a predecoder ran

        Returns:
            dict[str, int]: the counts named in `LER_COUNTS`
    '''
    complex_mask = np.asarray(complex_mask, dtype=bool)
    l1 = ~complex_mask if has_predecoder else np.zeros_like(complex_mask)
    pre_wrong = np.any(np.asarray(pre_obs) != obs, axis=1)
    dec_wrong = np.any(np.asarray(dec_obs) != obs, axis=1)

    return {
        "num_l1_shots": int(np.count_nonzero(l1)),
        "num_l1_errors": int(np.count_nonzero(l1 & pre_wrong)),
        "num_l2_shots": int(np.count_nonzero(~l1)),
        "num_l2_errors": int(np.count_nonzero(~l1 & dec_wrong)),
    }

def tally_paired(complex_mask: np.ndarray, pre_obs: np.ndarray, dec_obs: np.ndarray,
                 obs: np.ndarray):
    '''
        Compares, shot by shot, the hierarchy (the predecoder's prediction on
        the shots it resolves, the decoder's on the rest) with the decoder
        alone, for a paired comparison of their logical error rates.

        Parameters:
            complex_mask (np.ndarray): (num_shots,) bool, whether each shot
                needed the decoder
            pre_obs (np.ndarray): (num_shots, num_observables) predecoder
                predictions
            dec_obs (np.ndarray): (num_shots, num_observables) the decoder's
                predictions on every shot (zero, i.e. no flip, on shots
                without detection events)
            obs (np.ndarray): (num_shots, num_observables) true observable flips

        Returns:
            dict[str, int]: the counts named in `PAIRED_COUNTS`: the shots both
                get wrong, only the hierarchy gets wrong, and only the decoder
                alone gets wrong
    '''
    complex_mask = np.asarray(complex_mask, dtype=bool)
    hierarchy = np.where(complex_mask[:, None], dec_obs, pre_obs)
    hierarchy_wrong = np.any(hierarchy != obs, axis=1)
    decoder_wrong = np.any(np.asarray(dec_obs) != obs, axis=1)
    return {
        "num_errors_both": int(np.count_nonzero(hierarchy_wrong & decoder_wrong)),
        "num_errors_hierarchy_only": int(np.count_nonzero(hierarchy_wrong & ~decoder_wrong)),
        "num_errors_decoder_only": int(np.count_nonzero(~hierarchy_wrong & decoder_wrong)),
    }
