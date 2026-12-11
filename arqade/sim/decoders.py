'''
    Building the level-2 decoder an experiment asks for, configured the same
    way in every experiment.
'''

from dataclasses import dataclass
from typing import Callable

import numpy as np
import stim

from arqade.sim.constants import get_max_bp_iters

DECODERS = ("mwpm", "bposd", "relaybp5")

# Relay-BP settings (arXiv:2506.01779)
RELAY_GAMMA0 = 0.1 # uniform memory weight for the first ensemble
RELAY_PRE_ITER = 80 # max BP iterations for the first ensemble
RELAY_NUM_SETS = 100 # number of relay ensemble elements
RELAY_SET_MAX_ITER = 60 # max BP iterations per relay ensemble
RELAY_GAMMA_DIST = (-0.24, 0.66) # uniform distribution range for disordered memory weight selection
RELAY_STOP_NCONV = 5 # number of relay solutions to find before stopping

# Shots CUDA-Q's nv-qldpc-decoder decodes in parallel. Its throughput peaks
# around these batch sizes on an A100.
BPOSD_BP_BATCH_SIZE = 4096
RELAY_BP_BATCH_SIZE = 16384

@dataclass
class BpInfo:
    '''
        What BP did on a BP-based decoder's last single-shot decode.

        Attributes:
            iterations (int): BP iterations (Relay-BP: summed over every
                ensemble that ran)
            converged (bool): whether BP converged (BP-OSD: if not, OSD ran)
            relay_legs (int | None): Relay-BP only; the number of ensembles
                that ran
    '''
    iterations: int
    converged: bool
    relay_legs: int | None = None

def bp_iteration_budget(name: str, distance: int, max_bp_iters_scale: int = 1):
    '''
        The most BP iterations a BP-based decoder (`build_decoder`) can run on
        one shot, or None for MWPM.
    '''
    if name == "bposd":
        return max_bp_iters_scale * get_max_bp_iters(distance)
    if name == "relaybp5":
        # The first ensemble, then every relay ensemble, each to its limit
        return RELAY_PRE_ITER + RELAY_NUM_SETS * RELAY_SET_MAX_ITER
    return None

@dataclass
class DecoderHandle:
    '''
        A decoder behind a common interface.

        Attributes:
            name (str): the decoder's name (one of `DECODERS`)
            decode (Callable): maps one shot's detectors, shape (num_detectors,),
                to its predicted observable flips, shape (num_observables,)
            decode_batch (Callable): maps detectors of shape
                (num_shots, num_detectors) to predictions of shape
                (num_shots, num_observables)
            bp_info (Callable | None): BP-based decoders only; what BP did on
                the last `decode` (`BpInfo`)
            max_bp_iterations (int | None): BP-based decoders only; the most
                BP iterations a shot can take (`bp_iteration_budget`)
            impl (object): the library's decoder object
    '''
    name: str
    decode: Callable[[np.ndarray], np.ndarray]
    decode_batch: Callable[[np.ndarray], np.ndarray]
    bp_info: Callable[[], BpInfo] | None = None
    max_bp_iterations: int | None = None
    impl: object = None

def dem_matrices(dem: stim.DetectorErrorModel):
    '''
        The matrix form of a detector error model, which matrix-based decoders
        (relay-bp, CUDA-Q QEC) and samplers take.

        Returns:
            tuple[scipy.sparse.csr_matrix, np.ndarray, scipy.sparse.csr_matrix]:
                the check matrix H (num_detectors, num_errors), uint8; each
                error mechanism's probability (num_errors,), float64; and the
                observable matrix O (num_observables, num_errors), uint8
    '''
    import scipy.sparse as sp
    from relay_bp.stim import CheckMatrices

    matrices = CheckMatrices.from_dem(dem)
    return (sp.csr_matrix(matrices.check_matrix, dtype=np.uint8),
            np.asarray(matrices.error_priors, dtype=np.float64),
            sp.csr_matrix(matrices.observables_matrix, dtype=np.uint8))

def cudaq_decoder_config(name: str, distance: int, priors: np.ndarray,
                         max_bp_iters_scale: int = 1):
    '''
        The CUDA-Q QEC decoder equivalent to `build_decoder(name, ...)`, with
        the same settings. Its implementation differs, so its predictions
        need not match the CPU decoder's shot for shot.

        Parameters:
            name (str): one of `DECODERS`
            distance (int): code distance (sets BP-OSD's BP iteration budget)
            priors (np.ndarray): each error mechanism's probability (from
                `dem_matrices`)
            max_bp_iters_scale (int): BP-OSD only; multiplies that budget

        Returns:
            tuple[str, dict]: the CUDA-Q QEC decoder's name and parameters for
                `qec.get_decoder` (other than the check matrix and `O`)
    '''
    priors = np.asarray(priors, dtype=np.float64)

    if name == "mwpm":
        return "pymatching", {"error_rate_vec": priors, "merge_strategy": "smallest_weight"}

    if name == "bposd":
        # stimbposd's defaults: sum-product BP, then combination-sweep OSD of order 60
        return "nv-qldpc-decoder", {
            "error_rate_vec": priors, "use_sparsity": True,
            "max_iterations": bp_iteration_budget(name, distance, max_bp_iters_scale),
            "bp_method": 0, "use_osd": True, "osd_method": 3, "osd_order": 60,
            "bp_batch_size": BPOSD_BP_BATCH_SIZE,
        }

    if name == "relaybp5":
        # Sequential Relay-BP (composition 1) with disordered min-sum memory
        # (bp_method 3); max_iterations is the per-set limit
        return "nv-qldpc-decoder", {
            "error_rate_vec": priors, "use_sparsity": True,
            "composition": 1, "bp_method": 3,
            "gamma0": RELAY_GAMMA0, "gamma_dist": list(RELAY_GAMMA_DIST),
            "max_iterations": RELAY_SET_MAX_ITER,
            "srelay_config": {"pre_iter": RELAY_PRE_ITER, "num_sets": RELAY_NUM_SETS,
                              "stopping_criterion": "NConv", "stop_nconv": RELAY_STOP_NCONV},
            "bp_batch_size": RELAY_BP_BATCH_SIZE,
        }

    raise ValueError(f"decoder must be one of {DECODERS}, got {name!r}")

def build_decoder(name: str, dem: stim.DetectorErrorModel, distance: int,
                  max_bp_iters_scale: int = 1):
    '''
        Parameters:
            name (str): one of `DECODERS`
            dem (stim.DetectorErrorModel): the error model to decode
            distance (int): code distance, which sets BP-OSD's BP iteration
                budget (`get_max_bp_iters`)
            max_bp_iters_scale (int): BP-OSD only; multiplies that budget

        Returns:
            DecoderHandle: the decoder
    '''
    if name == "mwpm":
        from pymatching import Matching

        decoder = Matching(dem)
        return DecoderHandle(name, decoder.decode, decoder.decode_batch, impl=decoder)

    if name == "bposd":
        from stimbposd import BPOSD

        max_bp_iterations = bp_iteration_budget(name, distance, max_bp_iters_scale)
        decoder = BPOSD(dem, max_bp_iters=max_bp_iterations)

        # stimbposd doesn't expose its ldpc decoder, which records the
        # iterations and convergence of its last decode
        def bp_info():
            bp = decoder._bposd
            return BpInfo(int(bp.iter), bool(bp.converge))

        return DecoderHandle(name, decoder.decode, decoder.decode_batch, bp_info,
                             max_bp_iterations, decoder)

    if name == "relaybp5":
        import relay_bp
        from relay_bp.stim import CheckMatrices

        check_matrices = CheckMatrices.from_dem(dem)
        relayBP = relay_bp.RelayDecoderF32(
            check_matrix=check_matrices.check_matrix,
            error_priors=check_matrices.error_priors,
            gamma0=RELAY_GAMMA0,
            pre_iter=RELAY_PRE_ITER,
            num_sets=RELAY_NUM_SETS,
            set_max_iter=RELAY_SET_MAX_ITER,
            gamma_dist_interval=RELAY_GAMMA_DIST,
            stop_nconv=RELAY_STOP_NCONV,
        )
        decoder = relay_bp.ObservableDecoderRunner(
            relayBP, check_matrices.observables_matrix, include_decode_result=False
        )

        # relay-bp only accepts uint8 detectors. A single-shot decode is the
        # detailed one (from the relay/ fork), which also reports what BP
        # did. The batch decode shows a progress bar by default, which would
        # be noise from every worker.
        last = [None]
        def decode(dets):
            last[0] = decoder.decode_observables_detailed(
                np.ascontiguousarray(dets, dtype=np.uint8))
            return last[0].observables

        def bp_info():
            result = last[0]
            return BpInfo(int(result.iterations), bool(result.converged),
                          int(result.num_relay_legs))

        def decode_batch(dets):
            return decoder.decode_observables_batch(
                np.ascontiguousarray(dets, dtype=np.uint8), parallel=False, progress_bar=False
            )

        return DecoderHandle(name, decode, decode_batch, bp_info,
                             bp_iteration_budget(name, distance), decoder)

    raise ValueError(f"decoder must be one of {DECODERS}, got {name!r}")
