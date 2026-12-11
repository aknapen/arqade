'''
    The batched predecoder: runs a compiled predecoder (`PredecoderTables`) on
    a whole batch of shots at once with matrix operations, on the CPU (NumPy)
    or an NVIDIA GPU (CuPy).

    For one stage with primitive matrix H, weights w and observable matrix O,
    applied to the window state S of every shot (one row per shot):

        F = [S Hᵀ == w]     which primitives fire (all their syndromes are active)
        S = S - F H         clear the syndromes of the fired primitives
        L = L + F O         accumulate their observable flips (mod 2 at the end)

    The subtraction is exact because a stage's primitives never share a
    syndrome and only fire when all their syndromes are 1.
'''

from dataclasses import dataclass

import numpy as np

from arqade.gpu.tables import PredecoderTables

def get_array_module(name: str):
    '''
        Returns:
            the array module "numpy" or "cupy" names
    '''
    if name == "numpy":
        return np
    if name == "cupy":
        import cupy
        return cupy
    raise ValueError(f"array module must be 'numpy' or 'cupy', got {name!r}")

def to_numpy(array):
    '''
        Returns `array` as a NumPy array, copying it off the GPU if needed.
    '''
    return array.get() if hasattr(array, "get") else np.asarray(array)

def build_predecoder(inst, array_module: str = "cupy", cuda_graph_shots: int | None = None,
                     num_stages_removed: int = 0, window_masks: bool | None = None):
    '''
        The fastest batched predecoder of a built code instance's hardware
        Arqade for an array module: on the GPU, the CUDA graph predecoder
        (`arqade.gpu.graphed`), unless `cuda_graph_shots` is 0.

        Parameters:
            inst (arqade.sim.instance.CodeInstance): the code instance
            array_module (str): "cupy" (the GPU) or "numpy"
            cuda_graph_shots (int | None): with "cupy", shots per replay of
                the CUDA graph; None takes its default size, and 0 runs
                `BatchedPredecoder` instead
            num_stages_removed (int): stages to remove from the end of the
                pipeline (see `CodeInstance.load_pipeline`)
            window_masks (bool | None): whether each decode window runs only
                the primitives valid in it (see
                `CodeInstance.resolve_window_masks`; None: if the instance
                has masks)

        Returns:
            BatchedPredecoder | GraphedPredecoder: built on the current device
    '''
    xp = get_array_module(array_module)
    if xp is np or cuda_graph_shots == 0:
        return BatchedPredecoder.from_instance(inst, xp=xp, num_stages_removed=num_stages_removed,
                                               window_masks=window_masks)

    from arqade.gpu.graphed import DEFAULT_GRAPH_SHOTS, GraphedPredecoder
    return GraphedPredecoder.from_instance(inst, cuda_graph_shots or DEFAULT_GRAPH_SHOTS,
                                           num_stages_removed, window_masks)

def tables_from_instance(inst, num_stages_removed: int = 0, window_masks: bool | None = None):
    '''
        Returns:
            PredecoderTables: a built code instance's hardware Arqade,
                compiled (see `build_predecoder` for the parameters)
    '''
    pipeline = inst.load_pipeline(num_stages_removed)
    return PredecoderTables.from_arqade_pipeline(
        pipeline, inst.num_syndromes, inst.syndrome_rounds, inst.num_observables, inst.layout,
        window_masks=inst.resolve_window_masks(window_masks)
    )

@dataclass
class PredecodeResult:
    '''
        The batched predecoder's output for a batch of shots, as arrays of the
        array module it ran with.

        Attributes:
            obs_flips: (num_shots, num_observables) uint8, the predecoder's
                observable predictions
            complex_mask: (num_shots,) bool, whether each shot's residual
                syndrome is non-zero (it needs the decoder)
            residual: (num_shots, R*N) uint8 residual syndromes, if requested
            fire_counts: (R+1, num_primitives) int64, how many shots each
                primitive fired in, per decode window (rows 0..R-1) and in the
                subset pass (row R)
            input_weight: (num_shots,) int32, detection events per shot
            residual_weight: (num_shots,) int32, residual detection events per shot
    '''
    obs_flips: object
    complex_mask: object
    residual: object
    fire_counts: object
    input_weight: object
    residual_weight: object

@dataclass
class _DeviceStage:
    H: object # (P, 2N)
    HT: object # (2N, P), contiguous for the firing product
    weights: list # (P,) per window class (see `Stage.class_weights`)
    O: object # (P, K)
    offset: int

def check_num_detectors(tables: PredecoderTables, num_detectors: int):
    N, R = tables.num_syndromes, tables.syndrome_rounds
    if tables.layout is not None and num_detectors != tables.layout.num_detectors:
        raise ValueError(f"expected {tables.layout.num_detectors} detectors per shot, "
                         f"got {num_detectors}")
    if num_detectors > R * N and tables.layout is None:
        raise ValueError(f"{num_detectors} detectors do not fit in {R} rounds of {N} syndromes")

class BatchedPredecoder:
    '''
        Parameters:
            tables (PredecoderTables): the compiled predecoder
            xp: the array module to run with (numpy or cupy)
            dtype: the dtype of the matrix products. Every count involved is a
                small integer, so float32 (which BLAS and cuBLAS multiply fast)
                is exact.
    '''
    def __init__(self, tables: PredecoderTables, xp=np, dtype=np.float32):
        self.tables = tables
        self.xp = xp
        self.dtype = dtype

        # Copy the stage matrices to the array module (e.g. the GPU) once
        self._window_stages = [self._to_device(s) for s in tables.window_stages]
        self._subset_stages = [self._to_device(s) for s in tables.subset_stages]

        # Where the tracked detectors go in a shot's buffer (after its empty
        # first round), unless detector j is simply syndrome j
        layout = tables.layout
        self._tracked = None if layout is None else xp.asarray(layout.tracked)
        self._columns = (None if layout is None else
                         xp.asarray(layout.columns + tables.num_syndromes))

    @classmethod
    def from_instance(cls, inst, xp=np, dtype=np.float32, num_stages_removed: int = 0,
                      window_masks: bool | None = None):
        '''
            Builds the batched predecoder of a built code instance's hardware
            (pipelined) Arqade, the only predecoder ported to the GPU.

            Parameters:
                inst (arqade.sim.instance.CodeInstance): the code instance
                xp: the array module to run with (numpy or cupy)
                dtype: the dtype of the matrix products
                num_stages_removed (int): stages to remove from the end of
                    the pipeline (see `CodeInstance.load_pipeline`)
                window_masks (bool | None): see `build_predecoder`
        '''
        return cls(tables_from_instance(inst, num_stages_removed, window_masks), xp=xp,
                   dtype=dtype)

    def _to_device(self, stage):
        xp = self.xp
        H = xp.asarray(stage.H, dtype=self.dtype)
        weights = [xp.asarray(stage.class_weights(c), dtype=self.dtype)
                   for c in range(self.tables.window_period)]
        return _DeviceStage(H, xp.ascontiguousarray(H.T), weights,
                            xp.asarray(stage.O, dtype=self.dtype), stage.offset)

    def _run_stage(self, stage, window, obs_sum, fire_counts, row):
        # Which primitives fire in each shot: all of their syndromes are
        # active, and they are enabled in this window (row)
        weights = stage.weights[self.tables.window_class(row)]
        fired = (window @ stage.HT == weights).astype(self.dtype)

        # Clear the syndromes they used (in place, in the shared buffer) and
        # accumulate the observables they flip
        window -= fired @ stage.H
        obs_sum += fired @ stage.O

        num_primitives = stage.H.shape[0]
        fire_counts[row, stage.offset:stage.offset + num_primitives] += \
            fired.sum(axis=0).astype(fire_counts.dtype)

    def decode_shots(self, dets, return_residual: bool = False):
        '''
            Predecodes a batch of shots.

            Parameters:
                dets: (num_shots, num_detectors) detectors of each shot, as a
                    NumPy array or an array of the predecoder's array module,
                    placed in the syndromes as the tables' layout says
                    (`arqade.sim.syndromes.SyndromeLayout.to_rounds`). It is
                    not modified.
                return_residual (bool): whether to return the residual syndromes

            Returns:
                PredecodeResult: the predictions, on the predecoder's array module
        '''
        xp, tables = self.xp, self.tables
        N, R = tables.num_syndromes, tables.syndrome_rounds
        dets = xp.asarray(dets)
        num_shots, num_detectors = dets.shape
        check_num_detectors(tables, num_detectors)

        # One buffer of R+2 rounds per shot: an empty "previous" round for the
        # first window, the R rounds of syndromes, and an empty "current" round
        # for the subset pass. Window r is the view of rounds r and r+1, so
        # what a window leaves of its current round is the next window's
        # previous round without any copying.
        buffer = xp.zeros((num_shots, (R + 2) * N), dtype=self.dtype)
        if self._columns is None:
            buffer[:, N:N + num_detectors] = dets
        else:
            buffer[:, self._columns] = dets[:, self._tracked]
        input_weight = buffer[:, N:(R + 1) * N].sum(axis=1).astype(xp.int32)

        obs_sum = xp.zeros((num_shots, tables.num_observables), dtype=self.dtype)
        fire_counts = xp.zeros((R + 1, tables.num_primitives), dtype=xp.int64)

        for r in range(R):
            window = buffer[:, r * N:(r + 2) * N]
            for stage in self._window_stages:
                self._run_stage(stage, window, obs_sum, fire_counts, r)

        # The subset pass: the final round as the previous round of an
        # otherwise empty window
        window = buffer[:, R * N:(R + 2) * N]
        for stage in self._subset_stages:
            self._run_stage(stage, window, obs_sum, fire_counts, R)

        residual = buffer[:, N:(R + 1) * N]
        residual_weight = residual.sum(axis=1).astype(xp.int32)
        return PredecodeResult(
            obs_flips=(obs_sum % 2).astype(xp.uint8),
            complex_mask=residual_weight > 0,
            residual=residual.astype(xp.uint8) if return_residual else None,
            fire_counts=fire_counts,
            input_weight=input_weight,
            residual_weight=residual_weight,
        )
