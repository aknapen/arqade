'''
    The batched predecoder as a CUDA graph (Tier B): the same stage updates as
    `BatchedPredecoder`, captured once for a fixed number of shots and
    replayed for every sub-batch of that size.

    The batched predecoder launches a few kernels per stage per window (over a
    thousand per batch for the largest pipelines), each of which does little
    work at small batch sizes. A graph launches them all at once, so the
    launch overhead no longer depends on the number of stages.

    A graph replays the operations it captured on the memory they used, so
    every array the predecoder touches is allocated before capture and kept
    with the graph, and every operation writes into one of them:

    - the products are cuBLAS GEMMs called with each operand's row stride,
      so a window (a strided view of the shot buffer) is used in place rather
      than copied, and with beta = 1 they accumulate into their output
      without a temporary;
    - the firing test overwrites the products in place;
    - row sums (detection events, fire counts) are products with a vector of
      ones.

    Capture runs with an allocator that refuses every request, so an
    operation that allocates is an error rather than a graph that writes into
    memory it no longer owns.

    CuPy refuses cuBLAS calls during stream capture, although cuBLAS supports
    it, so each graph calls the cuBLAS library CuPy loaded through its own
    handle, with a workspace of its own so that cuBLAS never allocates one
    during capture.
'''

import ctypes
from dataclasses import dataclass

import cupy
import numpy as np
from cupy_backends.cuda.libs import cublas

from arqade.gpu.batched import PredecodeResult, check_num_detectors, tables_from_instance
from arqade.gpu.tables import PredecoderTables

# Shots per graph replay: the fastest size measured (2026-10-30, A100), and
# the GPU engine's batch size, so each of its batches is one replay
DEFAULT_GRAPH_SHOTS = 65536
CUBLAS_WORKSPACE_BYTES = 32 * 2 ** 20 # NVIDIA's recommendation for Hopper; more than enough before

_DTYPE = np.float32

# fired = [counts == weight], in place over the counts
_fire = cupy.ElementwiseKernel("T weight", "T counts", "counts = counts == weight ? 1 : 0",
                               "arqade_fire")

# buffer[shot, columns[k]] = dets[shot, tracked[k]] for each shot and tracked
# detector k, in place
_scatter_detectors = cupy.ElementwiseKernel(
    "raw uint8 dets, raw int64 tracked, raw int64 columns, int64 num_detectors, "
    "int64 num_tracked, int64 row_length",
    "raw float32 buffer",
    """
    const long long shot = i / num_tracked, k = i % num_tracked;
    buffer[shot * row_length + columns[k]] = dets[shot * num_detectors + tracked[k]];
    """,
    "arqade_scatter_detectors")

def _refuse_allocation(size):
    raise RuntimeError(f"the predecoder allocated {size} bytes of GPU memory during CUDA graph "
                       f"capture; every array it uses must be allocated beforehand")

_libcublas = None

def _load_libcublas():
    '''
        Returns:
            the cuBLAS library CuPy uses, through ctypes. Importing CuPy's
            binding loads it, and loading it again by its soname returns the
            same library.
    '''
    global _libcublas
    if _libcublas is None:
        major = cublas.getVersion(cupy.cuda.device.get_cublas_handle()) // 10000
        lib = ctypes.CDLL(f"libcublas.so.{major}")
        p, i = ctypes.c_void_p, ctypes.c_int
        lib.cublasCreate_v2.argtypes = [ctypes.POINTER(p)]
        lib.cublasDestroy_v2.argtypes = [p]
        lib.cublasSetStream_v2.argtypes = [p, p]
        lib.cublasSetWorkspace_v2.argtypes = [p, p, ctypes.c_size_t]
        lib.cublasSgemm_v2.argtypes = [p, i, i, i, i, i, p, p, i, p, i, p, p, i]
        _libcublas = lib
    return _libcublas

def _check(status, call):
    if status != 0:
        raise RuntimeError(f"{call} failed with cuBLAS status {status}")

class _Cublas:
    '''
        A cuBLAS handle of our own on the current device, with its own
        workspace. Its pointer mode is the default: alpha and beta are host
        scalars, read when a call is made (or captured).
    '''
    def __init__(self):
        self.lib = _load_libcublas()
        self.handle = ctypes.c_void_p()
        _check(self.lib.cublasCreate_v2(ctypes.byref(self.handle)), "cublasCreate")
        self.workspace = cupy.empty(CUBLAS_WORKSPACE_BYTES, dtype=np.uint8)
        _check(self.lib.cublasSetWorkspace_v2(self.handle, self.workspace.data.ptr,
                                              CUBLAS_WORKSPACE_BYTES), "cublasSetWorkspace")

    def __del__(self):
        if self.handle:
            self.lib.cublasDestroy_v2(self.handle)

    def set_stream(self, stream):
        _check(self.lib.cublasSetStream_v2(self.handle, stream.ptr), "cublasSetStream")

    def gemm(self, a, b, out, alpha, beta):
        '''
            out = alpha * a @ b + beta * out, for 2D row-major float32 arrays
            whose rows may be strided (e.g. a window of the shot buffer), with
            no copies.

            cuBLAS is column-major, and a row-major matrix with row stride ld
            is the column-major transpose with leading dimension ld, so this
            computes outᵀ = bᵀ aᵀ.
        '''
        (m, k), (_, n) = a.shape, b.shape
        assert b.shape[0] == k and out.shape == (m, n)
        lda, ldb, ldo = (_leading_dimension(x) for x in (a, b, out))
        _check(self.lib.cublasSgemm_v2(self.handle, cublas.CUBLAS_OP_N, cublas.CUBLAS_OP_N,
                                       n, m, k, alpha.ctypes.data, b.data.ptr, ldb,
                                       a.data.ptr, lda, beta.ctypes.data, out.data.ptr, ldo),
               "cublasSgemm")

def _leading_dimension(x):
    # The stride of a dimension of size 1 is never used, and CuPy may leave
    # any value there (e.g. in the transpose of a one-primitive stage)
    assert x.dtype == _DTYPE and x.ndim == 2
    rows, cols = x.shape
    assert cols == 1 or x.strides[1] == x.itemsize
    if rows == 1:
        return max(cols, 1)
    ld = x.strides[0] // x.itemsize
    assert ld >= cols
    return ld

@dataclass
class _DeviceStage:
    H: cupy.ndarray # (P, 2N)
    HT: cupy.ndarray # (2N, P)
    weights: list # (P,) per window class (see `Stage.class_weights`)
    O: cupy.ndarray # (P, K)
    offset: int

    @property
    def num_primitives(self):
        return self.H.shape[0]

class _Graph:
    '''
        A captured predecode of `shots` shots with `num_detectors` detectors
        each, and the arrays it reads and writes.

        Before a replay, the shots go in `dets` (zero-padded to `shots`).
        After it, `buffer`, `obs_sum`, `fire_counts`, `input_weight` and
        `residual_weight` hold the results, until the next replay.
    '''
    def __init__(self, predecoder, shots: int, num_detectors: int):
        tables = predecoder.tables
        N, R = tables.num_syndromes, tables.syndrome_rounds
        # What it needs of the predecoder, rather than the predecoder itself:
        # a reference cycle would keep the graph alive until the garbage
        # collector runs, possibly in a forked CPU worker, which cannot free it
        self.tables = tables
        self.window_stages = predecoder.window_stages
        self.subset_stages = predecoder.subset_stages
        self.scalars = predecoder.scalars
        self.tracked, self.columns = predecoder.tracked, predecoder.columns
        self.shots = shots
        self.num_detectors = num_detectors

        # The same layout as BatchedPredecoder: R+2 rounds per shot, the first
        # and last always empty
        self.dets = cupy.zeros((shots, num_detectors), dtype=np.uint8)
        self.buffer = cupy.zeros((shots, (R + 2) * N), dtype=_DTYPE)
        self.obs_sum = cupy.zeros((shots, tables.num_observables), dtype=_DTYPE)
        self.fire_counts = cupy.zeros((R + 1, tables.num_primitives), dtype=_DTYPE)
        self.input_weight = cupy.zeros((shots, 1), dtype=_DTYPE)
        self.residual_weight = cupy.zeros((shots, 1), dtype=_DTYPE)

        # Each stage's products, as the first shots * P entries of one scratch
        # array so that they are contiguous
        max_primitives = max(s.num_primitives for s in self.window_stages)
        self._scratch = cupy.zeros(shots * max_primitives, dtype=_DTYPE)
        self._ones_shots = cupy.ones((1, shots), dtype=_DTYPE)
        self._ones_rounds = cupy.ones((R * N, 1), dtype=_DTYPE)

        # Run once outside capture, so that the kernels are compiled and
        # cuBLAS is initialised before capture begins
        self.cublas = _Cublas()
        current = cupy.cuda.get_current_stream()
        self.cublas.set_stream(current)
        self._run()
        current.synchronize()

        stream = cupy.cuda.Stream(non_blocking=True)
        self.cublas.set_stream(stream)
        with stream, cupy.cuda.using_allocator(_refuse_allocation):
            stream.begin_capture()
            try:
                self._run()
            except BaseException:
                # Report the failure rather than the invalidated capture
                try:
                    stream.end_capture()
                except Exception:
                    pass
                raise
            self.graph = stream.end_capture()

    def _run(self):
        tables = self.tables
        N, R = tables.num_syndromes, tables.syndrome_rounds
        one, minus_one, zero = self.scalars

        self.buffer.fill(0)
        if self.columns is None:
            self.buffer[:, N:N + self.num_detectors] = self.dets
        else:
            num_tracked = len(self.tracked)
            _scatter_detectors(self.dets, self.tracked, self.columns, self.num_detectors,
                               num_tracked, (R + 2) * N, self.buffer,
                               size=self.shots * num_tracked)
        self.obs_sum.fill(0)
        self.fire_counts.fill(0)

        syndromes = self.buffer[:, N:(R + 1) * N]
        self.cublas.gemm(syndromes, self._ones_rounds, self.input_weight, one, zero)

        for r in range(R):
            window = self.buffer[:, r * N:(r + 2) * N]
            for stage in self.window_stages:
                self._run_stage(stage, window, r)

        # The subset pass, on [final round, empty round]
        window = self.buffer[:, R * N:(R + 2) * N]
        for stage in self.subset_stages:
            self._run_stage(stage, window, R)

        self.cublas.gemm(syndromes, self._ones_rounds, self.residual_weight, one, zero)

    def _run_stage(self, stage, window, row):
        one, minus_one, zero = self.scalars
        P = stage.num_primitives
        fired = self._scratch[:self.shots * P].reshape(self.shots, P)

        # fired = [S Hᵀ == w]; S -= fired H; L += fired O
        self.cublas.gemm(window, stage.HT, fired, one, zero)
        _fire(stage.weights[self.tables.window_class(row)], fired)
        self.cublas.gemm(fired, stage.H, window, minus_one, one)
        self.cublas.gemm(fired, stage.O, self.obs_sum, one, one)

        # Fire counts: the column sums of fired
        counts = self.fire_counts[row:row + 1, stage.offset:stage.offset + P]
        self.cublas.gemm(self._ones_shots, fired, counts, one, one)

class GraphedPredecoder:
    '''
        The batched hardware Arqade predecoder on an NVIDIA GPU, as a CUDA
        graph. Its results are those of `BatchedPredecoder` with CuPy.

        Parameters:
            tables (PredecoderTables): the compiled predecoder
            graph_shots (int): shots per graph replay. A batch is predecoded
                in sub-batches of this size, the last one zero-padded. Each
                graph holds about graph_shots * (R+2) * N * 4 bytes of GPU
                memory.

        Graphs are built on the current CuPy device on first use, one per
        number of detectors per shot, and must be replayed on that device.
    '''
    def __init__(self, tables: PredecoderTables, graph_shots: int = DEFAULT_GRAPH_SHOTS):
        if not 0 < graph_shots < 2 ** 24:
            # float32 fire counts are exact up to 2^24
            raise ValueError(f"graph_shots must be in [1, 2^24), got {graph_shots}")
        self.tables = tables
        self.graph_shots = graph_shots
        self.xp = cupy
        self.scalars = tuple(np.array(x, dtype=_DTYPE) for x in (1, -1, 0))

        self.window_stages = [self._to_device(s) for s in tables.window_stages]
        # The subset stages are window stages too, so they share device copies
        by_offset = {s.offset: s for s in self.window_stages}
        self.subset_stages = [by_offset[s.offset] for s in tables.subset_stages]
        # Where the tracked detectors go in a shot's buffer, as in BatchedPredecoder
        layout = tables.layout
        self.tracked = None if layout is None else cupy.asarray(layout.tracked)
        self.columns = (None if layout is None else
                        cupy.asarray(layout.columns + tables.num_syndromes))
        self._graphs = {}

    @classmethod
    def from_instance(cls, inst, graph_shots: int = DEFAULT_GRAPH_SHOTS,
                      num_stages_removed: int = 0, window_masks: bool | None = None):
        '''
            Builds the graphed predecoder of a built code instance's hardware
            (pipelined) Arqade.

            Parameters:
                inst (arqade.sim.instance.CodeInstance): the code instance
                graph_shots (int): shots per graph replay
                num_stages_removed (int): stages to remove from the end of
                    the pipeline (see `CodeInstance.load_pipeline`)
                window_masks (bool | None): see `arqade.gpu.batched.build_predecoder`
        '''
        return cls(tables_from_instance(inst, num_stages_removed, window_masks), graph_shots)

    def _to_device(self, stage):
        H = cupy.asarray(stage.H, dtype=_DTYPE)
        weights = [cupy.asarray(stage.class_weights(c), dtype=_DTYPE)
                   for c in range(self.tables.window_period)]
        return _DeviceStage(H, cupy.ascontiguousarray(H.T), weights,
                            cupy.asarray(stage.O, dtype=_DTYPE), stage.offset)

    def decode_shots(self, dets, return_residual: bool = False):
        '''
            Predecodes a batch of shots; see `BatchedPredecoder.decode_shots`.

            Returns:
                PredecodeResult: the predictions, as CuPy arrays
        '''
        tables = self.tables
        N, R = tables.num_syndromes, tables.syndrome_rounds
        dets = cupy.asarray(dets)
        num_shots, num_detectors = dets.shape
        check_num_detectors(tables, num_detectors)

        graph = self._graphs.get(num_detectors)
        if graph is None:
            graph = self._graphs[num_detectors] = _Graph(self, self.graph_shots, num_detectors)

        obs_flips = cupy.empty((num_shots, tables.num_observables), dtype=np.uint8)
        input_weight = cupy.empty(num_shots, dtype=np.int32)
        residual_weight = cupy.empty(num_shots, dtype=np.int32)
        residual = cupy.empty((num_shots, R * N), dtype=np.uint8) if return_residual else None
        fire_counts = cupy.zeros((R + 1, tables.num_primitives), dtype=cupy.int64)

        for start in range(0, num_shots, graph.shots):
            n = min(graph.shots, num_shots - start)
            graph.dets[:n] = dets[start:start + n]
            graph.dets[n:] = 0
            graph.graph.launch()

            # The padding shots have no detection events, so fire nothing
            fire_counts += graph.fire_counts.astype(cupy.int64)
            obs_flips[start:start + n] = graph.obs_sum[:n] % 2
            input_weight[start:start + n] = graph.input_weight[:n, 0]
            residual_weight[start:start + n] = graph.residual_weight[:n, 0]
            if return_residual:
                residual[start:start + n] = graph.buffer[:n, N:(R + 1) * N]

        return PredecodeResult(
            obs_flips=obs_flips,
            complex_mask=residual_weight > 0,
            residual=residual,
            fire_counts=fire_counts,
            input_weight=input_weight,
            residual_weight=residual_weight,
        )
