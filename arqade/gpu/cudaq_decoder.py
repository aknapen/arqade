'''
    Arqade as a CUDA-Q QEC decoder.

    Importing this module registers a decoder plugin named "arqade" with
    CUDA-Q QEC: the batched (hardware) Arqade predecoder, optionally followed
    by any CUDA-Q QEC decoder (the "global decoder") for the shots it cannot
    resolve. It is built like any other CUDA-Q QEC decoder:

        import arqade.gpu.cudaq_decoder
        decoder = qec.get_decoder("arqade", H, O=O, code_name="bb_code",
                                  instance="144,12,12",
                                  global_decoder="nv-qldpc-decoder",
                                  global_decoder_params={...})
        result = decoder.decode_batch(syndromes)

    The parameter names follow CUDA-Q QEC's TensorRT predecoder
    (`global_decoder`, `global_decoder_params`).

    The decoding is hierarchical, like the LER experiment. A shot the
    predecoder resolves (its residual syndrome is zero) takes the predecoder's
    prediction; every other shot goes to the global decoder with its original,
    unpredecoded syndrome. Results are observable flips, one per observable,
    rather than error-mechanism vectors.
'''

from contextlib import nullcontext

import numpy as np
import scipy.sparse as sp
import cudaq_qec as qec

from arqade.gpu.batched import build_predecoder, get_array_module, to_numpy
from arqade.sim.instance import CodeInstance

def _dense_uint8(matrix):
    if sp.issparse(matrix):
        matrix = matrix.toarray()
    return np.ascontiguousarray(np.asarray(matrix) % 2, dtype=np.uint8)

@qec.decoder("arqade")
class ArqadeDecoder:
    '''
        Parameters (keyword arguments to `qec.get_decoder("arqade", H, ...)`):
            H: the check matrix (num_detectors, num_errors), as for any CUDA-Q
                QEC decoder; its rows are the detectors of the shots decoded
            O: the observable matrix (num_observables, num_errors), dense or
                scipy.sparse. Required: Arqade predicts observable flips, and
                O lets the global decoder do the same.
            code_name (str): the code in the Arqade registry
            instance (str | tuple): the built [[n,k,d]] instance, e.g. "25,1,5"
            predecoder_root (str | None): where predecoders are built; defaults
                to the code's own directory
            array_module (str): "cupy" (default, on the GPU) or "numpy"
            cuda_device_id (int): the GPU the predecoder runs on (default 0).
                The global decoder's GPU is set by its own parameters.
            cuda_graph_shots (int | None): with "cupy", the predecoder runs as
                a CUDA graph (`arqade.gpu.graphed`) replayed for this many
                shots at a time; None (default) takes its default size, and 0
                runs it without a graph
            num_stages_removed (int): stages to remove from the end of the
                predecoder's pipeline, before its subset stages (default 0;
                see `CodeInstance.load_pipeline`)
            global_decoder (str | None): the CUDA-Q QEC decoder for shots the
                predecoder can't resolve; without one, those shots get the
                predecoder's partial prediction and are not converged
            global_decoder_params (dict | None): the global decoder's
                parameters. `O` is passed to it automatically.
    '''
    def __init__(self, H, *, O, code_name, instance, predecoder_root=None,
                 array_module="cupy", cuda_device_id=0, cuda_graph_shots=None,
                 num_stages_removed=0, global_decoder=None, global_decoder_params=None,
                 **kwargs):
        qec.Decoder.__init__(self, H)
        if kwargs:
            raise ValueError(f"unknown arqade decoder parameters: {sorted(kwargs)}")

        self.inst = CodeInstance.load(code_name, instance, predecoder_root)
        num_detectors = H.shape[0]
        if num_detectors != self.inst.circuit.num_detectors:
            raise ValueError(f"H has {num_detectors} rows, but {code_name} {self.inst.instance} "
                             f"has {self.inst.circuit.num_detectors} detectors")

        self.O = _dense_uint8(O)
        if self.O.shape != (self.inst.num_observables, H.shape[1]):
            raise ValueError(f"O must have shape ({self.inst.num_observables}, {H.shape[1]}), "
                             f"got {self.O.shape}")

        self.xp = get_array_module(array_module)
        self.cuda_device_id = cuda_device_id
        with self._device():
            self.predecoder = build_predecoder(self.inst, array_module, cuda_graph_shots,
                                               num_stages_removed)

        self.global_decoder = None
        if global_decoder is not None:
            # nv-qldpc-decoder only accepts O as a dense uint8 array (Phase 0, Q3)
            self.global_decoder = qec.get_decoder(global_decoder, H, O=self.O,
                                                  **(global_decoder_params or {}))

    def _device(self):
        if self.xp is np:
            return nullcontext()
        return self.xp.cuda.Device(self.cuda_device_id)

    def _global_observables(self, result):
        '''
            The global decoder's predictions as observable flips: decoders
            given O already return them; others return error mechanisms,
            which O maps to observable flips.
        '''
        result = np.asarray(result)
        estimate = (result > 0.5).astype(np.uint8)
        if result.shape[1] == self.O.shape[0]:
            return estimate
        return (estimate @ self.O.T.astype(np.int64)) % 2

    def decode_batch(self, syndromes):
        '''
            Decodes a batch of shots.

            Returns:
                qec.BatchDecoderResult: `result` is (num_shots,
                    num_observables), the predicted observable flips (0.0 or
                    1.0); `converged` is whether each shot was resolved, by the
                    predecoder or the global decoder. Per-shot statistics are
                    arrays in `batch_opt_results`: "predecoded" (bool, the
                    predecoder resolved the shot), "input_weight" and
                    "residual_weight" (detection events before and after
                    predecoding), and "fire_counts" (how often each primitive
                    fired, per window, summed over the batch).
        '''
        syndromes = np.ascontiguousarray(syndromes, dtype=np.uint8)
        with self._device():
            predecoded = self.predecoder.decode_shots(syndromes)
            obs_flips = to_numpy(predecoded.obs_flips)
            complex_mask = to_numpy(predecoded.complex_mask)
            stats = {
                "predecoded": ~complex_mask,
                "input_weight": to_numpy(predecoded.input_weight),
                "residual_weight": to_numpy(predecoded.residual_weight),
                "fire_counts": to_numpy(predecoded.fire_counts),
            }

        result = obs_flips.astype(np.float64)
        converged = ~complex_mask
        needs_decoder = np.flatnonzero(complex_mask)
        if self.global_decoder is not None and needs_decoder.size:
            decoded = self.global_decoder.decode_batch(syndromes[needs_decoder])
            result[needs_decoder] = self._global_observables(decoded.result)
            converged[needs_decoder] = np.asarray(decoded.converged, dtype=bool)

        return qec.BatchDecoderResult(result, converged, [None] * len(syndromes), stats)

    def decode(self, syndrome):
        '''
            Decodes one shot; see `decode_batch`. Its statistics are in
            `opt_results`, without the fire counts.
        '''
        batch = self.decode_batch(np.asarray(syndrome)[np.newaxis, :])
        stats = batch.batch_opt_results

        result = qec.DecoderResult()
        result.result = batch.result[0].tolist()
        result.converged = bool(batch.converged[0])
        result.opt_results = {key: int(stats[key][0]) if key != "predecoded" else bool(stats[key][0])
                              for key in ("predecoded", "input_weight", "residual_weight")}
        return result
