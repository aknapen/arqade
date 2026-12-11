'''
    Arqade: a code-agnostic hardware predecoder for qLDPC codes.

    The two entry points most consumers want are:

        from arqade.predecoders import Arqade, Pinball
        from arqade.build_predecoder import build_predecoder

    Nothing is re-exported here on purpose: importing `arqade` stays cheap,
    and pulling in `arqade.predecoders` (numba) or `arqade.build_predecoder`
    (qLDPC) is left to the caller that actually needs it.
'''
