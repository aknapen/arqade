'''
    Simulation infrastructure shared by the experiments under experiments/:
    loading built code instances, applying noise, sampling, building
    predecoders and decoders, tallying outcomes, and the argument parsing,
    worker splitting and output layout the experiment scripts have in common.

    Optional experiment dependencies (PyMatching, stimbposd, relay-bp) are
    imported only by the functions that need them, so importing this package
    does not require them.
'''
