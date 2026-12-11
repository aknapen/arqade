'''
    Latency constants the decoder settings are derived from.
'''

NS_PER_US = 1000 # nanoseconds per microsecond
NS_PER_BP_ITER = 20 # 20 nanoseconds to complete a single BP iteration (arXiv:2506.01779)

def get_max_bp_iters(distance: int):
    '''
        Calculates the maximum number of BP iterations allowed to process
        d rounds of syndrome data. This assumes 20 ns per-BP-iteration latency
        (arXiv:2506.01779) and generously allocates the full latency budget to
        BP (ignoring additional OSD overheads).

        Parameters:
            distance (int): code distance to be decoded by the BP decoder.
    '''
    per_cycle_latency_ns = distance * NS_PER_US

    return per_cycle_latency_ns // NS_PER_BP_ITER

def get_relay_max_bp_iters(pre_iter: int, num_sets: int, set_max_iter: int):
    '''
        The most BP iterations Relay-BP can run on one shot: the first
        ensemble plus every relay ensemble, each running to its limit.
    '''
    return pre_iter + num_sets * set_max_iter
