'''
    The directional tile codes published for hardware with hexagonal (degree-3)
    connectivity. Everything is shared with the square instances in
    `arqade.codes.directional_tile_code`; this module only exists so the hex
    instances can be registered as a code of their own, since some [[n,k,d]]
    (e.g. [[52,10,3]]) are published for both connectivities.
'''

from arqade.codes.directional_tile_code import directional_tile_code as _dtc


def get_code_and_circuits(params: tuple[int, int, int], p: float, noise_model: str,
                          routing=None):
    # Routing defaults to `directional_tile_code.ROUTING`, shared with the square instances
    return _dtc.get_code_and_circuits(params, p, noise_model, connectivity="hex",
                                      routing=routing)
