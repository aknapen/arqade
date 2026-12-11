import argparse
import json
import stim
import numpy as np
from os import makedirs, path

import sys
sys.path.append(path.abspath(path.join(path.dirname(__file__), "../../")))

from arqade import utils
from arqade.dem_classes import load_dem_error_classes
from arqade.sim.instance import CodeInstance


EDGE_CLASS_TO_LABEL = {
    (0, 0): "subset",
    (0, 1): "time_like",
    (1, 0): "bulk_space_like",
    (1, 1): "spacetime_like",
    (2, 1): "hook_like",
}

def build_dem_filters(
        errors: list[tuple[stim.DemInstruction, str]]
) -> list[dict]:
    '''
        errors: each DEM error with its class, from `load_dem_error_classes`
    '''
    timelike_dem_filter = stim.DetectorErrorModel()
    spacelike_dem_filter = stim.DetectorErrorModel()
    spacetimelike_dem_filter = stim.DetectorErrorModel()
    hooklike_dem_filter = stim.DetectorErrorModel()

    for instruction, _class in errors:
        if _class == "time_like":
            timelike_dem_filter.append(instruction)
        elif _class in ["bulk_space_like", "subset"]:
            spacelike_dem_filter.append(instruction)
        elif _class == "spacetime_like":
            spacetimelike_dem_filter.append(instruction)
        elif _class == "hook_like":
            hooklike_dem_filter.append(instruction)

    return timelike_dem_filter, spacelike_dem_filter, spacetimelike_dem_filter, hooklike_dem_filter



def main():
    qec_code = "surface_code"
    n,k,d = (9,1,3)

    # The built instance's stored circuit is the one its error classes were
    # computed from, so its DEM is used as is
    inst = CodeInstance.load(qec_code, (n, k, d))
    circuit = inst.circuit
    dem = circuit.detector_error_model()

    timelike_dem_filter, spacelike_dem_filter, spacetimelike_dem_filter, hooklike_dem_filter = build_dem_filters(
        load_dem_error_classes(inst.directory, dem)
    )

    timelike_edge_exps = circuit.explain_detector_error_model_errors(dem_filter=timelike_dem_filter)
    spacelike_edge_exps = circuit.explain_detector_error_model_errors(dem_filter=spacelike_dem_filter)
    spacetimelike_edge_exps = circuit.explain_detector_error_model_errors(dem_filter=spacetimelike_dem_filter)
    hooklike_edge_exps = circuit.explain_detector_error_model_errors(dem_filter=hooklike_dem_filter)

    for i, exp in enumerate(hooklike_edge_exps):
        print(f"Error {i} ({dem[i].args_copy()[0]}): {exp.dem_error_terms}")
        for j, loc in enumerate(reversed(exp.circuit_error_locations)):
            loc = str(loc).replace('\n', '\n\t')
            print(f"\tLocation {j}: {loc}")
        print()




if __name__ == "__main__":
    main()