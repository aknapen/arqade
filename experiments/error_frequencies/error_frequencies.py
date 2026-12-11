import json
import stim
from os import makedirs, path

import sys
sys.path.append(path.abspath(path.join(path.dirname(__file__), "../../")))

from arqade.dem_classes import load_dem_error_classes
from arqade.sim.instance import CodeInstance


EDGE_CLASSES = [
    "subset",
    "time_like",
    "bulk_space_like",
    "spacetime_like",
    "hook_like",
]

def dem_edge_probabilities(
        errors: list[tuple[stim.DemInstruction, str]]
) -> list[dict]:
    '''
        errors: each DEM error with its class, from `load_dem_error_classes`
    '''
    return [
        {
            'probability': float(instruction.args_copy()[0]),
            'error_class': error_class
        }
        for instruction, error_class in errors
    ]


def dem_edge_class_probabilities(
        edges: list[dict]
) -> dict[str, float]:
    probability_by_edge_class = {}
    edge_number_by_edge_class = {}
    total_prob = 0.0

    for edge in edges:
        edge_class = edge['error_class']
        probability = float(edge['probability'])
        probability_by_edge_class[edge_class] = probability_by_edge_class.get(edge_class, 0.0) + probability
        edge_number_by_edge_class[edge_class] = edge_number_by_edge_class.get(edge_class, 0) + 1
        total_prob += probability
    
    if total_prob == 0.0:
        return {edge_class: 0.0 for edge_class in probability_by_edge_class.keys()}

    return {
        edge_class: probability_by_edge_class[edge_class] / total_prob
        for edge_class in probability_by_edge_class.keys()
    }, edge_number_by_edge_class

def main():
    code_name = "surface_code"
    n,k,d = (9,1,3)
    e = 0.001
    
    # The stored circuit carries the noise the build's error classes were
    # computed from
    inst = CodeInstance.load(code_name, (n, k, d))
    circuit: stim.Circuit = inst.circuit
    dem = circuit.detector_error_model()

    edge_probabilities = dem_edge_probabilities(load_dem_error_classes(inst.directory, dem))
    class_probabilities, class_num_edges = dem_edge_class_probabilities(
        edge_probabilities
    )

    normalized_class_probabilities = {}
    for edge_class in EDGE_CLASSES:
        try:
            normalized_class_probabilities[edge_class] = class_probabilities[edge_class] / class_num_edges[edge_class]
        except:
            continue

    mapped_probability_mass = float(sum(e["probability"] for e in edge_probabilities))
    class_totals = {}
    for edge_class in EDGE_CLASSES:
        try:
            class_totals[edge_class] = mapped_probability_mass * class_probabilities[edge_class]
        except:
            continue
    
    dirname =  f"stats/{code_name}/[[{n},{k},{d}]]/e={e:.4f}/"
    makedirs(dirname, exist_ok=True)
    outfile = dirname + "error_class_frequency.json"

    results = {
        "metadata": {
            "distance": d,
            "error_rate": e,
            "num_qubits": circuit.num_qubits,
        },
        "totals": {
            "num_dem_edges": int(dem.num_errors),
            "num_mapped_dem_edges": int(len(edge_probabilities)),
            "sum_mapped_edge_probabilities": mapped_probability_mass,
        },
        "class_num_edges": class_num_edges,
        "class_totals": class_totals,
        "class_probabilities": class_probabilities,
        "normalized_class_probabilities": normalized_class_probabilities
    }

    with open(outfile, "w") as f:
        json.dump(results, f, indent=4) 




if __name__ == "__main__":
    main()