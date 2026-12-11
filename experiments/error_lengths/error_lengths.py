import argparse
import numpy as np
import pickle

from multiprocessing import Pool
from os import makedirs, cpu_count, path
from math import floor
import json

import sys
sys.path.append(path.abspath(path.join(path.dirname(__file__), '../..')))

import stim

from qldpc.objects import Pauli

from arqade import utils
from arqade.build_predecoder import MEMORY_BASIS
from arqade.codes import registry
from arqade.errors import ArqadeError
from arqade.noise_models import names as noise_model_names

class SimConfig():
    def __init__(self, num_shots: int, errors_to_detectors: dict, 
                 dem: stim.DetectorErrorModel, thread_id: int):
        self.num_shots = num_shots
        self.errors_to_detectors = errors_to_detectors
        self.dem = dem
        self.thread_id = thread_id

def sim(sim_config):
    num_shots = sim_config.num_shots
    sampler = sim_config.dem.compile_sampler()
    
    max_hop_count_per_shot = []
    for _ in range(num_shots):
        _, _, error_shot = sampler.sample(shots=1, return_errors=True)

        # Collect maximum length error chain for the shot
        max_length_chain = utils.get_max_length_error_chain(
                                    np.flatnonzero(error_shot), 
                                    sim_config.errors_to_detectors)
        max_hop_count_per_shot.append(max_length_chain)
        

    # Record distribution of max length chains
    max_hop_count = max(max_hop_count_per_shot)
    distribution = np.zeros(max_hop_count+1)
    for hop_count in max_hop_count_per_shot:
        distribution[hop_count] += 1

    return distribution

def run_simulation(code_name, code_instances, error_rates, noise_model, 
                   num_shots, output_dir):
    for params in code_instances:
        n,k,d = params
        # Dispatch and instance validation both come from the registry, so an
        # unsupported [[n,k,d]] is reported before any circuit is built
        spec, instance = registry.resolve(code_name, params)

        _, circuits = spec.get_code_and_circuits(instance, error_rates[0], noise_model,
                                                 bases=[MEMORY_BASIS])
        circuit_template = circuits[Pauli.Z]
        batch_size = d

        # Make sure the simulation output directory exists
        dirname = output_dir
        dirname += f"[[{n},{k},{d}]]/"
        makedirs(dirname, exist_ok=True)
        
        mdir = f"metadata/{code_name}/[[{n},{k},{d}]]/"
        fname = mdir + "errors_to_detectors.pkl"

        # UNCOMMENT IF THE MAPPING FOR THIS CODE DISTANCE DOES NOT YET EXIST
        # =======================================================
        dem_template = circuit_template.detector_error_model()
        errors_to_detectors = utils.generate_errors_to_detectors_map(dem_template)
        makedirs(mdir, exist_ok=True) # make sure the metadata directory exists before writing to it
        with open(fname, "wb") as f:
            pickle.dump(errors_to_detectors, f)
        # =======================================================

        with open(fname, "rb") as f:
            errors_to_detectors = pickle.load(f)

        for e in error_rates:
            outfile = dirname + f"e={e:.4f}.json"
            num_threads = cpu_count()

            print(f"Code name: {code_name}, code parameters: [[{n},{k},{d}]], " +
                  f"error_rate: {e}, noise_model: {noise_model}, " +
                  f"num_shots: {num_shots}, num_threads: {num_threads}, " +
                  f"output_dir: {output_dir}")

            # Create Stim circuit for this particular simulation
            _, circuits = spec.get_code_and_circuits(instance, e, noise_model,
                                                     bases=[MEMORY_BASIS])
            dem = circuits[Pauli.Z].detector_error_model()

            # Divide up decoding workloads into batches for each thread
            num_shots_per_thread = floor(num_shots / num_threads)
            remaining_shots = num_shots % num_threads

            # Configure simulation parameters to provide to each thread
            sim_configs = []
            for t in range(num_threads):
                if t < num_threads - 1:
                    config = SimConfig(num_shots_per_thread, 
                                       errors_to_detectors, dem, t)
                # Last thread may have some extra batches to process
                else:
                    config = SimConfig(num_shots_per_thread+remaining_shots,
                                       errors_to_detectors, dem, t)
                
                sim_configs.append(config)
          
            # Divide simulation trials over the available threads in the system
            with Pool(num_threads) as p:
                sim_data = p.map(sim, sim_configs)
                
                max_hop_count = max(len(data) for data in sim_data)
                final_distribution = np.zeros(max_hop_count)
                for data in sim_data:
                    for i in range(final_distribution.shape[0]):
                        if i < len(data):
                            final_distribution[i] += data[i]
                        else:
                            break
        
                results = {}
                for length in range(final_distribution.shape[0]):
                    percentage = 100*(final_distribution[length] / num_shots)
                    print(f"Hop count = {length}: {percentage}")
                    results[length] = percentage

                with open(outfile, "w") as f:
                    json.dump(results, f)

def parse_simulation_args():
    parser = argparse.ArgumentParser()

    # Parse command-line options
    parser.add_argument("-f", "--arg_file", help="Path to JSON file containing simulation arguments.")
    # -c and -i come from the code registry, so the accepted codes
    # cannot drift from the codes that actually exist
    registry.add_code_arguments(
        parser,
        default_code="surface_code",
        code_help="QEC code to simulate"
    )
    parser.add_argument("-e", "--error_rates", help="Physical error rates to simulate", nargs="*")
    parser.add_argument("-m", "--noise_model", help="Noise model to use for generating errors",
                        choices=noise_model_names(),
                        default="si1000")
    parser.add_argument("-n", "--num_shots", type=int, help="Number of syndrome shots to simulate",
                        default=100_000)
    parser.add_argument("-o", "--output_dir", help="Output statistics directory",
                        default="stats/")

    args = parser.parse_args()
    
    # Parse JSON file containing simulation arguments
    if args.arg_file:
        with open(args.arg_file, "r") as f:
            sim_args = json.load(f)

            try:
                code_name = sim_args["code_name"]
                code_instances = [tuple(i) 
                                  for i in sim_args["code_instances"]]
                error_rates = sim_args["error_rates"]
                noise_model = sim_args["noise_model"]
                num_shots = sim_args["num_shots"]
                output_dir = sim_args["output_dir"]
            
            except Exception as e:
                print("[ERROR] The following exception was raised while parsing simulation arguments")
                print(e)
                print("This is possibly due to omitting necessary arguments in the input JSON file.")
                exit(1)
        
    else:
        # Defaults
        code_name = args.code_name
        code_instances = [(9,1,3)]
        error_rates = [0.01, 0.005, 0.001, 0.0005, 0.0001]
        noise_model = args.noise_model
        num_shots = args.num_shots
        output_dir = args.output_dir

        # Override defaults if specified
        if args.code_instances:
            code_instances = []
            for instance in args.code_instances:
                try:
                    params = instance.split(",")
                    n,k,d = tuple(params)
                    code_instances.append((int(n),int(k),int(d)))
                except:
                    raise RuntimeError("Code instances improperly formatted. " \
                                    "They must be given as space-separated n,k,d tuples " \
                                    "(e.g., n1,k1,d1 n2,k2,d2, etc.)")

        if args.error_rates:
            error_rates = [float(e) for e in args.error_rates]

    for e in error_rates:
        if e < 0:
            print("[ERROR] Negative physical error rate specified.")
            exit(1)
        
    if output_dir[-1] != "/":
        output_dir += "/"
    output_dir += f"{code_name}/{noise_model}/"

    return (code_name, code_instances, error_rates, noise_model, num_shots, output_dir)
                            
def main():
    (code_name, code_instances, error_rates, noise_model, num_shots, output_dir) = parse_simulation_args()

    run_simulation(code_name, code_instances, error_rates, noise_model, num_shots, output_dir)

if __name__ == "__main__":
    try:
        main()
    except ArqadeError as error:
        # Arqade's own errors report a bad request or bad data on disk, not a
        # crash, so they are shown without a traceback
        raise SystemExit(f"[ERROR] {error}")