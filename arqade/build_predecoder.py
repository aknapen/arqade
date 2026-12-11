import argparse
from os import makedirs
from pathlib import Path

from qldpc.objects import Pauli
from arqade.arqade_builder import ArqadeBuilder
from arqade.build_files import save_code, save_primitives
from arqade.circuit_layout import CircuitLayout
from arqade.codes import registry
from arqade.dem_classes import DEM_CLASSES_FILE, save_dem_error_classes
from arqade.errors import ArqadeError
from arqade.noise_models import names as noise_model_names

# The memory experiment predecoders are built for, and the experiments run: the
# X-basis one, whose X checks detect the Z errors its circuit (circuits[Pauli.Z])
# models. Instances that lack it are refused (`registry.UnsupportedBasis`).
MEMORY_BASIS = "X"

# Files builds stored before circuit.stim, code.json, primitives.json and
# dem_error_classes.json, removed when a build is redone in the same folder
LEGACY_FILES = ("code.pkl", "primitive_classes.pkl", "pipeline.pkl", "window_masks.pkl",
                "dem_edges_to_classes.pkl")


def make_builder(spec: registry.CodeSpec, instance: registry.Instance,
                 noise_model: str):
    '''
        Constructs a code instance, its syndrome measurement circuits, and the
        `ArqadeBuilder` that generates its predecoder.

        Shared with the experiments that study predecoder construction, so they
        operate on exactly the builder configuration a real build uses.

        Parameters:
            spec (registry.CodeSpec): the code to build
            instance (registry.Instance): a validated instance of that code
            noise_model (str): noise model of the SM circuits

        Returns:
            (tuple): the code object, its SM circuits keyed by Pauli, and the
                     builder for the Z-basis memory circuit
    '''
    # error rate doesn't really matter here
    code, circuits = spec.get_code_and_circuits(instance, 0.0001, noise_model,
                                                bases=[MEMORY_BASIS])

    # Codes whose circuits need analysis to find detector rounds and slots
    # provide their own layout, which describes detectors of both bases; only
    # the X checks, which detect the Z errors this circuit models, are
    # considered. The rest declare `num_checks_x` detectors of a single basis
    # per round in a fixed stabilizer order.
    if hasattr(code, "circuit_layout"):
        layout = code.circuit_layout(Pauli.Z)
        detectors = [d.id for d in layout.detectors(basis=Pauli.X)]
    else:
        # How to find the code's data qubits in the Stim SM circuit is a
        # per-code trait recorded on the spec
        layout = CircuitLayout.regular(circuits[Pauli.Z], code.num_checks_x,
                                       spec.extract_data_qubit_ids(code))
        detectors = None

    builder = ArqadeBuilder(circuits[Pauli.Z], layout, detectors=detectors)

    return code, circuits, builder

def build_predecoder(code_name: str, code_instances: list[tuple],
                     noise_model: str, pipeline: bool, output_dir: str):
    '''
        Builds an Arqade predecoder for a given qLDPC code and noise
        model.

        Every requested instance is validated against the code registry before
        any construction starts, so an unsupported [[n,k,d]] (or one without
        the memory basis predecoders are built for) is reported immediately
        rather than after the preceding instances have been built.

        Parameters:
            code_name (str):
                name of the qLDPC code for which to build the predecoder
            code_instances (list[tuple]):
                list of the instances of the qLDPC code for which to
                build the predecoder, where each instance is specified
                using [[n,k,d]] notation
            noise_model (str):
                noise model for which to build the predecoder
            pipeline (bool):
                specifies whether or not to build the pipelined
                ("hardware") version of Arqade, which is faster to
                simulate
            output_dir (str):
                directory in which to save the built predecoder

        Raises:
            registry.UnknownCode: if `code_name` is not a registered code
            registry.UnsupportedInstance: if any requested instance cannot be
                                          built by that code
            registry.UnsupportedBasis: if any requested instance has no
                                       `MEMORY_BASIS` memory experiment
    '''
    spec, instances = registry.resolve_all(code_name, code_instances)
    for instance in instances:
        spec.require_bases(instance, [MEMORY_BASIS])

    for instance in instances:
        print(f"[INFO] Generating predecoding primitives for {instance} {spec.name}...")

        code, circuits, builder = make_builder(spec, instance, noise_model)
        results_dir = str(Path(output_dir) / str(instance)) + "/"

        makedirs(results_dir, exist_ok=True)

        primitive_classes = builder.generate_primitives()
        print("[INFO] Predecoding primitives generated.", flush=True)

        # The circuit, and what else the simulations need: the observables,
        # and where each detector goes in the syndrome buffer, exactly as the
        # primitives were built against it. circuit_variant says how the
        # circuit differs from the code's published one, if it does (e.g.
        # "reset_only"); it is recorded with every result
        save_code(results_dir, circuits[Pauli.Z], code.get_logical_ops(Pauli.X),
                  builder.num_syndromes_per_round, code.num_qubits, builder.layout,
                  getattr(code, "circuit_variant", None))

        # The class of every error of the circuit's DEM, for the experiments
        # that study them (`arqade.dem_classes`)
        dem_errors, dem_classes = builder.generate_dem_error_classes()
        save_dem_error_classes(Path(results_dir) / DEM_CLASSES_FILE, dem_errors, dem_classes)

        pipeline_stages = masks = None
        if pipeline:
            print(f"[INFO] Constructing pipeline for {instance} {spec.name}...")
            pipeline_stages = builder.generate_pipeline_stages()
            for i, stage in enumerate(pipeline_stages):
                print(f"Stage: {i}", flush=True)
                for p in stage:
                    print(f"\t{p}", flush=True)

            # Which primitives each decode window runs, for circuits that
            # repeat only every few SM rounds (see `window_masks`)
            masks = builder.generate_window_masks(pipeline_stages)
            print(f"[INFO] Window period: {masks['period']} SM round(s)", flush=True)

        save_primitives(results_dir, primitive_classes, pipeline_stages, masks)

        # What earlier builds stored instead, which nothing reads now
        for name in LEGACY_FILES:
            Path(results_dir, name).unlink(missing_ok=True)

        print(f"[INFO] Finished. All predecoder data written to {results_dir}.")

def parse_simulation_args():
    parser = argparse.ArgumentParser(
        epilog=registry.catalogue(),
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # -c and -i come from the registry, so the accepted codes can never drift
    # from the codes that actually exist
    registry.add_code_arguments(
        parser,
        default_code="surface_code",
        code_help="Error correction code to be decoded"
    )
    parser.add_argument("-m", "--noise_model", help="Noise model to be decoded",
                        choices=noise_model_names(),
                        default="si1000")
    parser.add_argument("-p", "--pipeline", help="Whether to organize generated checks " \
                                                 "into pipeline stages",
                        action="store_true")

    args = parser.parse_args()

    spec, instances = registry.parse_code_selection(args, default_instances=[(9,1,3)])

    output_dir = f"codes/{spec.name}/"

    return (spec.name, instances, args.noise_model, args.pipeline, output_dir)

def main():
    try:
        (code_name, code_instances, noise_model,
         pipeline, output_dir) = parse_simulation_args()

        build_predecoder(code_name, code_instances, noise_model, pipeline, output_dir)
    except ArqadeError as error:
        # Arqade's own errors report a bad request or bad data on disk, not a
        # crash, so they are shown without a traceback
        raise SystemExit(f"[ERROR] {error}")

if __name__ == "__main__":
    main()
