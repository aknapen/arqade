'''
    Loading a built code instance (its circuit.stim, code.json and
    primitives.json; see `arqade.build_files`) from the predecoder output
    directory, and the predecoders built for it.
'''

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stim

from arqade import build_files
from arqade.arqade_builder import PipelineStructureError, count_subset_stages
from arqade.codes import registry
from arqade.errors import ArqadeError
from arqade.predecoders import Arqade, Pinball
from arqade.sim.syndromes import SyndromeLayout

# The level-1 predecoders an experiment can ask for ("None" runs without one)
PREDECODERS = ("Arqade", "Pinball", "None")

class StageRemovalError(ArqadeError):
    '''
        Raised when more pipeline stages are to be removed than a pipeline has
        outside its trailing subset stages.
    '''

def remove_tail_stages(pipeline: list, num_stages_removed: int):
    '''
        Removes stages from the end of a pipeline, as in the remove_stages
        experiment. Trailing subset stages are always kept, because subset
        primitives may cover common errors: the stages removed are the last
        `num_stages_removed` before them.

        Whether a pipeline has subset stages is read off the pipeline itself,
        so changing what counts as a subset primitive only requires
        rebuilding the affected predecoders.

        Returns:
            list[list[Primitive]]: the remaining stages
    '''
    num_subset_stages = count_subset_stages(pipeline)
    num_other_stages = len(pipeline) - num_subset_stages
    if not 0 <= num_stages_removed <= num_other_stages:
        raise StageRemovalError(f"cannot remove {num_stages_removed} stages from a pipeline with "
                                f"{num_other_stages} stages before its {num_subset_stages} "
                                f"trailing subset stages")
    kept = num_other_stages - num_stages_removed
    return pipeline[:kept] + pipeline[num_other_stages:]

@dataclass
class CodeInstance:
    '''
        A code instance whose predecoder has been built.

        Attributes:
            code_name (str): name of the code in the registry
            instance (registry.Instance): the [[n,k,d]] instance
            directory (Path): where the instance's build artifacts live
            circuit (stim.Circuit): the syndrome measurement circuit, as stored
                (apply noise with `arqade.sim.noise.apply_noise`)
            observables (np.ndarray): the code observables being decoded
            num_syndromes (int): syndromes per round
            num_qubits (int): number of data qubits
            layout (SyndromeLayout): where each detector goes in the syndrome
                buffer, as the predecoder was built against it
            circuit_variant (str | None): how the circuit differs from the
                code's published one (e.g. "reset_only"), or None
    '''
    code_name: str
    instance: registry.Instance
    directory: Path
    circuit: stim.Circuit
    observables: np.ndarray
    num_syndromes: int
    num_qubits: int
    layout: SyndromeLayout
    circuit_variant: str | None = None

    @classmethod
    def load(cls, code_name: str, instance, root=None):
        '''
            Loads a built instance, raising `registry.PredecoderNotBuilt` (an
            ArqadeError naming the build command) if it has not been built.

            Parameters:
                code_name (str): name of the code in the registry
                instance (str | tuple | registry.Instance): the instance
                root (Path | str | None): predecoder output root; defaults to
                    the code's own root (arqade/codes for built-in codes)
        '''
        spec, instance = registry.require_built(code_name, instance, root)
        directory = Path(root if root is not None else spec.root) / spec.name / str(instance)

        code = build_files.load_code(directory)

        # d rounds of syndrome measurement, plus the round from the final
        # measurement of the data qubits, unless a saved layout places
        # detectors in more rounds (published circuits may run more than d
        # SM rounds). Builds that saved no layout follow the regular
        # convention of `num_syndromes` detectors per round, in the same
        # order every round.
        syndrome_rounds = instance.d + 1
        circuit, num_syndromes = code["circuit"], code["num_syndromes"]
        if code.get("layout") is not None:
            placed = code["layout"].rounds()
            syndrome_rounds = max(syndrome_rounds, placed[-1] + 1 if placed else 0)
            layout = SyndromeLayout.from_circuit_layout(code["layout"], syndrome_rounds)
        else:
            layout = SyndromeLayout.regular(circuit.num_detectors, num_syndromes,
                                            syndrome_rounds)
        if (layout.num_detectors, layout.num_slots) != (circuit.num_detectors, num_syndromes):
            raise ArqadeError(f"{directory}: the saved layout places {layout.num_detectors} "
                              f"detectors in {layout.num_slots} slots per round, but the "
                              f"circuit has {circuit.num_detectors} detectors and the "
                              f"predecoder {num_syndromes} syndromes per round")

        return cls(spec.name, instance, directory, circuit, code["observables"], num_syndromes,
                   code["num_qubits"], layout, code.get("circuit_variant"))

    @property
    def distance(self):
        return self.instance.d

    @property
    def syndrome_rounds(self):
        return self.layout.num_rounds

    @property
    def num_observables(self):
        return len(self.observables)

    def load_pipeline(self, num_stages_removed: int = 0):
        '''
            Parameters:
                num_stages_removed (int): stages to remove from the end of the
                    pipeline, before its subset stages (see
                    `remove_tail_stages`)

            Returns:
                list[list[Primitive]]: the pipeline stages (hardware Arqade)
        '''
        path = self.directory / build_files.PRIMITIVES_FILE
        pipeline = build_files.load_pipeline(self.directory)
        if pipeline is None:
            raise ArqadeError(f"{path}: this build has no pipeline; build it with "
                              f"arqade-build-predecoder -p")
        if not num_stages_removed:
            return pipeline
        try:
            return remove_tail_stages(pipeline, num_stages_removed)
        except PipelineStructureError as error:
            # Name the pipeline that needs rebuilding; the message alone does
            # not say which of many instances was being read
            raise PipelineStructureError(f"{path}: {error}") from None

    def load_primitive_classes(self):
        '''
            Returns:
                dict[str, list[Primitive]]: the primitives of each class
                    (software Arqade)
        '''
        return build_files.load_primitive_classes(self.directory)

    @property
    def has_window_masks(self):
        return build_files.build_contents(self.directory)["window_masks"]

    def load_window_masks(self):
        '''
            Returns:
                dict | None: the window masks of the hardware pipeline (see
                    `arqade.arqade_builder.window_masks`), or None for builds
                    made before they were generated
        '''
        return build_files.load_window_masks(self.directory)

    @property
    def window_period(self):
        '''SM rounds after which the circuit repeats (1 without masks).'''
        masks = self.load_window_masks()
        return masks["period"] if masks else 1

    def resolve_window_masks(self, window_masks: bool | None, hardware: bool = True):
        '''
            The masks a hardware predecoder of this instance runs with.

            Parameters:
                window_masks (bool | None): True requires the instance's
                    masks, False runs without, and None uses them if the
                    instance has them (and the predecoder is hardware Arqade)
                hardware (bool): whether the predecoder is hardware Arqade

            Returns:
                dict | None: the masks, or None to run every primitive in
                    every window
        '''
        if window_masks is False or (window_masks is None and not hardware):
            return None
        if not hardware:
            raise ValueError("window masks apply only to hardware Arqade")
        masks = self.load_window_masks()
        if masks is None and window_masks:
            raise ArqadeError(f"{self.directory}: its {build_files.PRIMITIVES_FILE} has no "
                              f"window masks; rebuild the predecoder")
        # Masks of period 1 enable every primitive in every window
        return masks if masks is not None and masks["period"] > 1 else None

    def load_predecoder(self, name: str, hardware: bool = True, debug: bool = False,
                        num_stages_removed: int = 0, window_masks: bool | None = None):
        '''
            Constructs a level-1 predecoder for this instance.

            Parameters:
                name (str): one of `PREDECODERS`
                hardware (bool): pipelined (hardware) or sequential (software)
                    Arqade; ignored by the other predecoders
                debug (bool): whether Arqade records the primitives it fires
                num_stages_removed (int): hardware Arqade only; stages to
                    remove from the end of the pipeline (see `load_pipeline`)
                window_masks (bool | None): hardware Arqade only; restrict
                    each decode window to the primitives valid in it, as
                    stored with the instance's pipeline (see `Arqade`).
                    None (the default) does so whenever the instance has
                    masks; see `resolve_window_masks`

            Returns:
                L1Predecoder | None: the predecoder, or None for "None"
        '''
        if name == "None":
            return None

        if name == "Pinball":
            # Pinball reads syndromes in the surface code's own order
            if not self.layout.is_regular:
                raise ValueError("Pinball needs a circuit whose detectors follow the regular "
                                 "layout (`SyndromeLayout.regular`)")
            return Pinball(self.distance, self.syndrome_rounds, self.num_syndromes,
                           self.num_qubits, self.observables)

        if name != "Arqade":
            raise ValueError(f"predecoder must be one of {PREDECODERS}, got {name!r}")

        # Depending on hardware or software predecoding, the order of checks is
        # set by the pipeline stages or only by check class
        if hardware:
            primitives = self.load_pipeline(num_stages_removed)
        else:
            if num_stages_removed:
                raise ValueError("removing stages only applies to hardware Arqade")
            primitives = self.load_primitive_classes()

        # Masks name primitives by key, so they still apply with stages removed
        masks = self.resolve_window_masks(window_masks, hardware)

        return Arqade(self.distance, self.syndrome_rounds, self.num_syndromes,
                      self.num_qubits, self.observables, hardware, primitives, debug=debug,
                      window_masks=masks)
