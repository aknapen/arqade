'''
    Compiling a predecoder into stage tables: the matrices the batched
    predecoder applies to every shot at once.

    A stage is a set of primitives that never share a syndrome. Firing one
    therefore never changes what another in the same stage reads, so a whole
    stage can be evaluated at once with a few matrix products, and that gives
    the same result as running its primitives one after the other.
'''

from dataclasses import dataclass

import numpy as np

from arqade.arqade_builder import Primitive, count_subset_stages, window_enabled
from arqade.errors import ArqadeError
from arqade.predecoders import primitive_buffer_positions

class StageTableError(ArqadeError):
    '''
        Raised when a predecoder cannot be compiled into stage tables, e.g.
        because two primitives in a stage share a syndrome.
    '''

@dataclass
class Stage:
    '''
        One stage of primitives, as matrices over the two-round window
        `[previous round, current round]` of 2N syndromes.

        Attributes:
            H (np.ndarray): (P, 2N) uint8; H[i, j] = 1 if primitive i checks
                window position j (`N * round + index`)
            weights (np.ndarray): (P,) number of syndromes each primitive checks
            O (np.ndarray): (P, K) uint8; O[i, k] = 1 if primitive i flips
                observable k
            offset (int): index of the stage's first primitive in
                `PredecoderTables.primitives`
            enabled (np.ndarray | None): (period, P) bool; enabled[c, i] if
                primitive i runs in windows of class c (window index mod the
                tables' `window_period`). None runs every primitive in every
                window.
    '''
    H: np.ndarray
    weights: np.ndarray
    O: np.ndarray
    offset: int
    enabled: np.ndarray | None = None

    @property
    def num_primitives(self):
        return self.H.shape[0]

    def class_weights(self, window_class: int):
        '''
            Returns:
                np.ndarray: the weights a primitive's syndrome count is
                    compared with in windows of `window_class`: its weight if
                    it is enabled there, otherwise -1, which no count equals
        '''
        if self.enabled is None:
            return self.weights
        return np.where(self.enabled[window_class], self.weights, -1).astype(self.weights.dtype)

@dataclass
class PredecoderTables:
    '''
        A predecoder compiled into stages.

        Every decode window runs `window_stages` in order; afterwards, the
        subset pass runs `subset_stages` in order on the window
        `[final round, empty round]`. With window masks, window r runs only
        the primitives its stages enable in class r % `window_period`, and
        the subset pass those enabled in class R % `window_period`, as
        hardware `Arqade` counts windows.

        Attributes:
            num_syndromes (int): syndromes per round (N)
            syndrome_rounds (int): rounds per shot (R)
            num_observables (int): observables (K)
            window_stages (list[Stage]): the stages of each decode window
            subset_stages (list[Stage]): the stages of the subset pass (may be
                empty). Their primitives also appear in `window_stages`, under
                the same indices.
            primitives (list[Primitive]): every primitive, in index order
            layout (arqade.sim.syndromes.SyndromeLayout | None): where each
                detector goes in the R*N syndromes of a shot; None places
                detector j at syndrome j
            window_period (int): SM rounds after which the circuit repeats
                (see `Stage.enabled`)
    '''
    num_syndromes: int
    syndrome_rounds: int
    num_observables: int
    window_stages: list
    subset_stages: list
    primitives: list
    layout: object = None
    window_period: int = 1

    def window_class(self, window: int):
        '''The class of decode window `window` (R for the subset pass).'''
        return window % self.window_period

    @property
    def num_primitives(self):
        return len(self.primitives)

    @property
    def classes(self):
        return [p._class for p in self.primitives]

    @classmethod
    def from_arqade_pipeline(cls, pipeline_stages: list[list[Primitive]], num_syndromes: int,
                             syndrome_rounds: int, num_observables: int, layout=None,
                             window_masks: dict | None = None):
        '''
            Compiles hardware (pipelined) Arqade. Its pipeline stages are
            already syndrome-disjoint, so they become the window stages as
            they are; its trailing subset stages are the subset pass.

            Parameters:
                pipeline_stages (list[list[Primitive]]): the pipeline
                num_syndromes (int): syndromes per round
                syndrome_rounds (int): rounds per shot
                num_observables (int): observables
                layout (arqade.sim.syndromes.SyndromeLayout | None): where
                    each detector goes in the syndromes of a shot (None: the
                    regular layout)
                window_masks (dict | None): the primitives each decode
                    window runs (`arqade.arqade_builder.window_masks`); None
                    runs every primitive in every window

            Raises:
                StageTableError: if a stage's primitives share a syndrome, or a
                    primitive checks no syndromes or one outside the window
        '''
        period, enabled = window_enabled(window_masks, pipeline_stages)
        primitives = []
        window_stages = []
        for i, stage in enumerate(pipeline_stages):
            compiled = _compile_stage(stage, len(primitives), num_syndromes, num_observables)
            if period > 1:
                compiled.enabled = np.stack([enabled[c][i] for c in range(period)])
            window_stages.append(compiled)
            primitives.extend(stage)

        first_subset_stage = len(window_stages) - count_subset_stages(pipeline_stages)
        if layout is not None and layout.is_regular:
            layout = None
        return cls(num_syndromes, syndrome_rounds, num_observables, window_stages,
                   window_stages[first_subset_stage:], primitives, layout, period)

def _compile_stage(stage: list[Primitive], offset: int, num_syndromes: int,
                   num_observables: int):
    H = np.zeros((len(stage), 2 * num_syndromes), dtype=np.uint8)
    O = np.zeros((len(stage), num_observables), dtype=np.uint8)

    for i, p in enumerate(stage):
        positions = primitive_buffer_positions(p)
        for round, index in positions["syndrome_indices"]:
            if round not in (0, 1) or not 0 <= index < num_syndromes:
                raise StageTableError(f"primitive {p} checks ({round}, {index}), which is "
                                      f"outside the two-round window of {num_syndromes} "
                                      f"syndromes per round")
            H[i, num_syndromes * round + index] = 1
        for index in positions["obs_indices"]:
            O[i, index] = 1

    weights = H.sum(axis=1)
    if np.any(weights == 0):
        raise StageTableError("a primitive in the stage checks no syndromes")

    # Evaluating a stage at once is only equivalent to running its primitives
    # one after the other if none of them share a syndrome
    shared = np.flatnonzero(H.sum(axis=0) > 1)
    if shared.size:
        raise StageTableError(
            f"primitives in the same stage share window positions {shared.tolist()}, so the "
            f"stage cannot be evaluated in parallel"
        )

    return Stage(H, weights, O, offset)
