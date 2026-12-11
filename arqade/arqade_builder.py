from typing import Self

from multiprocessing import Pool
from os import cpu_count

import numpy as np
from itertools import chain

import stim
import networkx as nx
from collections.abc import Iterable
import arqade.utils as utils
from arqade.circuit_layout import CircuitLayout
from arqade.errors import ArqadeError

# Name of the primitive class that `generate_primitives` assigns to subset
# primitives: those whose syndrome set is contained in another primitive's, and
# which must therefore be allowed to execute after it.
#
# What qualifies as a subset primitive is decided by the classification logic in
# this module, so the name and the rule that assigns it live together. Consumers
# ask this module -- via `count_subset_stages` below -- rather than hardcoding a
# class name or, worse, a list of which codes happen to produce them. If the
# definition changes, only the affected predecoders need rebuilding; no per-code
# metadata has to be edited.
SUBSET_CLASS = "subset"

# Execution order of the primitive classes, following the prioritization
# scheme outlined in the paper. Lower values execute earlier.
CLASS_ORDER = {
    "time_like": 0,
    "bulk_space_like": 1,
    "spacetime_like": 2,
    "hook_like": 3,
    SUBSET_CLASS: 4
}

# Class recorded in `edge_to_class` for detector error model edges that flip
# none of the detectors the builder's `CircuitLayout` tracks (e.g. errors only
# the other basis's checks can see). No primitive is built for them.
UNTRACKED_CLASS = "untracked"

# Longest circuit period, in SM rounds, `detect_window_period` looks for
MAX_WINDOW_PERIOD = 4


class PipelineStructureError(ArqadeError):
    '''
        Raised when a stored pipeline's stage structure cannot be interpreted,
        which in practice means it was built by a different version of the
        classification logic and needs regenerating.
    '''


def count_subset_stages(pipeline_stages: list):
    '''
        Number of trailing pipeline stages made up of subset primitives.

        This is the property a caller needs in order to keep subset stages while
        dropping others: they sit at the end of the pipeline, so the count is
        exactly the length of the tail slice to preserve.

        Parameters:
            pipeline_stages (list[list[Primitive]]):
                the pipeline as written by `generate_pipeline_stages`

        Returns:
            int: how many stages at the end of the pipeline are subset stages

        Raises:
            PipelineStructureError:
                if a subset stage appears outside the trailing block, since a
                tail slice would then silently drop it
    '''
    is_subset = [bool(stage) and all(p._class == SUBSET_CLASS for p in stage)
                 for stage in pipeline_stages]

    trailing = 0
    for flag in reversed(is_subset):
        if not flag:
            break
        trailing += 1

    if sum(is_subset) != trailing:
        raise PipelineStructureError(
            f"pipeline has {sum(is_subset)} subset stage(s) but only {trailing} "
            f"at the end, so they cannot be preserved by keeping a tail slice. "
            f"Rebuild the predecoder with arqade-build-predecoder -p."
        )

    return trailing


def primitive_windows(pipeline_stages: list, circuit: stim.Circuit,
                      layout: CircuitLayout) -> list[list[frozenset[int]]]:
    '''
        The decode windows in which each pipeline primitive matches a real
        error of the circuit.

        Primitives are written in window coordinates, (0, slot) for the older
        and (1, slot) for the newer of the two SM rounds a window holds, and
        the predecoder applies them in every window. Window w holds rounds
        w-1 and w (window 0 sees only round 0; the window after the last
        round is the subset pass). A primitive matches a real error in window
        w when some detector error model error flips exactly its syndromes,
        placed at those rounds, and exactly its observables. In a circuit that
        repeats every SM round, the primitives built from the bulk match in
        every window; in one that repeats every few rounds (e.g. one whose
        rounds alternate between a schedule and its time reversal), primitives
        of errors that depend on the schedule match only in some.

        Parameters:
            pipeline_stages (list[list[Primitive]]): the pipeline
            circuit (stim.Circuit): the circuit the primitives were built from
            layout (CircuitLayout): the layout they were built against, which
                places each tracked detector at an (SM round, slot)

        Returns:
            list[list[frozenset[int]]]: parallel to `pipeline_stages`, the
                windows each primitive matches a real error in
    '''
    errors = {}  # placed syndromes -> observable sets of the errors flipping them
    for instruction in circuit.detector_error_model().flattened():
        if instruction.type != "error":
            continue
        syndromes, observables = [], []
        for t in instruction.targets_copy():
            if t.is_relative_detector_id():
                location = layout.locate(t.val)
                if location is not None:
                    syndromes.append(location)
            elif t.is_logical_observable_id():
                observables.append(t.val)
        if syndromes:
            errors.setdefault(frozenset(syndromes), set()).add(frozenset(observables))

    num_rounds = max(layout.rounds(), default=-1) + 1
    windows = []
    for stage in pipeline_stages:
        stage_windows = []
        for p in stage:
            matched = set()
            for w in range(num_rounds + 1):
                placed = frozenset((w - 1 + r, s) for r, s in p.syndromes)
                if (all(0 <= r < num_rounds for r, _ in placed)
                        and p.observables in errors.get(placed, ())):
                    matched.add(w)
            stage_windows.append(frozenset(matched))
        windows.append(stage_windows)
    return windows


def detect_window_period(windows: list[list[frozenset[int]]], num_rounds: int,
                         max_period: int = MAX_WINDOW_PERIOD) -> int:
    '''
        The circuit's period in SM rounds: the smallest P for which every
        primitive matches in window w exactly when it matches in window w+P,
        among the windows away from the time boundaries (1 to num_rounds-2;
        the first window sees the first round alone and the last ones hold
        the final data measurements).

        With too few such windows to tell P apart from a longer period, the
        shortest period they allow is returned; masks built with a period
        longer than the circuit's are still correct, only finer than needed.

        Parameters:
            windows (list[list[frozenset[int]]]): from `primitive_windows`
            num_rounds (int): the number of SM rounds the layout places
                detectors in
            max_period (int): the longest period considered

        Returns:
            int: the period, or 1 (no masking) if none up to `max_period` fits
    '''
    interior = range(1, num_rounds - 1)
    for period in range(1, max_period + 1):
        if all((w in matched) == (w + period in matched)
               for stage in windows for matched in stage
               for w in interior if w + period in interior):
            return period
    print(f"[WARNING] no window period up to {max_period} fits the primitives; "
          "every primitive will run in every window", flush=True)
    return 1


def window_masks(pipeline_stages: list, circuit: stim.Circuit, layout: CircuitLayout,
                 period: int | None = None) -> dict:
    '''
        Window masks for a pipeline (the `window_masks` argument of
        `arqade.predecoders.Arqade`): the window classes, window index mod
        the circuit's period, in which each primitive matches a real error.
        With them each decode window runs only the primitives that are
        physical in it, rather than also those of errors that only happen in
        windows of another class, which can otherwise fire on parts of the
        syndromes of several faults.

        Works on any built pipeline, so masks can be added to existing builds
        from their stored circuit, layout and pipeline (`arqade.build_files`).

        Parameters:
            pipeline_stages (list[list[Primitive]]): the pipeline
            circuit (stim.Circuit): the circuit the primitives were built from
            layout (CircuitLayout): the layout they were built against
            period (int | None): the circuit's period in SM rounds; detected
                (`detect_window_period`) if None

        Returns:
            dict: "period", "classes" (parallel to `pipeline_stages`, the
                tuple of window classes each primitive is enabled in) and
                "keys" ((syndromes, observables, class) of each primitive, so
                the masks can be checked against the pipeline they are
                applied to)
    '''
    windows = primitive_windows(pipeline_stages, circuit, layout)
    if period is None:
        period = detect_window_period(windows, max(layout.rounds(), default=-1) + 1)
    if period < 1:
        raise ValueError(f"the window period must be at least 1, got {period}")

    classes = []
    for stage, stage_windows in zip(pipeline_stages, windows):
        stage_classes = []
        for p, matched in zip(stage, stage_windows):
            if not matched:
                # Not expected, since every primitive comes from a real error;
                # running it everywhere keeps the unmasked behaviour
                print(f"[WARNING] primitive matches no real error in any window, so it "
                      f"stays enabled in every window: {p}", flush=True)
                matched = range(period)
            stage_classes.append(tuple(sorted({w % period for w in matched})))
        classes.append(stage_classes)

    keys = [[_primitive_key(p) for p in stage] for stage in pipeline_stages]
    return {"period": period, "classes": classes, "keys": keys}


def _primitive_key(p) -> tuple:
    return (p.syndromes, p.observables, p._class)


def window_classes(masks: dict, pipeline_stages: list) -> tuple[int, list[list[tuple]]]:
    '''
        Applies window masks (`window_masks`) to a pipeline.

        Masks with "keys" are looked up by primitive, so they apply to any
        part of the pipeline they were made for, e.g. one with stages removed
        (`arqade.sim.instance.remove_tail_stages`); masks without are taken to
        be parallel to the pipeline.

        Parameters:
            masks (dict): the window masks
            pipeline_stages (list[list[Primitive]]): the pipeline to apply them to

        Returns:
            tuple: the period, and, parallel to `pipeline_stages`, the window
                classes each primitive is enabled in

        Raises:
            ValueError: if the masks don't cover the pipeline's primitives
    '''
    period = int(masks["period"])
    if period < 1:
        raise ValueError(f"window masks need a period of at least 1, got {period}")
    keys = masks.get("keys")
    if keys is None:
        if [len(c) for c in masks["classes"]] != [len(stage) for stage in pipeline_stages]:
            raise ValueError("window masks do not match the pipeline's stages")
        return period, [list(c) for c in masks["classes"]]

    lookup = {k: c for stage_keys, stage_classes in zip(keys, masks["classes"])
              for k, c in zip(stage_keys, stage_classes)}
    try:
        return period, [[lookup[_primitive_key(p)] for p in stage] for stage in pipeline_stages]
    except KeyError:
        raise ValueError("window masks were made for a different pipeline; regenerate "
                         "them (`window_masks`)") from None


class Primitive:
    '''
        A class representing a single predecoding primitive. A predecoding
        primitive is uniquely defined by:
            (1) the set of syndromes it checks together, and 
            (2) the set of observables it flips if all of
                those syndromes are active.
    '''
    def __init__(
        self,
        syndromes: list[tuple[int,int]],
        observables: list[int],
        _class: str):
        '''
            Predecoding primitive class constuctor.

            Parameters:
                syndromes (list[tuple[int,int]): a list of indices corresponding to the
                                                 locations in the d x d x d syndrome buffer
                                                 the predecoding primitive should check
                                                 together. The first index identifies the 
                                                 QEC round while the second index identifies
                                                 the location within the QEC round.
                observables (list[int]): a list of indices corresponding to locations in an
                                         observables buffer indicating which observables the
                                         primitive flips if all its checked syndromes are active.
                _class (str): class of the predecoding primitive
        '''
        self.syndromes = frozenset(syndromes)
        self.observables = frozenset(observables)
        self._class = _class
        self.priority = 0

    def __key(self):
        return (self.syndromes, self.observables, self._class)
    
    def __hash__(self):
        return hash(self.__key())
    
    def __str__(self):
        return f"Syndromes: {sorted(list(self.syndromes), key=lambda x: x[1])}, Observables: {self.observables}, class: {self._class}, priority: {self.priority}"

    def __repr__(self):
        return f"Syndromes: {sorted(list(self.syndromes), key=lambda x: x[1])}, Observables: {self.observables}, class: {self._class}, priority: {self.priority}"
    
    def __eq__(self, other: Self):
        '''
            Two primitives are exactly equivalent if they check the same set
            of syndromes and flip the same set of observables. It should trivially
            hold that they also belong to the same error class.
        '''
        return (self.syndromes == other.syndromes) and \
               (self.observables == other.observables) and \
               (self._class == other._class)


def window_enabled(masks: dict | None, pipeline_stages: list) -> tuple[int, list[list[np.ndarray]]]:
    '''
        For each window class, which primitives of each stage are enabled.

        Parameters:
            masks (dict | None): window masks (`window_masks`); None enables
                every primitive in every window (period 1)
            pipeline_stages (list[list[Primitive]]): the pipeline

        Returns:
            tuple: the period, and, for each window class, a bool array per
                stage saying which of its primitives run in windows of that
                class
    '''
    if masks is None:
        return 1, [[np.ones(len(stage), dtype=bool) for stage in pipeline_stages]]
    period, classes = window_classes(masks, pipeline_stages)
    return period, [[np.array([c in valid for valid in stage_classes], dtype=bool)
                     for stage_classes in classes] for c in range(period)]

class ArqadeBuilder:
    '''
        A class for building an Arqade predecoder for a given
        qLDPC code given its noisy syndrome measurement (SM)
        circuit.
    '''
    def __init__(self,
                 circuit: stim.Circuit,
                 layout: CircuitLayout,
                 detectors: Iterable[int] | None = None,
                 ignored_detectors: Iterable[int] | None = None):
        '''
            ArqadeBuilder class constructor.

            Parameters:
                circuit (stim.Circuit):
                    the SM circuit to generate the Arqade predecoder for.
                layout (CircuitLayout):
                    the circuit's qubits, detectors and SM rounds. Each
                    detector used becomes a syndrome at the (SM round, slot)
                    the layout reports for it.
                detectors (Iterable[int] | None):
                    IDs of the detectors the predecoder should consider, e.g.
                    only those of the basis that detects the errors being
                    corrected (`layout.detectors(basis=...)` lists them). If
                    None, every detector the layout tracks is considered.
                ignored_detectors (Iterable[int] | None):
                    IDs of detectors to leave out, applied after `detectors`.
        '''
        self.circuit = circuit
        if detectors is not None or ignored_detectors is not None:
            used = (set(detectors) if detectors is not None
                    else {d.id for d in layout.detectors(tracked=True)})
            used -= set(ignored_detectors or ())
            layout = layout.with_detectors(used)
        self.layout = layout
        self.num_syndromes_per_round = layout.num_slots
        self.num_rounds = layout.num_rounds

        self.primitives = None
        self.primitive_classes = None

    def _filter_redundant_primitives(self, primitives: list[Primitive]):
            '''
                Given a set of predecoding primitives, filters out
                those which are redundant up to an SM round offset.

                Two primitives checking the same syndromes and flipping the
                same observables are redundant even if they were assigned
                different classes. This happens when the builder ignores some
                detectors: DEM edges that differ only in ignored detectors
                look identical to the predecoder, but the circuit errors
                behind them may be classified differently (e.g. a data-qubit
                error and an ancilla error whose extra effect is only on
                ignored detectors). The surviving primitive takes whichever
                of those classes executes earliest.

                Parameters:
                    primitives (list[Primitive]):
                        list of primitives to filter through.

                Returns:
                    (list[Primitive]): the filtered list of primitives
            '''
            unique_primitives = []

            def _is_unique(p1: Primitive, p2: Primitive) -> bool:
                '''
                    Given two primitives, returns if they are unique
                    up to an SM round offset.

                    Parameters:
                        p1 (Primitive): first primitive in the comparison
                        p2 (Primitive): second primitive in the comparison

                    Returns:
                        (bool): True if the primitives differ by more than
                                an SM round offset. False, otherwise.
                '''
                # If the primitives flip different observables, then they
                # are certainly different
                if p1.observables != p2.observables:
                    return True

                # Shift each syndrome set so its earliest SM round is 0. The
                # sets are the same up to an SM round offset exactly when the
                # shifted sets are equal; comparing within-round indices
                # alone would also equate, e.g., a spacetime primitive with a
                # bulk one checking the same syndromes in a single round
                def _relative(p: Primitive) -> frozenset:
                    first = min(s[0] for s in p.syndromes)
                    return frozenset((s[0] - first, s[1]) for s in p.syndromes)

                return _relative(p1) != _relative(p2)
        
            for p1 in primitives:
                unique = True
                for i, p2 in enumerate(unique_primitives):
                    if not _is_unique(p1, p2):
                        unique = False
                        if CLASS_ORDER[p1._class] < CLASS_ORDER[p2._class]:
                            unique_primitives[i] = p1
                        break

                if unique:
                    unique_primitives.append(p1)

            return unique_primitives
    
    def _filter_composite_primitives(self, primitives: list[Primitive]):
        '''
            Given a set of predecoding primitives, filters out those 
            which are really just a combination of smaller primitives.

            Parameters:
                primitives (list[Primitive]): 
                    list of primitives to filter through.
            
            Returns:
                    (list[Primitive]): the filtered list of primitives
        '''
        def _can_reconstruct(target: Primitive, subsets: list[Primitive],
                             observable_flips: np.ndarray):
            '''
                Given a predecoding primitive and a list of candidate
                primitives, recursively determines if the primitive
                is a composite of some combination of the candidates.

                Parameters:
                    target (Primitive): 
                        the predecoding primitive for which we want to determine 
                        if its a composite.
                    subsets (list(Primitive)):
                        a list of predecoding primitives whose syndrome sets
                        are subsets of `p`'s syndrome set.
                    observable_flips (np.ndarray):
                        tracks the net effect of candidate predecoding primitives
                        on the logical observables of the code to make sure
                        that the collection of primitives we build to replace
                        the composite primitive has the same logical effect.

                Returns:
                    (list[Primitive] | None): the list of candidate primitives that
                        reconstruct `target` if it is a composite, or None if it
                        cannot be reconstructed from the candidates.
            '''
            # If target's syndrome and observables sets are both empty,
            # we found a collection of primitives covering the same
            # syndromes with the same effect on the code observables,
            # so target is a composite primitive (reconstructed by the
            # candidates chosen along this recursion path)
            if not target.syndromes:
                if not np.any(observable_flips):
                    return []
                else:
                    return None
            
            element_to_cover = next(iter(target.syndromes))

            candidates = [s for s in subsets
                          if element_to_cover in s.syndromes
                          and s.syndromes.issubset(target.syndromes)]

            for c in candidates:
                # Subtract the candidate's syndromes from the target's
                # syndrome set
                remaining_target = target.syndromes - c.syndromes

                # Filter out remaining candidates that overlap with the
                # candidate just selected (avoids double counting)
                remaining = [s for s in subsets
                             if s.syndromes.isdisjoint(c.syndromes)]

                local_target = Primitive(syndromes=remaining_target,
                                         observables=target.observables,
                                         _class=target._class)
                # Record the effect of the candidate on the code's observables.
                # Reset from `observable_flips` for each candidate so one
                # candidate's flips don't leak into the next candidate's attempt.
                local_observable_flips = observable_flips.copy()
                local_observable_flips[list(c.observables)] ^= 1
                
                # Recursive step: re-evaluate the reduced target with
                # the filtered set of candidates
                used = _can_reconstruct(local_target, remaining, local_observable_flips)
                if used is not None:
                    # `c` plus whatever the deeper recursion used together
                    # reconstruct this level's target
                    return [c] + used

            return None

        sorted_primitives = sorted(set(p for p in primitives), 
                                   key=lambda x: len(x.syndromes))
        irreducible: list[Primitive] = []

        for p in sorted_primitives:
            subsets = [s for s in irreducible if s.syndromes < p.syndromes]

            obs_flips = np.zeros(self.circuit.num_observables, dtype=np.uint8)
            obs_flips[list(p.observables)] = 1

            reconstruction = _can_reconstruct(p, subsets, obs_flips)
            if reconstruction is None:
                irreducible.append(p)
            else:
                # `p` is a composite of smaller irreducible primitives. `p` is a
                # real primitive here (not a synthetic intermediate target), and
                # `reconstruction` is the full set of candidates whose syndromes
                # and net observable flips reproduce it.
                print(f"Primitive {p} is composite! Reconstructed from:")
                for r in reconstruction:
                    print(f"\t{r}")
        
        return irreducible
    
    def _find_supersets(self, candidate: Primitive, primitives: list[Primitive]) -> list[Primitive]:
        '''
            Given a predecoding primitive and a list of candidate primitives,
            returns every primitive in the list whose syndrome set is a
            proper superset of the candidate's.

            Parameters:
                candidate (Primitive): the primitive to find supersets of.
                primitives (list[Primitive]): the primitives to search through.

            Returns:
                (list[Primitive]): the proper supersets of `candidate` found
                    in `primitives`.
        '''
        return [p for p in primitives if candidate.syndromes < p.syndromes]

    def _organize_by_class(self, primitives: list[Primitive]) -> dict[str, list[Primitive]]:
        '''
        Organizes primitives by their class (time_like, bulk_space_like, etc.), following
        the prioritization scheme outlined in the paper:
            1. Measurement error primitives
            2. Bulk spacelike primitives
            3. Spacetime primitives
            4. Hook-like primitives
            5. Subset primitives

        Parameters:
            primitives list[Primitive]: list of primitives to categorize.

        Returns:
            a dictionary mapping each class to a list of the
            primitives within that class.
        '''
        class_order = CLASS_ORDER

        def _spans_two_rounds(p: Primitive) -> bool:
            return np.ptp([s[0] for s in p.syndromes]) != 0

        # Look for proper-subset relationships across *all* primitives,
        # regardless of class, before any class assignment happens. A
        # subset primitive is only moved to the subset class if staying in
        # its own class would let it execute before a superset that needs
        # to fire first; if its superset shares its class instead, it
        # stays put and _assign_subset_priorities (applied per-class below)
        # orders it after the superset within that class/pipeline stage.
        targets: dict[int, str] = {}
        for i, p in enumerate(primitives):
            supersets = self._find_supersets(p, primitives)

            # A subset primitive must move to the subset class if any of its
            # supersets is in a different class and either: (a) that
            # superset's class executes later than the subset's own class,
            # meaning the subset would otherwise fire before the superset
            # ever gets a chance to; or (b) the superset spans two SM rounds
            # while the subset spans only one, meaning the subset can be
            # safely re-pointed at the previous round's data below.
            cross_class_movers = [
                q for q in supersets
                if q._class != p._class and (
                    class_order[p._class] < class_order[q._class]
                    or (_spans_two_rounds(q) and not _spans_two_rounds(p))
                )
            ]

            targets[i] = "subset" if cross_class_movers else p._class

        primitive_classes = {
            "time_like": [],
            "bulk_space_like": [],
            "spacetime_like": [],
            "hook_like": [],
            "subset": []
        }

        for i, p in enumerate(primitives):
            p._class = targets[i]
            primitive_classes[p._class].append(p)

        for p in primitive_classes["subset"]:
            # If all syndromes in an edge primitive are in the
            # same round, we should execute the primitive on the
            # previous SM round data to prevent current round data
            # that may be used by subsequent space-time primitives
            # from being cleared
            rounds = [s[0] for s in p.syndromes]
            if np.ptp(rounds) == 0:
                p.syndromes = frozenset([(0, s[1]) for s in p.syndromes])
        
        # Only codes with open boundary conditions will have
        # edge checks, so we can skip them if there are none
        if len(primitive_classes["subset"]) == 0:
            primitive_classes.pop("subset")

        # Within each class we only care about the relative execution order
        # between two primitives when one's syndrome set is a proper subset
        # of the other's. In that case the superset primitive must execute
        # first, so that a smaller primitive never consumes syndromes that
        # would have allowed a strictly more specific one to fire.
        #
        # The proper-subset relation forms a partial order (a DAG), so we
        # assign priorities by DAG depth: a primitive's priority is one
        # greater than the highest priority among its proper supersets.
        # Maximal primitives (those with no proper superset) get priority 0,
        # and primitives that are incomparable under the subset relation
        # share a priority level, leaving the downstream SMT/coloring stage
        # as much freedom as possible.
        for per_class in primitive_classes.values():
            self._assign_subset_priorities(per_class)

        return primitive_classes

    def _assign_subset_priorities(self, primitives: list[Primitive]):
        '''
            Assigns execution priorities to a list of primitives based on
            the proper-subset partial order over their syndrome sets.

            A primitive's priority is defined recursively as one greater
            than the maximum priority among all primitives whose syndrome
            set is a proper superset of its own. Primitives with no proper
            superset receive priority 0 (highest priority, executes first).
            Lower priority numbers execute earlier, so a superset primitive
            always executes before any of its proper subsets. Primitives
            that are incomparable under the subset relation share a level.

            The priority of each primitive is set in place on the object.

            Parameters:
                primitives (list[Primitive]):
                    the primitives to assign priorities to.
        '''
        # Precompute, for each primitive, the indices of its proper supersets
        supersets: dict[int, list[int]] = {i: [] for i in range(len(primitives))}
        for i, p in enumerate(primitives):
            for j, q in enumerate(primitives):
                if i != j and p.syndromes < q.syndromes:
                    supersets[i].append(j)

        # Memoized DAG-depth computation. The subset relation is a strict
        # partial order, so the "is proper superset of" graph is acyclic and
        # the recursion is guaranteed to terminate.
        priority_cache: dict[int, int] = {}

        def _depth(i: int) -> int:
            if i in priority_cache:
                return priority_cache[i]
            if not supersets[i]:
                priority_cache[i] = 0
            else:
                priority_cache[i] = 1 + max(_depth(j) for j in supersets[i])
            return priority_cache[i]

        for i, p in enumerate(primitives):
            p.priority = _depth(i)

    def _assign_intersection_priorities(self, primitives: list[Primitive]):
        '''
            Assigns execution priorities to a list of primitives based on
            syndrome-set weight and pairwise intersection.

            A primitive's priority is defined recursively as one greater than the
            maximum priority among all primitives that (a) share at least one
            syndrome with it and (b) have a strictly larger syndrome set. Primitives
            with no such strictly-heavier intersecting primitive receive priority 0
            (highest priority, executes first). Lower priority numbers execute
            earlier, so a heavier primitive always executes before any lighter
            primitive it shares a syndrome with. Primitives that do not intersect,
            or that intersect only at equal weight, are incomparable and may share a
            level.

            This mirrors _assign_subset_priorities, but relaxes the ordering
            relation from strict subset to "strictly heavier and overlapping". That
            relation is still acyclic (weight strictly decreases along every edge),
            so the memoized DAG-depth recursion is guaranteed to terminate.

            The priority of each primitive is set in place on the object.

            Parameters:
                primitives (list[Primitive]):
                    the primitives to assign priorities to.
        '''
        # Precompute, for each primitive, the indices of the strictly-heavier
        # primitives it shares at least one syndrome with.
        dominators: dict[int, list[int]] = {i: [] for i in range(len(primitives))}
        for i, p in enumerate(primitives):
            for j, q in enumerate(primitives):
                if i != j \
                   and len(q.syndromes) > len(p.syndromes) \
                   and not p.syndromes.isdisjoint(q.syndromes):
                    dominators[i].append(j)

        # Memoized DAG-depth computation. "is strictly-heavier-and-overlapping" is
        # a strict partial order (weight strictly decreases along each edge), so the
        # graph is acyclic and the recursion is guaranteed to terminate.
        priority_cache: dict[int, int] = {}

        def _depth(i: int) -> int:
            if i in priority_cache:
                return priority_cache[i]
            if not dominators[i]:
                priority_cache[i] = 0
            else:
                priority_cache[i] = 1 + max(_depth(j) for j in dominators[i])
            return priority_cache[i]

        for i, p in enumerate(primitives):
            p.priority = _depth(i)

    def generate_primitives(self) -> dict[str, list[Primitive]]:
        '''
            Generates the set of primitives required to predecode length-1 errors

            Returns:
                (dict): a mapping from primitive classes to the list of primitives
                        within each class.
        '''
        # Generate the set of predecoding primitives for this SM circuit
        # as well as metadata structure mapping each DEM edge to its error
        # class
        all_primitives, edge_to_class = self._parse_detector_error_model()
        # Keyed by the DEM's lines as written, so it misses the errors inside
        # its `repeat` blocks; `generate_dem_error_classes` covers every error
        self.edge_to_class = edge_to_class

        for p in all_primitives:
            # Need to establish conventions for per-two-round syndrome
            # indexing
            rounds = [s[0] for s in p.syndromes]
            new_syndromes = []
            if np.ptp(rounds) == 0:
                new_syndromes = [(1, s[1]) for s in p.syndromes]
            else:
                minval = min(rounds)
                for s in p.syndromes:
                    if s[0] == minval:
                        new_syndromes.append((0, s[1]))
                    else:
                        new_syndromes.append((1, s[1]))
            p.syndromes = frozenset(new_syndromes)
        
        # Pruning strategies
        # print("From all_primitives")
        # for p in all_primitives:
        #     print(f"\t{p}")
        primitives = self._filter_redundant_primitives(all_primitives)
        # print("After filtering redundant")
        # for p in primitives:
        #     print(f"\t{p}")
        primitives = self._filter_composite_primitives(primitives)
        self.primitives = primitives
        # print("After filtering composite")
        # for p in primitives:
        #     print(f"\t{p}")

        # Apply prioritization scheme
        primitive_classes = self._organize_by_class(primitives)
        # print("After organizing")
        # for c in primitive_classes.keys():
        #     for p in primitive_classes[c]:
        #         print(f"\t{p}")
        self.primitive_classes = primitive_classes
        
        return self.primitive_classes

    def _parse_detector_error_model(self):
        '''
            Orchestrates the parsing of each edge of the SM
            circuit's detector error model over many threads.
            Each thread will construct a predecoding primitive
            for each edge it parses, and all primitives will
            be aggregrated into one large set.
        '''            
        ckt = self.circuit
        dem = ckt.detector_error_model()
        
        # Obtain flat list of all error mechanisms
        dem_edges = [
            str(instruction)
            
            for instruction in dem
            if instruction.type == 'error'
        ]

        # Now, distribute the process of parsing each DEM edge
        # over multiple threads
        num_threads = min(cpu_count(), len(dem_edges))
        chunk_size = len(dem_edges) // num_threads
        leftover = len(dem_edges) % num_threads
        chunked_edges = [
            dem_edges[i*chunk_size:(i+1)*chunk_size] if i < num_threads-1 
                else dem_edges[i*chunk_size:(i+1)*chunk_size + leftover] 
            for i in range(num_threads)
        ]
        
        thread_args = []
        for t in range(num_threads):
            thread_args.append((ckt, chunked_edges[t], self.layout))
        
        # Join up per-thread primitive lists into one big list
        with Pool(num_threads) as p:
            per_thread_primitives, per_thread_edge_maps = \
                zip(*p.starmap(ArqadeBuilder._parse_dem_edges, thread_args))

            merged_map = {edge: _class for map in per_thread_edge_maps 
                          for edge, _class in map.items()}
            return list(chain.from_iterable(per_thread_primitives)), merged_map
    
    @staticmethod
    def _parse_dem_edges(circuit: stim.Circuit, edges: list[str],
                         layout: CircuitLayout):
        '''
            Per-thread function to parse a subset of detector error
            model edges and construct a predecoding primitive for each 
            one. 
            
            Note: this is a static method, allowing it to be pickled for
            use by the `multiprocessing` library.

            Parameters:
                circuit (Stim.Circuit): SM circuit from which the detector
                                        error model was constructed.
                edges (list[str]): list of detector error model edges to parse.
                layout (CircuitLayout):
                    the circuit's layout, which places each tracked detector
                    in the syndrome buffer and identifies data qubits.
            
            Returns:
                (tuple[list[Primitive], dict[str, str]]):
                    the first element returned is a list of the primitives 
                    generated to cover the list of input detector error model 
                    edges. The second element returned is a mapping from each
                    detector error model edge to its correpsonding error class.
                    Edges flipping no tracked detector get no primitive and
                    are mapped to UNTRACKED_CLASS.
                
        '''
        dem_filter = stim.DetectorErrorModel()
        primitives = []

        edge_to_class = {}
        for i, edge in enumerate(edges):
            edge = stim.DemInstruction(edge)

            # Attributes of the predecoding primitive
            syndromes = []
            observables = []
            _class = ""

            # Extract the flipped syndromes and observable
            # for this edge
            dets = [
                t.val for t in edge.targets_copy() 
                    if t.is_relative_detector_id()
            ]
            for t in edge.targets_copy():
                if t.is_relative_detector_id():
                    location = layout.locate(t.val)
                    if location is not None:
                        syndromes.append(location)
                elif t.is_logical_observable_id():
                    observables.append(t.val)

            # The predecoder never sees this error, so there is nothing
            # to build a primitive from
            if not syndromes:
                edge_to_class[str(edge)] = UNTRACKED_CLASS
                continue
            
            dem_filter.clear()
            dem_filter.append(edge)
            err: stim.ExplainedError = circuit.explain_detector_error_model_errors(
                dem_filter=dem_filter,
                reduce_to_one_representative_error=False
            )[0]

            indices = np.array([s[1] for s in syndromes])

            _class = None
            for error_loc in err.circuit_error_locations:
                if error_loc.flipped_measurement is None:
                    flipped_qubits = [flip.gate_target.qubit_value for flip in error_loc.flipped_pauli_product]
                else:
                    flipped_qubits = [error_loc.flipped_measurement.observable[0].gate_target.qubit_value]
                
                # Time-like: every syndrome has the same within-SM-round index
                if len(indices) > 1 and (indices == indices[0]).all():
                    _class = "time_like"
                    break
                elif (len(flipped_qubits) == 1 and layout.is_data_qubit(flipped_qubits[0], error_loc.tick_offset)):
                    # Bulk space-like: one flipped data qubit with
                    #                  syndromes all in the same SM round
                    rounds = np.array([s[0] for s in syndromes])
                    if (rounds == rounds[0]).all():
                        _class = "bulk_space_like"
                    # Spacetime-like: one flipped data qubit with
                    #                 syndromes in different SM rounds
                    else:
                        _class = "spacetime_like"
                    break
                # Everything else is a hook-like primitive
                elif len(flipped_qubits) == 1:
                    _class = "hook_like"
                
            if _class is None:
                untracked = [d for d in dets if layout.locate(d) is None]
                if len(untracked) != 0:
                    # The error has multiple components, thus flipping detectors in
                    # both bases. We can just ignore this, since there will be some
                    # other error in the DEM covering on the sub-component of this
                    # error that affects the logical observable being decoded.
                    edge_to_class[str(edge)] = UNTRACKED_CLASS
                    continue
                raise ValueError(f"Unclassified DEM edge!\n{err}\nDetectors: {dets}\nUntracked: {untracked}\nSyndromes: {syndromes}")

            # if _class == "hook_like":
            #     print(f"Hook-Like Edge:\n{edge}\n{err}", flush=True)
            
            edge_to_class[str(edge)] = _class
            primitives.append(Primitive(syndromes, observables, _class))
        
        return primitives, edge_to_class

    def generate_pipeline_stages(self):
        '''
            Given a set of predecoding primitives organized by class, generates 
            pipeline stages for each class by grouping together non-conflicting
            primitives.

            This function tries to generate the minimum required number of
            pipeline stages by first using an SMT solver with a known lower-bound
            number. If the solver fails to converge within a configurable timeout
            (10 hrs by default), a set of heuristic methods are tried to get a
            near-optimal pipeline stage depth.

            Returns:
                list[list[Primitive]]: a list of pipeline stages, where each stage 
                                       is a list of primitives that can be executed 
                                       in parallel.
        '''
        if self.primitive_classes == None:
            raise RuntimeError("Predecoding primitives have not yet been generated. " \
                               "Make sure to call generate_primitives() " \
                               "before attempting to generate pipeline stages.")

        pipeline_stages = []

        for name, cls in self.primitive_classes.items():
            graph = self._construct_conflict_graph(cls)

            print(f"[INFO] Attempting SMT-based conflict graph coloring for class {name}", flush=True)
            # A check that times out moves the search on to one more color
            # rather than ending it, so a single timeout doesn't drop us
            # straight to the (usually deeper, and possibly priority-violating)
            # greedy coloring
            result = utils.color_graph_smt_with_stats(graph, retry_on_timeout=True)
            coloring = result.coloring

            # The color count that timed out was never ruled out, so a
            # coloring found after a timeout may not use the fewest stages
            if coloring is not None and result.num_timeouts > 0:
                print(f"[WARNING] SMT coloring for class {name} uses {result.num_colors} "
                      f"colors after {result.num_timeouts} timeout(s), so it may not be "
                      f"minimal", flush=True)

            # SMT solver-based approach did not find a coloring, so use the
            # best greedy approach
            if coloring is None:
                print(f"[INFO] SMT coloring ended with status '{result.status}'. "
                      "Running greedy conflict graph coloring", flush=True)
                coloring = utils.color_graph_greedy(graph)
            
            print(f"Final coloring for class {name}:", flush=True)
            for color in coloring.keys():
                print(f"\tColor {color}:", flush=True)
                print(f"\t\t{coloring[color]}", flush=True)
            print(flush=True)

            for c in coloring.keys():
                stage = []
                for node_id in coloring[c]:
                    stage.append(cls[node_id])
                pipeline_stages.append(stage)
        
        print(f"[INFO] Total pipeline stages: {len(pipeline_stages)}", flush=True)
        return pipeline_stages

    def generate_window_masks(self, pipeline_stages: list[list[Primitive]],
                              period: int | None = None) -> dict:
        '''
            Window masks for this builder's pipeline (see `window_masks`).

            Parameters:
                pipeline_stages (list[list[Primitive]]): the pipeline, as
                    `generate_pipeline_stages` returned it
                period (int | None): the circuit's period in SM rounds;
                    detected if None

            Returns:
                dict: the masks, for `arqade.predecoders.Arqade`
        '''
        return window_masks(pipeline_stages, self.circuit, self.layout, period)

    def generate_dem_error_classes(self, processes: int | None = None):
        '''
            The class of every error in the circuit's detector error model, in
            the order of `dem.flattened()` (see `arqade.dem_classes`), for
            storing with the build. Run after `generate_primitives`, whose
            classifications it reuses: `edge_to_class` covers only the DEM's
            lines as written, not the repetitions inside its `repeat` blocks.

            Parameters:
                processes (int | None): worker processes (default: every CPU)

            Returns:
                tuple[list[stim.DemInstruction], list[str]]: the errors and
                    their classes, for `arqade.dem_classes.save_dem_error_classes`
        '''
        from arqade.dem_classes import classify_dem_errors
        return classify_dem_errors(self.circuit, self.layout,
                                   known=getattr(self, "edge_to_class", None),
                                   processes=processes)

    @staticmethod
    def _construct_conflict_graph(primitives: list[Primitive]):
        '''
            Constructs a graph where vertices are predecoding primitives
            and an edge connects two vertices, u and v, if u and v share 
            a syndrome. This graph can be used to find sets of primitives
            that can be executed in parallel.

            Parameters:
                primitives (list[Primitive]): 
                    the set of predecoding primitives for which to construct
                    the conflict graph.
            
            Returns:
                (nx.Graph): A networkx graph representing conflicts between checks
        '''
        # Generate a graph where vertices are checks and an edge connects two
        # vertices, u and v, if u and v share a syndrome
        graph = nx.Graph()
        # First add a node for each predecoding check
        for i in range(len(primitives)):
            graph.add_node(i, priority=primitives[i].priority)

        # Then, add edges between conflicting predecoding checks
        for i, curr in enumerate(primitives):
            if i >= len(primitives) - 1:
                break

            for j, other in enumerate(primitives[i+1:]):
                if set(curr.syndromes) & set(other.syndromes) != set():
                    graph.add_edge(i, i+1+j)
        
        return graph