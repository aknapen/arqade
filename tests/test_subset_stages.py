'''
    Tests for deriving the subset-stage property from a built pipeline.

    Whether a predecoder has subset stages used to be answered by a hardcoded
    list of code names in remove_stages.py. It is a property of the emitted
    pipeline, so it is read off the pipeline instead: the classification lives in
    the builder, and changing it requires rebuilding predecoders rather than
    editing per-code metadata.
'''

import pytest

from arqade.arqade_builder import (
    Primitive, PipelineStructureError, SUBSET_CLASS, count_subset_stages,
)
from arqade.errors import ArqadeError


def stage(_class, count=2, offset=0):
    '''A pipeline stage of `count` primitives, all of class `_class`.'''
    return [Primitive([(1, offset + i)], [], _class) for i in range(count)]


def test_no_subset_stages_counts_zero():
    pipeline = [stage("time_like"), stage("bulk_space_like"), stage("hook_like")]
    assert count_subset_stages(pipeline) == 0


def test_trailing_subset_stages_are_counted():
    pipeline = [stage("time_like"), stage("hook_like"),
                stage(SUBSET_CLASS), stage(SUBSET_CLASS)]
    assert count_subset_stages(pipeline) == 2


def test_a_pipeline_of_only_subset_stages():
    pipeline = [stage(SUBSET_CLASS), stage(SUBSET_CLASS)]
    assert count_subset_stages(pipeline) == 2


def test_an_empty_pipeline_counts_zero():
    assert count_subset_stages([]) == 0


def test_a_subset_stage_before_the_trailing_block_is_refused():
    '''
        The count exists to size a tail slice, so a subset stage in the middle
        would be silently dropped. Better to say so.
    '''
    pipeline = [stage(SUBSET_CLASS), stage("hook_like"), stage(SUBSET_CLASS)]
    with pytest.raises(PipelineStructureError) as excinfo:
        count_subset_stages(pipeline)
    message = str(excinfo.value)
    assert "2 subset stage(s) but only 1 at the end" in message
    assert "Rebuild" in message


def test_a_mixed_stage_is_not_a_subset_stage():
    '''A stage is only a subset stage if every primitive in it is one.'''
    mixed = stage(SUBSET_CLASS, count=1) + stage("hook_like", count=1, offset=5)
    assert count_subset_stages([stage("time_like"), mixed]) == 0


def test_the_error_is_reportable_without_a_traceback():
    '''
        Entry points catch ArqadeError, so a pipeline problem has to derive from
        it or it would surface as a bare traceback.
    '''
    assert issubclass(PipelineStructureError, ArqadeError)


# --------------------------------------------------------------------------
# The slicing this count feeds, which used to be wrong
# --------------------------------------------------------------------------

def remove_stages(pipeline, num_removed):
    '''The stage-dropping logic from remove_stages.py, isolated.'''
    total = len(pipeline)
    num_subset = count_subset_stages(pipeline)
    if num_subset:
        kept = total - num_removed - num_subset
        return pipeline[:kept] + pipeline[-num_subset:]
    return pipeline[:total - num_removed]


def test_removing_stages_keeps_the_subset_stages():
    pipeline = [stage("time_like"), stage("bulk_space_like"),
                stage("hook_like"), stage(SUBSET_CLASS)]
    kept = remove_stages(pipeline, 1)
    assert len(kept) == 3
    assert all(p._class == SUBSET_CLASS for p in kept[-1])


def test_removing_stages_never_grows_the_pipeline():
    '''
        The regression this replaces: with no subset stages the old code took
        `pipeline[-0:]`, which is the whole list, so "removing" stages produced a
        predecoder with more stages than it started with.
    '''
    pipeline = [stage("time_like"), stage("bulk_space_like"),
                stage("spacetime_like"), stage("hook_like")]
    for num_removed in range(len(pipeline)):
        kept = remove_stages(pipeline, num_removed)
        assert len(kept) == len(pipeline) - num_removed


def test_removing_zero_stages_is_the_identity():
    for pipeline in (
        [stage("time_like"), stage("hook_like")],
        [stage("time_like"), stage(SUBSET_CLASS)],
    ):
        assert len(remove_stages(pipeline, 0)) == len(pipeline)


def test_subset_stages_survive_removing_everything_else():
    pipeline = [stage("time_like"), stage("hook_like"), stage(SUBSET_CLASS)]
    kept = remove_stages(pipeline, 2)
    assert len(kept) == 1
    assert all(p._class == SUBSET_CLASS for p in kept[0])
