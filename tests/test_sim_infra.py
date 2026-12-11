'''
    Tests for the simulation infrastructure shared by the experiments
    (arqade.sim).
'''

import json
import os
import signal
import sys
import time

import numpy as np
import pytest

from arqade.predecoders import Arqade, Pinball
from arqade.sim.checkpoint import (Checkpoint, CheckpointMismatch, Progress, results_match,
                                   write_results)
from arqade.sim.cli import ConfigError, make_parser, parse_config
from arqade.sim.decoders import DECODERS, build_decoder
from arqade.sim.instance import CodeInstance
from arqade.sim.noise import apply_noise
from arqade.sim.runner import (MAX_TASK_SHOTS, TARGET_NUM_TASKS, Interrupted, chunk_sizes,
                               run_tasks, split_tasks, task_seed)
from arqade.sim.sampling import StimSampler
from arqade.sim.syndromes import SyndromeLayout, SyndromeLayoutError
from arqade.sim.tally import tally_ler


# --------------------------------------------------------------------------
# Detector layout
# --------------------------------------------------------------------------

def regular(num_detectors=6):
    return SyndromeLayout.regular(num_detectors, num_slots=3, num_rounds=2)


def test_detectors_are_laid_out_round_by_round():
    dets = np.arange(6, dtype=np.uint8)
    assert regular().to_rounds(dets).tolist() == [[0, 1, 2], [3, 4, 5]]
    assert regular().is_regular


def test_missing_detectors_are_zero_padded():
    rounds = regular(5).to_rounds(np.ones(5, dtype=np.uint8))
    assert rounds.tolist() == [[1, 1, 1], [1, 1, 0]]


def test_batches_keep_their_shot_axis():
    assert regular().to_rounds(np.zeros((4, 6), dtype=np.uint8)).shape == (4, 2, 3)


def test_rounds_never_alias_the_detectors():
    '''Predecoders modify their input, which must not reach the sampled shots.'''
    dets = np.ones(6, dtype=np.uint8)
    regular().to_rounds(dets)[0, 0] = 0
    assert dets[0] == 1


def test_too_many_detectors_are_refused():
    with pytest.raises(SyndromeLayoutError):
        regular(7)
    with pytest.raises(ValueError):
        regular().to_rounds(np.zeros(7, dtype=np.uint8))


# Five detectors, declared out of order and one of them (2) untracked
SHUFFLED = SyndromeLayout(rounds=[1, 0, -1, 0, 1], slots=[0, 1, -1, 0, 1], num_rounds=2,
                          num_slots=2)


def test_a_layout_places_each_tracked_detector_and_drops_the_others():
    dets = np.array([[1, 0, 1, 0, 0], [0, 1, 1, 1, 1]], dtype=np.uint8)
    assert not SHUFFLED.is_regular
    assert SHUFFLED.to_rounds(dets).tolist() == [[[0, 0], [1, 0]], [[1, 1], [0, 1]]]
    assert SHUFFLED.locate(0) == (1, 0) and SHUFFLED.locate(2) is None
    assert SHUFFLED.tracked_detectors(dets).tolist() == [[1, 0, 0, 0], [0, 1, 1, 1]]


def test_residual_detectors_keep_the_untracked_ones():
    dets = np.array([[1, 1, 1, 1, 1]], dtype=np.uint8)
    cleared = np.zeros((1, 2, 2), dtype=np.uint8)
    cleared[0, 1, 1] = 1  # detector 4 is left
    assert SHUFFLED.to_detectors(cleared, dets).tolist() == [[0, 0, 1, 0, 1]]
    # And for a regular layout, the residual is the buffer itself
    flat = np.arange(6, dtype=np.uint8)
    assert regular().to_detectors(regular().to_rounds(flat), flat).tolist() == flat.tolist()


@pytest.mark.parametrize("rounds,slots", [([0, 0], [1, 1]),    # two detectors, one place
                                          ([0, 2], [0, 0]),    # outside the rounds
                                          ([0, -1], [0, 1])])  # a round but no slot
def test_inconsistent_layouts_are_refused(rounds, slots):
    with pytest.raises(SyndromeLayoutError):
        SyndromeLayout(rounds, slots, num_rounds=2, num_slots=2)


# --------------------------------------------------------------------------
# Tallying logical errors
# --------------------------------------------------------------------------

def test_tally_with_a_predecoder():
    # shots: predecoded correctly, predecoded wrongly, decoded correctly,
    # decoded wrongly
    complex_mask = np.array([False, False, True, True])
    obs = np.array([[1], [0], [1], [1]])
    pre_obs = np.array([[1], [1], [0], [0]])
    dec_obs = np.array([[0], [0], [1], [0]])
    assert tally_ler(complex_mask, pre_obs, dec_obs, obs, True) == {
        "num_l1_shots": 2, "num_l1_errors": 1, "num_l2_shots": 2, "num_l2_errors": 1
    }


def test_undetectable_logical_errors_are_counted():
    '''
        A shot with no detection events but a flipped observable is a logical
        error for whichever level resolves it.
    '''
    obs = np.array([[1]])
    no_prediction = np.zeros((1, 1), dtype=np.uint8)

    with_l1 = tally_ler(np.array([False]), no_prediction, no_prediction, obs, True)
    assert with_l1["num_l1_errors"] == 1

    without_l1 = tally_ler(np.array([False]), no_prediction, no_prediction, obs, False)
    assert without_l1 == {"num_l1_shots": 0, "num_l1_errors": 0,
                          "num_l2_shots": 1, "num_l2_errors": 1}


def test_a_shot_fails_if_any_observable_is_wrong():
    obs = np.array([[1, 0]])
    counts = tally_ler(np.array([True]), obs, np.array([[1, 1]]), obs, True)
    assert counts["num_l2_errors"] == 1


# --------------------------------------------------------------------------
# Splitting work into tasks and seeding them
# --------------------------------------------------------------------------

@pytest.mark.parametrize("num_shots", [1, 10, 100_000, 1_000_000, 10**8 + 3])
def test_tasks_cover_every_shot(num_shots):
    tasks = split_tasks(num_shots)
    assert sum(tasks) == num_shots
    assert len(tasks) <= max(TARGET_NUM_TASKS + 1, num_shots // MAX_TASK_SHOTS + 1)
    assert max(tasks) <= MAX_TASK_SHOTS


def test_no_shots_means_no_tasks():
    assert split_tasks(0) == []


def test_chunks_cover_every_shot():
    assert list(chunk_sizes(10, 4)) == [4, 4, 2]
    assert list(chunk_sizes(0, 4)) == []


def test_task_seeds_are_reproducible_and_distinct():
    assert task_seed(7, 0, 1, 2) == task_seed(7, 0, 1, 2)
    assert task_seed(7, 0, 1, 2) != task_seed(7, 0, 1, 3)
    assert task_seed(None, 0, 1, 2) is None


# --------------------------------------------------------------------------
# Checkpoints and resuming
# --------------------------------------------------------------------------

SETTINGS = {"instance": "[[9,1,3]]", "error_rate": 0.01, "num_tasks": 6}


def count_task(num_shots):
    '''A task whose statistics just count its shots.'''
    return {"shots": num_shots, "tasks": 1}


def slow_task(num_shots):
    time.sleep(0.2)
    return count_task(num_shots)


def test_progress_is_summed_without_modifying_the_original():
    start = Progress()
    later = start.add(3, {"shots": 5}).add(1, {"shots": 2})
    assert later == Progress(frozenset({1, 3}), {"shots": 7})
    assert start == Progress()


def test_checkpoints_round_trip(tmp_path):
    checkpoint = Checkpoint(tmp_path / "a" / "ckpt.json", SETTINGS)
    assert checkpoint.load() == Progress()

    progress = Progress().add(0, {"shots": 4}).add(2, {"shots": 4})
    checkpoint.save(progress)
    assert checkpoint.load() == progress

    checkpoint.remove()
    assert not checkpoint.path.exists()


def test_a_checkpoint_from_other_settings_is_refused(tmp_path):
    Checkpoint(tmp_path / "ckpt.json", SETTINGS).save(Progress().add(0, {"shots": 1}))
    with pytest.raises(CheckpointMismatch, match="--no_resume"):
        Checkpoint(tmp_path / "ckpt.json", {**SETTINGS, "error_rate": 0.02}).load()


def test_results_record_their_settings(tmp_path):
    path = tmp_path / "ler_0.json"
    assert not results_match(path, SETTINGS)
    write_results(path, {"num_shots": 6}, SETTINGS)
    assert results_match(path, SETTINGS)
    assert not results_match(path, {**SETTINGS, "num_tasks": 7})
    assert json.loads(path.read_text())["num_shots"] == 6


def test_results_without_settings_are_rerun(tmp_path):
    '''Results written before settings were recorded are never skipped.'''
    path = tmp_path / "ler_0.json"
    path.write_text(json.dumps({"num_shots": 6}))
    assert not results_match(path, SETTINGS)


def test_run_tasks_only_runs_unfinished_tasks(tmp_path):
    saved = []
    resumed = Progress().add(0, count_task(10)).add(4, count_task(10))
    done = run_tasks(count_task, [10] * 6, 2, resumed, saved.append, 0.0)

    assert done.completed == frozenset(range(6))
    assert done.stats == {"shots": 60, "tasks": 6}
    # With a zero interval, progress is saved after every newly finished task
    assert len(saved) == 4


def test_sigterm_saves_progress_and_stops(tmp_path):
    '''
        A SLURM time limit sends SIGTERM: the run should save what it has
        finished and stop, rather than lose it.
    '''
    checkpoint = Checkpoint(tmp_path / "ckpt.json", SETTINGS)
    signalled = []

    def save_then_signal(progress):
        # Signal once the first task has finished, so the test doesn't depend
        # on how long the worker pool takes to start
        checkpoint.save(progress)
        if not signalled:
            signalled.append(True)
            os.kill(os.getpid(), signal.SIGTERM)

    with pytest.raises(Interrupted, match="progress saved"):
        run_tasks(slow_task, [1] * 40, 2, Progress(), save_then_signal, 0.0)

    saved = checkpoint.load()
    assert 0 < len(saved.completed) < 40
    assert saved.stats["tasks"] == len(saved.completed)

    # Resuming finishes exactly the remaining tasks
    done = run_tasks(count_task, [1] * 40, 2, saved, checkpoint.save, 3600.0)
    assert done.stats == {"shots": 40, "tasks": 40}


# --------------------------------------------------------------------------
# Instances, sampling and decoders, on the surface code
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def surface_d3():
    return CodeInstance.load("surface_code", (9, 1, 3))


def test_detectors_fill_the_syndrome_rounds(surface_d3):
    assert surface_d3.syndrome_rounds == 4
    assert surface_d3.circuit.num_detectors == surface_d3.syndrome_rounds * surface_d3.num_syndromes
    assert surface_d3.layout.is_regular


def test_loading_each_predecoder(surface_d3):
    assert surface_d3.load_predecoder("None") is None
    assert isinstance(surface_d3.load_predecoder("Pinball"), Pinball)
    assert surface_d3.load_predecoder("Arqade", hardware=True).hardware
    assert not surface_d3.load_predecoder("Arqade", hardware=False).hardware
    with pytest.raises(ValueError):
        surface_d3.load_predecoder("Arqade", hardware=False, num_stages_removed=1)


def test_seeded_sampling_is_reproducible(surface_d3):
    dem = apply_noise(surface_d3.circuit, "si1000", 0.01).detector_error_model()
    first = StimSampler(dem, seed=3).sample(100)
    second = StimSampler(dem, seed=3).sample(100)
    assert all(np.array_equal(a, b) for a, b in zip(first[:2], second[:2]))
    assert first[2] is None


@pytest.mark.parametrize("name", DECODERS)
def test_batch_decoding_matches_shot_by_shot(surface_d3, name):
    dem = apply_noise(surface_d3.circuit, "si1000", 0.01).detector_error_model()
    dets, _, _ = StimSampler(dem, seed=5).sample(64)
    decoder = build_decoder(name, dem, surface_d3.distance)

    batch = np.asarray(decoder.decode_batch(dets))
    assert batch.shape == (64, surface_d3.num_observables)
    assert batch.tolist() == [np.asarray(decoder.decode(d)).tolist() for d in dets]


# --------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------

def parse(monkeypatch, argv, option_keys=()):
    monkeypatch.setattr(sys, "argv", ["prog"] + argv)
    parser = make_parser()
    parser.add_argument("-l2", "--decoder", default="mwpm")
    return parse_config(parser, option_keys=option_keys)


def test_command_line_options(monkeypatch):
    config = parse(monkeypatch, ["-i", "25,1,5", "-e", "0.001", "--seed", "4", "-t", "8"],
                   ("decoder",))
    assert [str(i) for i in config.instances] == ["[[25,1,5]]"]
    assert config.error_rates == [0.001]
    assert config.seed == 4
    assert config.num_workers == 8
    assert config.resume
    assert config.options == {"decoder": "mwpm"}


def test_argument_file(monkeypatch, tmp_path):
    arg_file = tmp_path / "args.json"
    arg_file.write_text(json.dumps({
        "code_name": "surface_code", "code_instances": [[9, 1, 3]], "error_rates": [0.01],
        "noise_model": "si1000", "num_shots": 10, "output_dir": "out/", "sim_id": 2,
        "decoder": "bposd"
    }))
    config = parse(monkeypatch, ["-f", str(arg_file)], ("decoder",))
    assert (config.num_shots, config.sim_id, config.seed) == (10, 2, None)
    assert config.options == {"decoder": "bposd"}


def test_argument_file_missing_keys(monkeypatch, tmp_path):
    arg_file = tmp_path / "args.json"
    arg_file.write_text(json.dumps({"code_name": "surface_code"}))
    with pytest.raises(ConfigError, match="missing simulation arguments"):
        parse(monkeypatch, ["-f", str(arg_file)], ("decoder",))


def test_negative_error_rates_are_refused(monkeypatch):
    with pytest.raises(ConfigError):
        parse(monkeypatch, ["-e", "-0.1"])


# --------------------------------------------------------------------------
# Batch-level progress and predecoder statistics
# --------------------------------------------------------------------------

def test_progress_adds_several_tasks_and_nested_lists_at_once():
    progress = Progress().add([0, 1], {"hist": [1, 2], "fires": [[1, 0], [0, 1]]})
    progress = progress.add(2, {"hist": [0, 3], "fires": [[2, 2], [0, 0]]})
    assert progress.completed == frozenset({0, 1, 2})
    assert progress.stats == {"hist": [1, 5], "fires": [[3, 2], [0, 1]]}


def test_progress_refuses_mismatched_lengths():
    with pytest.raises(ValueError):
        Progress().add(0, {"hist": [1, 2]}).add(1, {"hist": [1, 2, 3]})


def test_shot_stats():
    from arqade.sim.predecoder_stats import shot_stats
    dets = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=np.uint8)
    obs = np.array([[1], [0], [0], [1]], dtype=np.uint8)
    complex_mask = np.array([False, False, False, True])
    residual_weight = np.array([0, 0, 0, 1])
    assert shot_stats(dets, obs, complex_mask, residual_weight) == {
        "num_trivial_shots": 2,
        "num_undetectable_errors": 1,
        "input_weight_sum": 4,
        "residual_weight_sum": 1,
        "input_weight_hist": [2, 0, 2, 0],
        "residual_weight_hist": [0, 1, 0, 0],
    }


def test_summarize_without_and_with_fire_counts():
    from arqade.arqade_builder import Primitive
    from arqade.gpu.tables import PredecoderTables
    from arqade.sim.predecoder_stats import summarize

    stats = {"num_l1_shots": 8, "num_l1_errors": 1, "num_l2_shots": 2, "num_l2_errors": 1,
             "num_trivial_shots": 4, "num_undetectable_errors": 0,
             "input_weight_sum": 20, "residual_weight_sum": 5,
             "input_weight_hist": [4, 6], "residual_weight_hist": [0, 2],
             "seconds_sampling": 1.0, "seconds_predecoding": 2.0, "seconds_decoding": 3.0}
    summary, detail = summarize(stats, 10, None)
    assert summary["coverage"] == 0.8
    assert summary["coverage_nontrivial"] == (8 - 4) / 6
    assert summary["ler_predecoded"] == 1 / 8 and summary["ler_decoded"] == 0.5
    assert summary["density_reduction"] == 0.75
    assert summary["decoder_bandwidth_reduction"] == 1 - 2 / 6
    assert summary["seconds"] == {"sampling": 1.0, "predecoding": 2.0, "decoding": 3.0}
    assert "fires" not in summary and set(detail) == {"input_weight_hist", "residual_weight_hist"}

    # Two stages over 1-syndrome rounds, 2 rounds: a time-like primitive and a
    # trailing subset stage
    tables = PredecoderTables.from_arqade_pipeline(
        [[Primitive([(0, 0), (1, 0)], [], "time_like")], [Primitive([(0, 0)], [0], "subset")]],
        1, 2, 1)
    fires = [[3, 0], [1, 0], [0, 2]]  # windows 0 and 1, then the subset pass
    summary, detail = summarize({**stats, "fire_counts": fires}, 10, tables)
    assert summary["fires"] == {"decode_windows": 4, "subset_pass": 2,
                                "by_class": {"subset": 2, "time_like": 4},
                                "by_stage": [4, 2], "stages_never_fired": []}
    assert detail["fire_counts"].tolist() == fires
    assert detail["primitive_stage"].tolist() == [0, 1]


def test_progress_merges_sparse_histograms_and_extremes():
    progress = (Progress()
                .add(0, {"hist": {"100": 2}, "min_latency_ns": 7, "max_latency_ns": 9, "n": 1})
                .add(1, {"hist": {"100": 1, "200": 4}, "min_latency_ns": 3,
                         "max_latency_ns": None, "n": 1}))
    assert progress.stats == {"hist": {"100": 3, "200": 4}, "min_latency_ns": 3,
                              "max_latency_ns": 9, "n": 2}
