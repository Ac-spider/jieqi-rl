import argparse
import shlex
import sys
from unittest.mock import Mock, call, patch

import pytest

from scripts.inspire_jieqi_actor import (
    EXTRA_COHORT_NAMESPACE, actor_loop, check_generation, cohort_shard_id, parse_args, read_checkpoint,
    run_actor, supervise, training_flags, worker_command,
)


def launcher_args(path, *extra):
    return [
        "--run-dir", str(path), "--target-iteration", "385",
        "--first-shard-id", "10012", "--gpus-per-node", "2", *extra,
    ]


def rollout_args():
    return argparse.Namespace(seed=111, algorithm="alphazero", az_root_selection="gumbel", warm_start_ppo=False)


def test_worker_identity_and_rollout_defaults(tmp_path):
    argv = launcher_args(tmp_path, "--games-per-gpu", "7", "--", "--seed", "83")
    args = parse_args(argv)
    assert args.shard_dir == tmp_path / "actor-shards"
    assert args.cohorts_per_version == 1
    launched = worker_command(argv, 1)
    worker = parse_args(launched[3:])
    assert worker.first_shard_id + worker.worker_index == 10013
    assert worker.train_flags == ["--seed", "83"]
    flags = training_flags(worker)
    for name, value in {
        "algorithm": "alphazero", "games-per-rank": "7", "active-games-per-rank": "7",
        "az-root-selection": "gumbel", "az-simulations": "16", "az-gumbel-candidates": "4",
        "az-gumbel-scale": "1.0", "az-gumbel-c-scale": "0.25", "search-fraction": "0.05",
    }.items():
        assert flags[flags.index("--" + name) + 1] == value


def test_pool_forwards_the_same_wider_gumbel_profile_as_the_learner(tmp_path):
    from jieqi_rl.train import parse_training_args
    from scripts.inspire_jieqi_actor_pool import actor_command

    controller = argparse.Namespace(
        code_dir="/inspire/hdd/global_user/bundle", run_dir=str(tmp_path),
        target_iteration=385, games_per_gpu=16, inference_batch=64, az_upgrade=True,
        critic_aux=True,
        az_simulations=48, az_gumbel_candidates=8, az_max_simulations=64,
        az_reanalysis_candidates=8, az_reanalysis_simulations=96,
    )
    command = shlex.split(actor_command(controller, {"gpus": 2, "first_id": 10012}))
    worker = parse_args(command[command.index("scripts.inspire_jieqi_actor") + 1:])
    profile = parse_training_args(training_flags(worker))
    assert (profile.az_gumbel_candidates, profile.az_simulations, profile.az_max_simulations) == (8, 48, 64)
    assert (profile.az_reanalysis_candidates, profile.az_reanalysis_simulations) == (8, 96)
    assert profile.critic_aux


def test_actor_skips_committed_cohort_and_publishes_next_version(tmp_path):
    args = parse_args(launcher_args(tmp_path, "--worker-index", "1"))
    rollout = rollout_args()
    checkpoints = [
        {"iteration": iteration, "algorithm": "alphazero", "az_root_selection": "gumbel"}
        for iteration in (383, 384, 384, 384, 385)
    ]
    read = Mock(side_effect=checkpoints)
    ready = Mock(side_effect=[[10013], []])
    collect = Mock(return_value=(["sample"], {30: [1, 0, 0]}, [7, 8]))
    publish = Mock(return_value=True)
    sleeper = Mock()
    actor_loop(args, rollout, checkpoint_reader=read, ready=ready, collect_one=collect,
               publish=publish, sleep=sleeper)
    collect.assert_called_once_with(checkpoints[1], rollout, 10013, 385)
    publish.assert_called_once_with(args.shard_dir, 385, 10013, ["sample"], {30: [1, 0, 0]}, [7, 8])
    assert sleeper.call_count == 2


def test_actor_discards_a_completed_stale_cohort(tmp_path):
    args = parse_args(launcher_args(tmp_path, "--worker-index", "0"))
    rollout = rollout_args()
    predecessor = {"iteration": 383, "algorithm": "alphazero"}
    read = Mock(side_effect=[predecessor, {"iteration": 385}, {"iteration": 385}])
    collect = Mock(return_value=(["sample"], {}, []))
    publish = Mock()
    actor_loop(args, rollout, checkpoint_reader=read, ready=lambda *_: [], collect_one=collect,
               publish=publish, sleep=Mock())
    collect.assert_called_once_with(predecessor, rollout, 10012, 384)
    publish.assert_not_called()


def test_progressive_shard_ids_preserve_original_ids_and_disjoint_worker_ranges(tmp_path):
    first = 10012
    ids = [cohort_shard_id(first + rank, ordinal) for rank in range(8) for ordinal in range(4)]
    assert ids[0] == first and ids[4] == first + 1
    assert ids[1:4] == [EXTRA_COHORT_NAMESPACE + first * 4 + ordinal for ordinal in range(1, 4)]
    assert len(set(ids)) == len(ids)
    assert all(value >= EXTRA_COHORT_NAMESPACE for index, value in enumerate(ids) if index % 4)
    assert parse_args(launcher_args(tmp_path, "--cohorts-per-version", "4")).cohorts_per_version == 4
    with pytest.raises(SystemExit):
        parse_args(launcher_args(tmp_path, "--first-shard-id", str(EXTRA_COHORT_NAMESPACE - 1)))
    with pytest.raises(SystemExit):
        parse_args(launcher_args(tmp_path, "--cohorts-per-version", "5"))


def test_actor_publishes_each_progressive_cohort_before_starting_the_next(tmp_path):
    args = parse_args(launcher_args(tmp_path, "--worker-index", "1", "--cohorts-per-version", "3"))
    rollout = rollout_args()
    state = {"iteration": 384, "algorithm": "alphazero", "az_root_selection": "gumbel"}
    read = Mock(side_effect=[state] * 6 + [{"iteration": 385}])
    calls = Mock()
    calls.collect.return_value = (["sample"], {}, [])
    calls.publish.return_value = True
    actor_loop(args, rollout, checkpoint_reader=read, ready=lambda *_: [], collect_one=calls.collect,
               publish=calls.publish, sleep=Mock())
    ids = [10013, EXTRA_COHORT_NAMESPACE + 10013 * 4 + 1, EXTRA_COHORT_NAMESPACE + 10013 * 4 + 2]
    assert calls.mock_calls == [
        item for shard_id in ids for item in (
            call.collect(state, rollout, shard_id, 385),
            call.publish(args.shard_dir, 385, shard_id, ["sample"], {}, []),
        )
    ]


def test_actor_skips_committed_ordinals_on_restart_and_breaks_before_stale_collection(tmp_path):
    args = parse_args(launcher_args(tmp_path, "--worker-index", "0", "--cohorts-per-version", "4"))
    rollout = rollout_args()
    state = {"iteration": 384, "algorithm": "alphazero", "az_root_selection": "gumbel"}
    read = Mock(side_effect=[state] * 3 + [{"iteration": 385}] * 2)
    committed_first = [cohort_shard_id(10012, ordinal) for ordinal in (0, 2)]
    calls = Mock()
    calls.collect.return_value = (["sample"], {}, [])
    calls.publish.return_value = True
    actor_loop(args, rollout, checkpoint_reader=read, ready=lambda *_: committed_first, collect_one=calls.collect,
               publish=calls.publish, sleep=Mock())
    missing_first = cohort_shard_id(10012, 1)
    assert calls.mock_calls == [
        call.collect(state, rollout, missing_first, 385),
        call.publish(args.shard_dir, 385, missing_first, ["sample"], {}, []),
    ]


def test_progressive_gpu_actor_loads_one_model_per_version_and_changes_seed_by_cohort(tmp_path, monkeypatch):
    import torch
    from jieqi_rl import model, train
    from scripts import inspire_jieqi_actor as launcher

    args = parse_args(launcher_args(tmp_path, "--worker-index", "0", "--cohorts-per-version", "3"))
    rollout = argparse.Namespace(seed=111, critic_aux=False, az_q_width=0, opponent_cache_size=0, inference_batch=64)
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(torch.cuda, "get_device_capability", Mock(return_value=(8, 9)))
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(train, "parse_training_args", Mock(return_value=rollout))
    monkeypatch.setattr(train, "OpponentCache", Mock())

    class FixtureModel:
        def __init__(self, config):
            self.config = config

        def requires_grad_(self, *args):
            return self

        def to(self, *args):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(model, "PolicyValueNet", FixtureModel)
    load = Mock(return_value=True)
    monkeypatch.setattr(model, "load_policy_state", load)
    actual_seeds = []

    def collect(_model, _config, _pool, _path, _rollout, runtime, iteration, _reward, *, opponent_cache):
        actual_seeds.append((runtime.rank, iteration, torch.initial_seed()))
        stats = [0] * len(train.STATS)
        stats[train.STATS.index("draws")] = args.games_per_gpu
        return [], {}, stats

    monkeypatch.setattr(train, "collect", collect)
    base = {"iteration": 383, "model_config": {}, "model": {"old": 1}, "league": []}
    following = {**base, "iteration": 384, "model": {"new": 2}}

    def cohorts(_args, _rollout, *, collect_one, **kwargs):
        for state, ordinal in ((base, 0), (base, 1), (base, 2), (following, 0)):
            collect_one(state, rollout, cohort_shard_id(10012, ordinal), state["iteration"] + 1)

    monkeypatch.setattr(launcher, "actor_loop", cohorts)
    with torch.random.fork_rng():
        run_actor(args)
    assert [entry.args[1] for entry in load.call_args_list] == [{"old": 1}, {"new": 2}]
    assert [entry[:2] for entry in actual_seeds] == [
        (10012, 384), (cohort_shard_id(10012, 1), 384), (cohort_shard_id(10012, 2), 384), (10012, 385),
    ]
    assert len({entry[2] for entry in actual_seeds}) == 4


def test_legacy_puct_checkpoint_can_only_be_initial_gumbel_predecessor():
    legacy = {"iteration": 383, "algorithm": "alphazero"}
    rollout = rollout_args()
    check_generation(legacy, rollout, first_policy=True)
    with pytest.raises(ValueError, match="Checkpoint root 'puct'"):
        check_generation(legacy, rollout, first_policy=False)


@pytest.mark.skipif(sys.platform != "linux", reason="Inspire uses Linux file-descriptor paths")
def test_checkpoint_replacement_cannot_mix_metadata_and_mapped_weights(tmp_path):
    torch = pytest.importorskip("torch")
    path, replacement = tmp_path / "last.pt", tmp_path / "replacement.pt"
    for target, version in ((path, 383), (replacement, 384)):
        torch.save({
            "iteration": version, "seed": 111, "league": [], "model_config": {},
            "model": {"weight": torch.tensor([version])},
        }, target)
    load = torch.load

    def replace_and_load(pinned, **kwargs):
        replacement.replace(path)
        return load(pinned, **kwargs)

    with patch.object(torch, "load", side_effect=replace_and_load):
        old = read_checkpoint(path, 111)
    assert (old["iteration"], old["model"]["weight"].item()) == (383, 383)
    new = read_checkpoint(path, 111)
    assert (new["iteration"], new["model"]["weight"].item()) == (384, 384)


def test_supervisor_cleans_up_after_nonfirst_worker_failure():
    first, second = Mock(), Mock()
    first.poll.return_value = None
    second.poll.return_value = 17
    with patch("scripts.inspire_jieqi_actor.subprocess.Popen", side_effect=(first, second)):
        with pytest.raises(RuntimeError, match="worker 1 exited with status 17"):
            supervise([["first"], ["second"]], {})
    first.terminate.assert_called_once()
    second.terminate.assert_not_called()
    first.wait.assert_called_once()
    second.wait.assert_called_once()
