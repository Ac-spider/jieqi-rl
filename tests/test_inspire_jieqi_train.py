import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.run import get_args_parser

from scripts import inspire_jieqi_train as launch


def _checkpoint(path, iteration=1200):
    torch.save({
        "iteration": iteration,
        "seed": 20261125,
        "league": [{"iteration": 1199}],
        "model": {"weight": torch.ones(1)},
        "model_config": {},
        "optimizer": {},
    }, path / "last.pt")


def test_eight_node_plan_uses_static_rendezvous_and_preserves_global_scale(tmp_path):
    env = {
        "PET_NNODES": "8", "RANK": "3", "GROUP_RANK": "3", "WORLD_SIZE": "8",
        "MASTER_HOST": "jieqi-worker-0.rendezvous", "PET_MASTER_PORT": "29400",
    }
    topology = launch.resolve_topology(env, 8, 8)
    args = launch.build_parser().parse_args([
        "--run-dir", str(tmp_path), "--target-iteration", "2200", "--nodes", "8", "--gpus-per-node", "8",
    ])
    command = launch.training_command(args, topology)
    torchrun = get_args_parser().parse_args(command[3:])

    assert topology.world_size == 64
    assert torchrun.rdzv_backend == "static"
    assert torchrun.node_rank == 3
    assert torchrun.master_addr == "jieqi-worker-0.rendezvous"
    assert torchrun.master_port == 29400
    assert torchrun.nproc_per_node == "8"
    assert torchrun.module and torchrun.training_script == "jieqi_rl.train"
    flags = torchrun.training_script_args
    assert {"--resume", "--bf16"} <= set(flags)
    assert "--opponent-cache-size" not in flags
    assert "--checkpoint-mmap" not in flags
    for key, value in {
        "--iterations": "2200", "--games-per-rank": "64", "--batch": "64",
        "--active-games-per-rank": "64", "--inference-batch": "64", "--epochs": "1",
        "--lr": "5e-06", "--seed": "20261125", "--device": "cuda", "--search-start": "1",
        "--search-fraction": "0.1", "--search-targets-per-rank": "16",
    }.items():
        assert flags[flags.index(key) + 1] == value


def test_plan_passes_an_explicit_opponent_cache_size(tmp_path):
    topology = launch.resolve_topology({}, 1, 8)
    args = launch.build_parser().parse_args([
        "--run-dir", str(tmp_path), "--target-iteration", "2200", "--gpus-per-node", "8", "--opponent-cache-size", "3",
    ])
    command = launch.training_command(args, topology)
    assert command[command.index("--opponent-cache-size") + 1] == "3"


def test_plan_passes_explicit_checkpoint_mmap(tmp_path):
    topology = launch.resolve_topology({}, 1, 8)
    args = launch.build_parser().parse_args([
        "--run-dir", str(tmp_path), "--target-iteration", "2200", "--gpus-per-node", "8", "--checkpoint-mmap",
    ])
    command = launch.training_command(args, topology)
    assert command.count("--checkpoint-mmap") == 1


def test_alphazero_plan_disables_ppo_labels_and_forwards_search_configuration(tmp_path):
    topology = launch.resolve_topology({}, 1, 8)
    args = launch.build_parser().parse_args([
        "--run-dir", str(tmp_path), "--target-iteration", "1383", "--gpus-per-node", "8",
        "--algorithm", "alphazero", "--warm-start-ppo", "--az-simulations", "32", "--global-games", "256",
    ])
    command = launch.training_command(args, topology)
    assert "--warm-start-ppo" in command
    for flag, value in {"--algorithm": "alphazero", "--az-simulations": "32", "--search-targets-per-rank": "0",
                        "--games-per-rank": "32"}.items():
        assert command[command.index(flag) + 1] == value


def test_wider_gumbel_profile_reaches_canonical_learner_parser(tmp_path):
    from jieqi_rl.train import parse_training_args

    topology = launch.resolve_topology({}, 1, 8)
    args = launch.build_parser().parse_args([
        "--run-dir", str(tmp_path), "--target-iteration", "1383", "--gpus-per-node", "8",
        "--algorithm", "alphazero", "--az-root-selection", "gumbel", "--az-upgrade", "--critic-aux",
        "--az-gumbel-candidates", "8", "--az-simulations", "48", "--az-max-simulations", "64",
        "--az-reanalysis-candidates", "8", "--az-reanalysis-simulations", "96",
    ])
    command = launch.training_command(args, topology)
    flags = get_args_parser().parse_args(command[3:]).training_script_args
    profile = parse_training_args(flags)
    assert (profile.az_gumbel_candidates, profile.az_simulations, profile.az_max_simulations) == (8, 48, 64)
    assert (profile.az_reanalysis_candidates, profile.az_reanalysis_simulations) == (8, 96)
    assert profile.critic_aux and profile.az_tactical_weight == profile.az_material_weight == 0.05
    with pytest.raises(SystemExit):
        parse_training_args([*flags, "--az-reanalysis-simulations", "64"])


def test_learning_rate_ramp_and_replay_window_reach_the_learner(tmp_path):
    from jieqi_rl.train import parse_training_args

    topology = launch.resolve_topology({}, 1, 8)
    args = launch.build_parser().parse_args([
        "--run-dir", str(tmp_path), "--target-iteration", "1383", "--gpus-per-node", "8",
        "--algorithm", "alphazero", "--az-root-selection", "gumbel", "--lr", "5e-5",
        "--lr-warmup-steps", "500", "--az-replay-iterations", "4", "--search-cpu-workers", "8",
    ])
    flags = get_args_parser().parse_args(launch.training_command(args, topology)[3:]).training_script_args
    profile = parse_training_args(flags)
    assert (profile.lr, profile.lr_warmup_steps, profile.az_replay_iterations) == (5e-5, 500, 4)
    assert profile.search_cpu_workers == 8
    # Leaving the new settings unset keeps the learner defaults.
    plain = launch.build_parser().parse_args([
        "--run-dir", str(tmp_path), "--target-iteration", "1383", "--gpus-per-node", "8", "--algorithm", "alphazero",
    ])
    command = launch.training_command(plain, topology)
    assert "--lr-warmup-steps" not in command and "--az-replay-iterations" not in command


@pytest.mark.parametrize(("extra", "match"), [
    ({"RANK": "0"}, "Conflicting node rank"),
    ({"WORLD_SIZE": "7"}, "WORLD_SIZE"),
    ({"LOCAL_RANK": "0"}, "existing torchrun worker"),
    ({"MASTER_ADDR": "127.0.0.1"}, "reachable"),
])
def test_rejects_inconsistent_platform_topology(extra, match):
    env = {"NODE_RANK": "1", "MASTER_ADDR": "node0", "MASTER_PORT": "29400", **extra}
    with pytest.raises(ValueError, match=match):
        launch.resolve_topology(env, 2, 8)


def test_require_full_nodes_and_divisible_workload(tmp_path):
    with pytest.raises(ValueError, match="full eight-GPU"):
        launch.resolve_topology({}, 2, 4)
    node = launch.resolve_topology({"NODE_RANK": "0", "MASTER_ADDR": "node0", "MASTER_PORT": "1234"}, 3, 8)
    args = launch.build_parser().parse_args([
        "--run-dir", str(tmp_path), "--target-iteration", "2200", "--nodes", "3", "--gpus-per-node", "8",
    ])
    with pytest.raises(ValueError, match="--global-games.*24"):
        launch.training_command(args, node)


def test_local_dry_run_checks_checkpoint_frontier_and_never_launches(tmp_path, monkeypatch, capsys):
    for aliases in launch.TOPOLOGY_ALIASES.values():
        for alias in aliases:
            monkeypatch.delenv(alias, raising=False)
    for name in ("WORLD_SIZE", "LOCAL_RANK", "TORCHELASTIC_RUN_ID"):
        monkeypatch.delenv(name, raising=False)
    _checkpoint(tmp_path)
    (tmp_path / "snapshot-001199.pt").touch()
    args = ["--run-dir", str(tmp_path), "--target-iteration", "2200", "--gpus-per-node", "8", "--dry-run"]
    launch.main(args)
    plan = json.loads(capsys.readouterr().out)
    assert plan["iteration"] == 1200 and not plan["complete"]
    assert "--standalone" in plan["argv"]
    _checkpoint(tmp_path, iteration=2200)
    published = (tmp_path / "last.pt").read_bytes()
    launch.main(args)
    plan = json.loads(capsys.readouterr().out)
    assert plan["iteration"] == 2200 and plan["complete"]
    assert (tmp_path / "last.pt").read_bytes() == published
    assert not list(tmp_path.glob(".inspire-node-*.lock"))


def test_resume_requires_the_checkpoint_seed_and_all_active_snapshots(tmp_path):
    _checkpoint(tmp_path)
    with pytest.raises(ValueError, match="--seed 20261125"):
        launch.inspect_checkpoint(tmp_path, seed=0)
    with pytest.raises(FileNotFoundError, match="snapshot-001199.pt"):
        launch.inspect_checkpoint(tmp_path, seed=20261125)


def test_completed_retry_exits_before_probing_devices_or_preparing_native(tmp_path, monkeypatch, capsys):
    _checkpoint(tmp_path, iteration=2200)
    (tmp_path / "snapshot-001199.pt").touch()
    monkeypatch.setattr(launch, "resolve_topology", lambda *args: launch.Topology(1, 8, 0, None, None))
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=lambda *args: None))

    def unexpected(*args, **kwargs):
        pytest.fail("A completed retry must not prepare or launch workers")

    monkeypatch.setattr(launch, "verify_devices", unexpected)
    monkeypatch.setattr(launch, "prepare_referee", unexpected)
    monkeypatch.setattr(launch.os, "execve", unexpected)
    launch.main(["--run-dir", str(tmp_path), "--target-iteration", "2200", "--gpus-per-node", "8"])

    assert json.loads(capsys.readouterr().out) == {
        "event": "inspire_jieqi_complete", "node_rank": 0, "iteration": 2200, "target_iteration": 2200,
    }


def test_native_build_is_node_local_and_refuses_unpinned_input(tmp_path, monkeypatch):
    source = tmp_path / "jqe"
    (source / "jieqi").mkdir(parents=True)
    (source / "jieqi" / "native.py").touch()
    args = SimpleNamespace(referee_root=source, native_library=None)
    calls = []
    revision = launch.REVISION

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=revision)

    monkeypatch.setattr(launch.subprocess, "run", run)
    inherited = {
        "NCCL_SOCKET_IFNAME": "eth0", "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "core.autocrlf", "GIT_CONFIG_VALUE_0": "false",
    }
    child = launch.prepare_referee(args, tmp_path, inherited)
    assert calls[0][0] == ["git", "-C", str(source), "rev-parse", "HEAD"]
    assert calls[1][0][-1].endswith("bootstrap_referee.py")
    assert calls[2][0][1] == "-c"
    assert child["JIEQI_NATIVE_LIBRARY"] == str(tmp_path / "libjieqi_rules.so")
    assert child["NCCL_SOCKET_IFNAME"] == "eth0"
    assert Path(child["JIEQI_REFEREE_ROOT"]) == source
    for _, kwargs in calls[:2]:
        assert kwargs["env"]["GIT_CONFIG_COUNT"] == "2"
        assert kwargs["env"]["GIT_CONFIG_KEY_0"] == "core.autocrlf"
        assert kwargs["env"]["GIT_CONFIG_VALUE_0"] == "false"
        assert kwargs["env"]["GIT_CONFIG_KEY_1"] == "safe.directory"
        assert kwargs["env"]["GIT_CONFIG_VALUE_1"] == str(source)
    assert calls[2][1]["env"]["GIT_CONFIG_COUNT"] == inherited["GIT_CONFIG_COUNT"] == "1"
    assert "GIT_CONFIG_KEY_1" not in child and "GIT_CONFIG_KEY_1" not in inherited

    monkeypatch.setattr(launch, "REVISION", "unexpected-revision")
    with pytest.raises(ValueError, match="offline build"):
        launch.prepare_referee(args, tmp_path, {})
    assert len(calls) == 4  # No bootstrap or subprocess smoke starts for the mismatched revision.


def test_selfplay_labels_resignation_and_playout_caps_reach_the_learner(tmp_path):
    from jieqi_rl.train import parse_training_args

    topology = launch.resolve_topology({}, 1, 8)
    args = launch.build_parser().parse_args([
        "--run-dir", str(tmp_path), "--target-iteration", "1383", "--gpus-per-node", "8",
        "--algorithm", "alphazero", "--az-root-selection", "gumbel", "--az-replay-iterations", "4",
        "--az-full-search-fraction", "0.25", "--az-fast-simulations", "16", "--az-fast-candidates", "4",
        "--az-self-play-values", "--az-replay-persist", "--az-resign-threshold", "-0.9",
        "--az-resign-plies", "3", "--az-resign-check-fraction", "0.1",
        "--recent-fraction", "0.05", "--older-fraction", "0.03",
    ])
    flags = get_args_parser().parse_args(launch.training_command(args, topology)[3:]).training_script_args
    profile = parse_training_args(flags)
    assert (profile.az_full_search_fraction, profile.az_fast_simulations, profile.az_fast_candidates) == (0.25, 16, 4)
    assert profile.az_self_play_values and profile.az_replay_persist
    assert (profile.az_resign_threshold, profile.az_resign_plies, profile.az_resign_check_fraction) == (-0.9, 3, 0.1)
    assert (profile.recent_fraction, profile.older_fraction) == (0.05, 0.03)
