from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from jieqi_rl import learner, replay_reanalysis
from jieqi_rl.fast_search import FastGame
from jieqi_rl.model import ModelConfig, PolicyValueNet

_SEARCHED = {"policy", "visits", "action_q", "root_value", "checkpoint_step", "actor_id", "meta"}


def _actor(path: Path, seed: int, step: int) -> None:
    torch.manual_seed(seed)
    config = ModelConfig.small()
    torch.save({"model_config": asdict(config), "model": PolicyValueNet(config).state_dict(), "step": step}, path)


def _selfplay_shard(tmp_path: Path) -> Path:
    run, out = tmp_path / "run", tmp_path / "selfplay"
    run.mkdir()
    _actor(run / "last.pt", 441, 17)
    process = subprocess.run([
        sys.executable, "-m", "jieqi_rl.selfplay", "--run", str(run), "--out", str(out),
        "--worker", "3", "--threads", "2", "--games-per-engine", "2", "--simulations", "5",
        "--candidates", "3", "--fast-simulations", "2", "--fast-candidates", "2",
        "--full-fraction", "0.5", "--opening-plies", "2", "--temperature", "1",
        "--max-plies", "16", "--games-per-shard", "4", "--shards", "1", "--device", "cpu", "--seed", "994",
    ], cwd=Path(__file__).resolve().parents[1], timeout=120, capture_output=True, text=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    assert process.returncode == 0, process.stderr
    path, = out.glob("worker-003/shard-*.npz")
    return path


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def test_reanalysis_replaces_only_the_search_fields_and_feeds_the_learner(tmp_path):
    source = _selfplay_shard(tmp_path)
    actor = tmp_path / "actor.pt"
    _actor(actor, 7, 30000)
    replay = source.parent.parent
    # Capacity 3 drains each engine part-way through the shard.
    replay_reanalysis.main([
        "--actor", str(actor), "--replay", str(replay), "--worker", "5", "--min-age-steps", "10000",
        "--simulations", "5", "--candidates", "3", "--fast-simulations", "2", "--fast-candidates", "2",
        "--batch-size", "8", "--capacity", "3", "--shards", "1", "--device", "cpu",
    ])
    path, = (replay / "worker-ra005").glob("shard-*.npz")
    before, after = _load(source), _load(path)
    assert set(before) == set(after)
    for name in set(before) - _SEARCHED:
        np.testing.assert_array_equal(before[name], after[name], err_msg=name)
    for name in _SEARCHED - {"meta"}:
        assert before[name].dtype == after[name].dtype, name
    assert (after["checkpoint_step"] == 30000).all()
    assert len(set(after["actor_id"].tolist())) == 1 and after["actor_id"][0] != before["actor_id"][0]
    sums = np.add.reduceat(after["visits"].astype(np.int64), after["legal_offsets"][:-1])
    assert sums.tolist() == np.where(after["full"], 5, 2).tolist()
    assert np.array_equal(np.isnan(after["action_q"]), after["visits"] == 0)
    np.testing.assert_allclose(np.add.reduceat(after["policy"].astype(np.float32), after["legal_offsets"][:-1]), 1,
                               atol=2e-3)
    assert not np.array_equal(before["policy"], after["policy"])
    meta = json.loads(str(after["meta"]))
    assert meta["checkpoint_step"] == 30000 and meta["reanalysed_from"] == str(source)
    assert (replay / "worker-ra005" / "sources.txt").read_text().split() == [str(source)]
    targets = learner.ValueTargets("lambda", 0.25, 8, 0.92, root_value="improved", luck_correction=True)
    arrays = learner.load_selfplay(path, targets)
    assert np.isfinite(arrays["value_target_wdl"]).all()
    np.testing.assert_allclose(arrays["value_target_wdl"].sum(1), 1, atol=1e-5)
    # A second pass finds nothing new to do: the only source is done and reanalysed shards are never sources.
    assert replay_reanalysis._candidates(replay, 3000) == [source]


def test_reanalysis_skips_shards_from_recent_actors(tmp_path, monkeypatch):
    source = _selfplay_shard(tmp_path)
    actor = tmp_path / "actor.pt"
    _actor(actor, 7, 20000)
    sleeps = []

    def stop(seconds):
        sleeps.append(seconds)
        raise KeyboardInterrupt

    monkeypatch.setattr(replay_reanalysis.time, "sleep", stop)
    try:
        replay_reanalysis.main(["--actor", str(actor), "--replay", str(source.parent.parent), "--worker", "0",
                                "--min-age-steps", "19990", "--shards", "1", "--device", "cpu"])
    except KeyboardInterrupt:
        pass
    assert sleeps == [60]
    assert not list((source.parent.parent / "worker-ra000").glob("shard-*.npz"))


def test_board_chance_flags_match_the_replayed_public_board(tmp_path):
    arrays = _load(_selfplay_shard(tmp_path))
    flags = learner.chance_moves(arrays)
    expected = np.zeros(len(flags), bool)
    for game_index, seed in enumerate(arrays["game_seed"]):
        start, end = arrays["game_action_offsets"][game_index], arrays["game_action_offsets"][game_index + 1]
        game, by_ply = FastGame(int(seed)), []
        for action in arrays["game_actions"][start:end]:
            public = game.public_board
            by_ply.append(public[action // 90] in "Xx" or public[action % 90] in "Xx")
            game.step(int(action))
        game.close()
        rows = np.flatnonzero(arrays["game"] == game_index)
        expected[rows] = np.array(by_ply)[arrays["ply"][rows]]
    assert expected.any() and arrays["black_to_move"][expected].any()  # both colours flip in these games
    np.testing.assert_array_equal(flags, expected)
