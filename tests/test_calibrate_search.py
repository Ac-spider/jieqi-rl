import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from jieqi_rl import calibrate_search as calibration
from jieqi_rl.game import Game
from test_selfplay_server import checkpoint, single_torch_thread


def write_shard(path, deals):
    offsets, actions = [0], []
    for seed, length in deals:
        with Game(seed) as game:
            for _ in range(length):
                action = game.observe().legal_actions[0]
                actions.append(action)
                game.step(action)
        offsets.append(len(actions))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, game_seed=np.array([seed for seed, _ in deals], np.uint64),
             game_action_offsets=np.array(offsets), game_actions=np.array(actions, np.int16))


def test_sampler_replays_prefixes_and_excludes_duplicate_deals(tmp_path):
    write_shard(tmp_path / "worker-001/shard-1.npz", [(11, 3), (29, 2), (47, 1)])
    write_shard(tmp_path / "worker-002/shard-2.npz", [(11, 4), (58, 4)])
    roots = calibration.sample_roots(tmp_path, 3, 88)
    assert roots == calibration.sample_roots(tmp_path, 3, 88)
    assert {r.deal for r in roots} == {11, 29, 58}
    for root in roots:
        assert 1 <= len(root.actions) < {11: 3, 29: 2, 58: 4}[root.deal]
        with Game(root.deal) as game:
            for action in root.actions:
                assert action == game.observe().legal_actions[0]
                game.step(action)
            assert game.outcome is None
    with pytest.raises(ValueError, match="found 3"):
        calibration.sample_roots(tmp_path, 4, 88)


def test_budget_uses_measured_times_and_respects_floor():
    def cost(n):
        return {"mean_ms": n + 80}

    fixed, trials = calibration.choose_budget(cost, 20, 8, 280)
    assert abs(cost(fixed)["mean_ms"] - 280) <= 0.02 * 280
    assert fixed in [row["simulations"] for row in trials]
    assert calibration.choose_budget(cost, 20, 8, 1)[0] == 8


def test_fast_lane_keeps_searching_until_slower_measurement_finishes():
    overlap = threading.Event()
    calls = []
    roots = [(calibration.Root(i, (1,), i), i) for i in (0, 1)]

    def search(game, budget, seed):
        assert seed == game
        if game == 0 and 0 in calls:
            overlap.set()
        if game == 1:
            assert overlap.wait(timeout=5)
        calls.append(game)
        return SimpleNamespace(simulations=budget - game)

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = calibration.measure(roots, pool, 2, search, 24)
    assert len(calls) > len(rows) == 2
    stats = calibration.summary(rows)
    assert stats["actual_visits_mean"] == 23.5
    assert stats["p95_ms"] >= stats["mean_ms"] > 0


def test_cli_runs_toy_cpu_actor_through_match_search(tmp_path, checkpoint, single_torch_thread, monkeypatch):
    replay = tmp_path / "replay"
    write_shard(replay / "shard-1.npz", [(s, 3) for s in range(50, 55)])
    output = tmp_path / "result.json"
    original = calibration.time_arena.search_move
    searched = []

    def record_search(game, evaluate, config, simulations, seed):
        searched.append(seed)
        return original(game, evaluate, config, simulations, seed)

    monkeypatch.setattr(calibration.time_arena, "search_move", record_search)
    calibration.main(["--checkpoint", str(checkpoint), "--holdout", str(replay), "--out", str(output),
                      "--device", "cpu", "--initial-simulations", "2", "--candidates", "2", "--target-ms", ".001",
                      "--roots", "2", "--validation-roots", "2", "--no-cuda-graphs", "--seed", "91"])
    report = json.loads(output.read_text())
    assert report["fixed_simulations"] == report["search_config"]["candidates"] == 2
    assert report["cuda_graphs"] is False and report["device"] == "cpu"
    roots = calibration.sample_roots(replay, 5, 91)
    assert searched == [r.search_seed for r in roots]
    assert report["trials"][0]["roots"] == report["validation"]["roots"] == 2
    assert {m["deal"] for m in report["validation"]["moves"]} == {r.deal for r in roots[-2:]}
    assert report["validation"]["actual_visits_max"] == 2
