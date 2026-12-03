from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import random
from threading import get_ident

import numpy as np
import pytest
import torch

from jieqi_rl.fast_search import FastEngine, FastGame, SearchConfig
from jieqi_rl import time_arena
from jieqi_rl.game import Game
from jieqi_rl.model import ModelConfig, PolicyValueNet
from jieqi_rl.selfplay import encoded_search_predictions
from jieqi_rl.time_arena import move_evaluator, summarize


def test_fixed_tournament_budget_runs_actual_search_and_survives_resume(tmp_path, monkeypatch):
    class LegalPlayer:
        def __init__(self, *args):
            pass

        def action(self, observation):
            return observation.legal_actions[0]

        def close(self):
            pass

    monkeypatch.setattr(time_arena, "UCIEngine", LegalPlayer)
    monkeypatch.setattr(time_arena.EngineConfig, "load", lambda _: None)
    monkeypatch.setattr(time_arena, "Budget", lambda *args: pytest.fail("fixed budgets must bypass timing feedback"))
    net = PolicyValueNet(ModelConfig.small())
    with torch.no_grad():
        net.outcome[-1].bias.copy_(torch.tensor([0.6, 0.3, 0.1]).log())
    checkpoint, output = tmp_path / "actor.pt", tmp_path / "fixed.jsonl"
    torch.save(dict(model=net.state_dict(), model_config=asdict(net.config)), checkpoint)
    settings = tmp_path / "search.json"
    settings.write_text('{"stratified_reveals": true}')
    flags = ["--device", "cpu", "--checkpoint", str(checkpoint), "--out", str(output), "--engine", "fake",
             "--pairs", "1", "--concurrency", "2", "--max-plies", "6", "--search-settings", str(settings),
             "--candidates", "4"]
    assert time_arena.main([*flags, "--simulations", "16"]) == 0
    games = output.read_text()
    rows = [json.loads(s) for s in games.splitlines()]
    assert {r["our_color"] for r in rows} == {0, 1}
    assert all(r["sims"] == r["actual_sims"] == r["fixed_simulations"] == 16 for r in rows)
    assert time_arena.main([*flags, "--simulations", "16"]) == 0
    assert output.read_text() == games
    for changed in ([], ["--simulations", "17"]):
        with pytest.raises(SystemExit):
            time_arena.main([*flags, *changed])
    assert output.read_text() == games

    assert time_arena.main([*flags, "--simulations", "16", "--pair-offset", "1"]) == 0
    expanded = [json.loads(s) for s in output.read_text().splitlines()]
    rng = random.Random(20261129)
    expected_deals = [rng.getrandbits(63) for _ in range(2)]
    assert len(expanded) == 4
    assert {(r["deal"], r["our_color"]) for r in expanded} == {
        (deal, color) for deal in expected_deals for color in (0, 1)
    }
    with pytest.raises(SystemExit):
        time_arena.main([*flags, "--simulations", "16", "--record-values"])

    recorded = tmp_path / "recorded.jsonl"
    record_flags = flags.copy()
    record_flags[record_flags.index("--out") + 1] = str(recorded)
    assert time_arena.main([*record_flags, "--simulations", "16", "--record-values"]) == 0
    traces = [json.loads(line) for line in recorded.read_text().splitlines()]
    assert {(r["deal"], r["our_color"], r["score"], r["plies"]) for r in traces} == {
        (r["deal"], r["our_color"], r["score"], r["plies"]) for r in rows
    }
    for row in traces:
        assert len(row["actions"]) == row["plies"]
        assert [v["ply"] for v in row["move_values"]] == list(range(row["our_color"], row["plies"], 2))
        values = {v["ply"]: v for v in row["move_values"]}
        with Game(row["deal"]) as game:
            for ply, action in enumerate(row["actions"]):
                assert action in game.observe().legal_actions
                if game.turn == row["our_color"]:
                    value = values[ply]
                    assert value["action"] == action
                    assert [value["p_win"], value["p_draw"], value["p_loss"]] == pytest.approx([0.6, 0.3, 0.1])
                    assert -1 <= value["search_value"] <= 1
                    assert value["action_q"] is None or -1 <= value["action_q"] <= 1
                game.step(action)


def test_summary_weights_each_players_moves_and_reads_older_games():
    common = {"deal": 18, "fault": None, "capped": False, "score": 0.5}
    rows = [
        dict(common, our_color=0, plies=3, our_ms=9, their_ms=12, sims=90, actual_sims=86),
        dict(common, our_color=1, plies=7, our_ms=14, their_ms=17, sims=100),
    ]
    result = summarize(rows)
    assert result["our_ms"] == (2 * 9 + 3 * 14) / 5
    assert result["their_ms"] == (12 + 4 * 17) / 5
    assert result["sims"] == (2 * 90 + 3 * 100) / 5
    assert result["actual_sims"] == 86
    del rows[0]["actual_sims"]
    assert summarize(rows)["actual_sims"] is None


def test_single_lane_graph_evaluator_stays_on_search_thread(monkeypatch):
    initialized = []

    class Evaluator:
        def __init__(self, *args, **kwargs):
            initialized.append(get_ident())

        def evaluate(self, model, requests):
            assert initialized == [get_ident()]
            return requests

    monkeypatch.setattr(time_arena, "_BatchEvaluator", Evaluator)
    with move_evaluator(None, torch.device("cuda"), 8, cuda_graphs=True, concurrency=1) as evaluate:
        with ThreadPoolExecutor(max_workers=1) as lane:
            assert lane.submit(evaluate, "first").result() == "first"
            assert lane.submit(evaluate, "second").result() == "second"
    assert len(initialized) == 1 and initialized[0] != get_ident()


@pytest.mark.parametrize("device_name", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU"))])
def test_timed_search_reuses_evaluator_across_native_games(device_name):
    device = torch.device(device_name)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(941)
        model = PolicyValueNet(ModelConfig.small()).eval().to(device)
    config = SearchConfig(simulations=16, candidates=4, gumbel_scale=0)

    def search(seed, evaluate, compare=False):
        with FastGame(seed) as game, FastEngine(config, capacity=1, seed=seed, selfplay=False) as engine:
            engine.add_search(game)
            while request := engine.request():
                actual = evaluate(request)
                if compare:
                    expected = encoded_search_predictions(model, request, device)
                    for value, reference in zip(actual, expected, strict=True):
                        assert value.shape == reference.shape
                        np.testing.assert_array_equal(np.isneginf(value), np.isneginf(reference))
                        np.testing.assert_allclose(value, reference, rtol=0.01, atol=0.001)
                engine.respond(*actual)
            result = engine.harvest_search().result
            assert result.simulations == config.simulations
            return result.selected_action

    seeds = (104, 205, 306)
    with move_evaluator(model, device, config.batch_size, cuda_graphs=False) as eager:
        expected_moves = [search(seed, eager) for seed in seeds]
    with move_evaluator(model, device, config.batch_size, cuda_graphs=True) as evaluate:
        with ThreadPoolExecutor(max_workers=3) as games:
            assert list(games.map(lambda seed: search(seed, evaluate), seeds)) == expected_moves
        search(seeds[0], evaluate, compare=True)
    with move_evaluator(model, device, config.batch_size, cuda_graphs=True, concurrency=1) as evaluate:
        assert [search(seed, evaluate, compare=True) for seed in seeds] == expected_moves
