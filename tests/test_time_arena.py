from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from jieqi_rl.fast_search import FastEngine, FastGame, SearchConfig
from jieqi_rl.model import ModelConfig, PolicyValueNet
from jieqi_rl.selfplay import encoded_search_predictions
from jieqi_rl.time_arena import move_evaluator, summarize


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
