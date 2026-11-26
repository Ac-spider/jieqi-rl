import math
from types import SimpleNamespace

import pytest
import torch

from jieqi_rl import train as training
from jieqi_rl.search_targets import make_search_target


def test_soft_target_uses_the_real_size_of_each_layout_group():
    decision = SimpleNamespace(encoded=SimpleNamespace(legal_actions=(10, 20, 30)))
    first = ((30, 1.0), (10, 0.0))
    second = ((30, 0.5), (10, 0.0))
    target, margin = make_search_target(decision, first, second, worlds=3, temperature=0.5)
    assert target.slots == (2, 0)
    best = 1 / (1 + math.exp(-4 / 3))
    assert target.probabilities == pytest.approx((best, 1 - best))
    assert target.confidence == 1
    assert margin == pytest.approx(0.5)
    assert make_search_target(decision, first, ((30, 0.0), (10, 0.5)), 3, 0.5) is None


def test_adding_search_targets_keeps_sampled_moves_and_terminal_targets(monkeypatch, tmp_path):
    def prefer_first_move(_self, views):
        assert all(view.viewer == view.turn for view in views)
        rows = [((view.legal_actions[0], 0.5), (view.legal_actions[1], 0.0)) for view in views]
        return rows, rows

    monkeypatch.setattr(training.Search, "evaluate_split", prefer_first_move)
    config = training.ModelConfig.small()
    model = training.PolicyValueNet(config)
    runtime = training.Runtime(torch.device("cpu"), 0, 1, False)
    reward = training.RewardConfig()
    args = SimpleNamespace(seed=241, inference_batch=4, games_per_rank=2, active_games_per_rank=2,
                           prioritized=False, search_start=1, search_fraction=0., older_fraction=0.,
                           recent_fraction=0., gae_lambda=.98, search_targets_per_rank=0,
                           search_worlds=2, search_candidates=2, search_depth=0, search_target_temperature=0.1)

    def play():
        torch.manual_seed(243)
        return training.collect(model, config, [], tmp_path, args, runtime, 1, reward)

    baseline, _, _ = play()
    args.search_targets_per_rank = 6
    labeled, _, statistics = play()
    targets = [sample.decision.search_target for sample in labeled if sample.decision.search_target is not None]
    assert len(targets) == 6 and all(target.slots == (0, 1) for target in targets)

    def experience(samples):
        return [(row.decision.action, row.decision.log_prob, row.advantage, row.target, row.result) for row in samples]

    assert experience(labeled) == experience(baseline)
    stats = dict(zip(training.STATS, statistics, strict=True))
    assert stats["search_target_labels"] == stats["search_target_roots"] == 6
    assert stats["search_opponent_games"] == 0
