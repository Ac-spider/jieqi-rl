from dataclasses import replace
import json
from random import Random

import pytest

from jieqi_rl.az_search import SearchResult
from jieqi_rl.game import Game, action_code
from jieqi_rl.model import encode_observation
from jieqi_rl.ppo import Decision, SearchTarget
from jieqi_rl.reanalysis import ReanalysisPool
from jieqi_rl.rollout_batch import alphazero_episode_samples


class Teacher:
    def __init__(self):
        self.views = []

    def evaluate(self, views):
        self.views.extend(views)
        return [SearchResult(view.legal_actions, (1, 7, *([0] * (len(view.legal_actions) - 2))), .4)
                for view in views]


def decision(view):
    return Decision(encode_observation(view), view.legal_actions[0], -.5, -.2,
                    search_target=SearchTarget((0,), (1.0,), 1.0))


def test_reanalysis_updates_only_bounded_policy_and_value_after_play():
    with Game(12) as game:
        pool = ReanalysisPool(2, seed=77, checkpoint=10)
        decisions = []
        played = []
        for _ in range(5):
            view = game.observe()
            row = decision(view)
            decisions.append(row)
            played.append(row.action)
            pool.consider(view, row, (4, 3, *([0] * (len(view.legal_actions) - 2))))
            game.step(row.action)
        records = alphazero_episode_samples(decisions, -1)
        teacher = Teacher()
        teacher.simulations = 7
        with pytest.raises(ValueError, match="must exceed"):
            pool.reanalyze(teacher)
        assert not teacher.views
        teacher.simulations = 8
        result = pool.reanalyze(teacher)

    assert result.replaced == 2
    assert len(teacher.views) == 2
    assert not result.historical
    assert played == [row.action for row in decisions]
    assert all(record.result == -1 and record.target == (0.0, 0.0, 1.0) for record in records)
    assert [row.value for row in decisions].count(.4) == 2
    assert sum(row.search_target.probabilities == (0.125, 0.875) for row in decisions) == 2


def test_durable_reanalysis_preserves_projected_capture_and_uses_policy_only(tmp_path):
    path = tmp_path / "rank0.json"
    with Game(12) as game:
        game.step(action_code("b2b9"))
        view = game.observe()
        truth = game.observe(0).history[-1].captured_identity
        assert truth is not None and view.history[-1].captured_identity is None
        pool = ReanalysisPool(2, seed=77, checkpoint=10, path=path, provenance="model-a/rank0")
        pool.consider(view, decision(view), (1,) * len(view.legal_actions))
        with pytest.raises(ValueError, match="newly committed checkpoint"):
            pool.save(10)
        pool.save(11)
        corrupt = replace(view, history=(replace(view.history[-1], captured_identity=truth),))
        with pytest.raises(ValueError, match="private capture"):
            pool.consider(corrupt, decision(corrupt), (1,) * len(view.legal_actions))

    assert json.loads(path.read_text())["positions"][0]["view"]["history"][0]["captured_identity"] is None
    with pytest.raises(ValueError, match="incompatible"):
        ReanalysisPool(2, seed=1, checkpoint=11, path=path, provenance="different")
    with pytest.raises(ValueError, match="incompatible"):
        ReanalysisPool(2, seed=1, checkpoint=10, path=path, provenance="model-a/rank0")
    teacher = Teacher()
    result = ReanalysisPool(2, seed=1, checkpoint=11, path=path, provenance="model-a/rank0").reanalyze(teacher)
    assert result.replaced == 0 and len(result.historical) == 1
    assert teacher.views == [view]
    with Game.from_observation(teacher.views[0], Random(3)) as sampled:
        assert sampled.observe() == view
    learned = result.historical[0]
    assert learned.outcome_log_probs is None
    assert learned.search_target.probabilities == (0.125, 0.875)
