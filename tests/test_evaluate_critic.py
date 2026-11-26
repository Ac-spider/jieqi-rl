from collections import Counter
from dataclasses import asdict
from math import log
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jieqi_rl.model import ModelConfig, PolicyValueNet
from scripts import evaluate_critic as critic


def test_critic_scores_terminal_distribution_and_corrects_squared_value_for_finite_k():
    root = critic.RootResult(
        phase="opening", source_seed="1", ply=0, turn=0, predicted_wdl=(0.5, 0.25, 0.25),
        counts=Counter({1: 1, -1: 1, None: 1}),
    )
    scores = critic.summarize_roots([root])

    assert scores["projected_v_mae"] == 0.25
    assert scores["projected_v_bias"] == 0.25
    assert scores["finite_k_corrected_projected_v_squared_error"] == -0.9375
    assert scores["mean_within_root_outcome_variance"] == 2
    assert scores["multiclass_brier"] == 0.625
    assert scores["nll"] == pytest.approx(log(8) / 2)
    assert scores["empirical_wdl_kl"] == pytest.approx(log(2) / 2)
    assert scores["top_class_accuracy"] == 0.5
    assert scores["top_class_ece"] == 0
    assert scores["wdl_counts"] == [1, 0, 1]
    assert scores["repeats_completed"] == 2
    assert scores["repeats_capped"] == 1
    assert scores["roots_with_all_repeats_completed"] == 0
    assert scores["roots_with_k_correction"] == 1


def test_metrics_weight_roots_equally_and_exclude_roots_without_completion():
    roots = [
        critic.RootResult("middle", "1", 40, 0, (0.8, 0.1, 0.1), Counter({1: 3})),
        critic.RootResult("middle", "2", 41, 1, (0.1, 0.8, 0.1), Counter({-1: 1, None: 2})),
        critic.RootResult("middle", "3", 42, 0, (0.1, 0.8, 0.1), Counter({None: 3})),
    ]
    scores = critic.summarize_roots(roots)

    assert scores["top_class_accuracy"] == 0.5
    assert scores["top_class_ece"] == pytest.approx(0.3)
    assert scores["projected_v_mae"] == pytest.approx(0.65)
    assert scores["roots_selected"] == 3
    assert scores["roots_with_completed_outcomes"] == 2
    assert scores["roots_with_all_repeats_completed"] == 1
    assert scores["roots_with_k_correction"] == 1
    assert scores["repeats_capped"] == 5
    assert critic.summarize_roots(roots[2:])["multiclass_brier"] is None
    assert critic.summarize_roots(roots[2:])["top_class_ece"] is None


def test_constant_baseline_leaves_the_evaluated_root_out():
    roots = [
        critic.RootResult("late", str(result), 130, 0, (0.4, 0.2, 0.4), Counter({result: 4}))
        for result in (-1, 1)
    ]
    baseline = critic.summarize_roots(roots)["leave_one_root_out_marginal"]
    assert baseline["nll"] == pytest.approx(log(11))
    assert baseline["multiclass_brier"] == pytest.approx(182 / 121)
    assert critic.summarize_roots(roots[:1])["leave_one_root_out_marginal"]["nll"] is None


def test_critic_checkpoint_can_change_with_root_and_continuation_policy_frozen(tmp_path, monkeypatch):
    loaded, roles = [], {}
    scorer, reference = tmp_path / "score.pt", tmp_path / "reference.pt"

    def load(path, **kwargs):
        loaded.append(path)
        return SimpleNamespace(iteration=kwargs.get("checkpoint_iteration"), path=path)

    def select_roots(chooser, **_):
        roles["source"] = chooser.policy.path
        return {"opening": []}, {"opening": {}}

    def play_branches(_, chooser, **__):
        roles["continuation"] = chooser.policy.path

    monkeypatch.setattr(critic, "FrozenPolicy", load)
    monkeypatch.setattr(critic, "select_roots", select_roots)
    monkeypatch.setattr(critic, "play_branches", play_branches)
    result = critic.main([
        "--checkpoint", str(scorer), "--source-checkpoint", str(reference),
        "--continuation-checkpoint", str(reference), "--out", str(tmp_path / "report.json"),
    ])
    assert result == 1  # This mock supplies zero scored roots.
    assert loaded == [scorer, reference]
    assert roles == {"source": reference, "continuation": reference}


class FakeGame:
    def __init__(self, *, end=10000, outcome=1):
        self.ply = 0
        self.end = end
        self.result = outcome
        self.closed = 0

    @property
    def outcome(self):
        return self.result if self.ply >= self.end else None

    def step(self, action):
        assert action == 17
        self.ply += 1

    def close(self):
        self.closed += 1


def test_continuation_batch_refills_and_keeps_black_perspective_and_terminal_at_cap():
    games = [FakeGame(end=1), FakeGame(end=2), FakeGame(end=0, outcome=0), FakeGame(end=3)]
    outcomes = {}
    batches = []

    def prepare(index):
        return critic.Branch(games[index], Random(index), index % 2, lambda result: outcomes.update({index: result}))

    def select(active, rngs):
        assert len(active) == len(rngs)
        batches.append(tuple(active))
        return [17] * len(active)

    critic.play_branches((lambda i=i: prepare(i) for i in range(len(games))), SimpleNamespace(select=select),
                         batch_size=2, max_plies=2)

    assert outcomes == {0: 1, 1: -1, 2: 0, 3: None}
    assert batches[0] == (games[0], games[1])
    assert games[2].ply == 0
    assert games[3].ply == 2
    assert [game.closed for game in games] == [1, 1, 1, 1]


def test_source_roots_are_disjoint_preselected_plies_and_keep_only_live_games(monkeypatch):
    all_games = []

    class SourceGame(FakeGame):
        def __init__(self, seed):
            super().__init__(end=30 if seed % 3 == 0 else 10000)
            self.seed = seed
            all_games.append(self)

        def observe(self):
            return (self.seed,) * self.ply

    class SourceView(tuple):
        @property
        def history(self):
            return self

    class ObservableSourceGame(SourceGame):
        def observe(self):
            return SourceView(super().observe())

    monkeypatch.setattr(critic, "Game", ObservableSourceGame)
    chooser = SimpleNamespace(select=lambda games, rngs: [17] * len(games))
    roots, support = critic.select_roots(
        chooser, roots_per_phase=2, source_games_per_phase=12, batch_size=6, seed=91, late_window=1,
    )
    selected = [root for group in roots.values() for root in group]

    assert [len(group) for group in roots.values()] == [2, 2, 2]
    assert len({root.seed for root in selected}) == 6
    assert len({game.seed for game in all_games}) == len(all_games)
    assert all(0 <= root.target_ply < 40 for root in roots["opening"])
    assert all(40 <= root.target_ply < 120 for root in roots["middle"])
    assert all(root.target_ply == 120 for root in roots["late"])
    assert all(root.target_ply == root.game.ply and root.game.outcome is None for root in selected)
    assert support["late"]["source_games"] >= support["late"]["reached_target"] >= 2
    for game in all_games:
        assert game.closed == int(game.seed not in {root.seed for root in selected})


def test_sample_consumes_only_legal_logits_and_greedy_matches_packed_order():
    view = SimpleNamespace(legal_actions=(111, 222, 333))
    game = SimpleNamespace(observe=lambda: view)
    policy = SimpleNamespace(logits=lambda _: np.array([[-50., -30., -40., -np.inf]]))
    greedy = critic.Continuation(policy, mode="greedy")
    sample = critic.Continuation(policy, mode="sample", temperature=0.01)

    assert greedy.select([game], [Random(0)]) == [222]
    assert sample.select([game], [Random(0)]) == [222]


def test_frozen_policy_refuses_missing_rules_head_and_mismatched_iteration(tmp_path):
    configuration = ModelConfig.small()
    weights = PolicyValueNet(configuration).state_dict()
    checkpoint = tmp_path / "snapshot.pt"
    payload = {"model": weights, "model_config": asdict(configuration), "iteration": 550}
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="iteration"):
        critic.FrozenPolicy(checkpoint, device="cpu", bf16=False, checkpoint_iteration=551)
    policy = critic.FrozenPolicy(checkpoint, device="cpu", bf16=False, checkpoint_iteration=550)
    assert policy.iteration == 550
    assert not policy.model.training
    assert all(not parameter.requires_grad for parameter in policy.model.parameters())
    assert policy.action_q([]) is None

    payload["model"] = {name: weights[name] for name in weights if not name.startswith("outcome.")}
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="rules-outcome"):
        critic.FrozenPolicy(checkpoint, device="cpu", bf16=False)
