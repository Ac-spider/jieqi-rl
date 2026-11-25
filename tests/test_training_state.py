import json
import math
from types import SimpleNamespace

import pytest
import torch

import jieqi_rl.train as training


def test_collection_refills_short_games_and_uses_every_scheduled_result(monkeypatch):
    lengths = [1, 3, 1, 2]
    opened = []
    batches = []

    class FixtureGame:
        truth = "." * 90
        outcome = None
        turn = 0
        no_capture_plies = 0
        position_occurrences = 1

        def __init__(self, _seed):
            self.id = len(opened)
            opened.append(self.id)
            self.left = lengths[self.id]

        def observe(self):
            return self

        def step(self, _action):
            self.left -= 1
            self.turn = 1 - self.turn
            if not self.left:
                self.outcome = 0

        def close(self):
            assert self.left == 0

    class FixtureActor:
        def __init__(self, *_args):
            self.policy_statistics = torch.zeros(len(training.POLICY_PHASES), len(training.POLICY_TOTALS))

        def sample(self, observations, _reward):
            batches.append([observation.id for observation in observations])
            return [training.Decision(None, 0, 0, 0) for _ in observations]

    monkeypatch.setattr(training, "Game", FixtureGame)
    monkeypatch.setattr(training, "Actor", FixtureActor)
    args = SimpleNamespace(seed=1, inference_batch=2, games_per_rank=4, active_games_per_rank=2,
                           prioritized=False, search_start=21, search_fraction=0., older_fraction=0.,
                           recent_fraction=0., gae_lambda=.98)
    samples, _, stats = training.collect(None, None, [], None, args, SimpleNamespace(rank=0), 1, training.RewardConfig())
    assert batches == [[0, 1], [1, 2], [1, 3], [3]]
    assert len(samples) == sum(lengths) and {sample.result for sample in samples} == {0}
    assert dict(zip(training.STATS, stats, strict=True))["self_play_games"] == 4


def test_legacy_adam_slots_continue_and_rules_head_starts_with_fresh_slots():
    model = training.PolicyValueNet(training.ModelConfig.small())
    old_parameters = [param for name, param in model.named_parameters() if not name.startswith("outcome.")]
    old_optimizer = torch.optim.AdamW(old_parameters, lr=1e-4)
    first = old_parameters[0]
    first.sum().backward()
    old_optimizer.step()
    old = old_optimizer.state_dict()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    training.restore_optimizer(optimizer, old, model, had_outcome=False)
    assert optimizer.state[first]["step"].item() == 1
    torch.testing.assert_close(optimizer.state[first]["exp_avg"], old["state"][0]["exp_avg"])
    outcome_parameter = next(model.outcome.parameters())
    assert outcome_parameter not in optimizer.state
    optimizer.zero_grad()
    (first.sum() + outcome_parameter.sum()).backward()
    optimizer.step()
    assert optimizer.state[first]["step"].item() == 2
    assert optimizer.state[outcome_parameter]["step"].item() == 1


def test_league_actor_uses_utility_for_gae_and_rules_value_for_search():
    from jieqi_rl.game import Game

    class DifferentValueHeads(torch.nn.Module):
        def forward(self, batch, *, include_outcome=False, packed_policy=False, value_only=False):
            assert packed_policy or value_only
            logits = torch.zeros_like(batch.legal_actions, dtype=torch.float32)
            utility = torch.tensor([[5.0, 0, 0]])
            outcome = torch.tensor([[0.0, 0, 5.0]])
            if value_only:
                return outcome
            return (logits, utility, outcome) if include_outcome else (logits, utility)

    runtime = training.Runtime(torch.device("cpu"), rank=0, world_size=1, bf16=False)
    actor = training.Actor(DifferentValueHeads(), runtime, batch_size=1)
    with Game(17) as game:
        observation = game.observe()
    decision, = actor.sample([observation])
    _, values = actor.search_predictions([observation])
    no_logits, leaf_values = actor.search_predictions([observation], policy=False)
    assert decision.action in observation.legal_actions
    assert decision.value > 0.9
    assert values[0] < -0.9
    assert no_logits is None
    assert leaf_values[0] == values[0]


def test_resume_after_first_snapshot_was_written_but_iteration_was_not_committed(tmp_path, monkeypatch):
    class Interrupted(Exception):
        pass

    write = training.atomic_save

    def write_then_interrupt(payload, path):
        write(payload, path)
        if path.name == "snapshot-000001.pt":
            raise Interrupted

    stats = dict.fromkeys(training.STATS, 0.0)
    stats.update(learner_decisions=1, plies=1, red_wins=1, self_play_games=1, utility_sum=1, utility_squares=1)
    monkeypatch.setattr(training, "collect", lambda *args: ([], {}, list(stats.values())))
    monkeypatch.setattr(training, "optimize", lambda *args: {})
    monkeypatch.setattr(training, "atomic_save", write_then_interrupt)
    args = ["--out", str(tmp_path), "--smoke-model", "--iterations", "1", "--snapshot-every", "1"]
    with pytest.raises(Interrupted):
        training.main(args)
    assert torch.load(tmp_path / "last.pt", weights_only=True)["iteration"] == 0
    assert (tmp_path / "snapshot-000001.pt").is_file()

    monkeypatch.setattr(training, "atomic_save", write)
    training.main([*args, "--resume"])
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    assert saved["iteration"] == 1
    assert [entry["iteration"] for entry in saved["league"]] == [1]


def test_league_training_runs_end_to_end_and_logs_every_iteration(tmp_path, capsys):
    """Self-play, a frozen snapshot, a search opponent, shaping and resume in one small run."""
    args = [
        "--out", str(tmp_path), "--smoke-model", "--games-per-rank", "3", "--batch", "128", "--epochs", "1",
        "--snapshot-every", "1", "--search-start", "2", "--search-fraction", "0.34", "--recent-fraction", "0.33",
        "--older-fraction", "0", "--search-candidates", "2", "--search-worlds", "2",
        "--shaping", "0.5", "--draw-margin", "1", "--material-iterations", "2", "--draw-reward", "-0.05",
        "--seed", "3",
    ]
    training.main([*args, "--iterations", "1"])
    # Resume with no reward flags, inheriting every setting from the checkpoint.
    training.main([
        "--out", str(tmp_path), "--iterations", "3", "--resume", "--seed", "3",
        "--games-per-rank", "3", "--batch", "128", "--epochs", "1", "--snapshot-every", "1",
        "--search-start", "2", "--search-fraction", "0.34", "--recent-fraction", "0.33",
        "--older-fraction", "0", "--search-candidates", "2", "--search-worlds", "2",
    ])
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    logged = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert printed == logged
    assert [entry["iteration"] for entry in logged] == [1, 2, 3]
    assert [entry["shaping"] for entry in logged] == pytest.approx([0.5, 0.25, 0.0])
    assert [entry["draw_margin"] for entry in logged] == pytest.approx([1.0, 0.5, 0.0])
    expected_reward = dict(shaping=0.5, draw_margin=1.0, draw_reward=-0.05, material_iterations=2)
    for entry in logged:
        assert entry["draw_reward"] == -0.05
        assert entry["reward_settings"] == expected_reward
        assert entry["optimizer_settings"]["nominal_global_batch"] == 128
        assert (entry["mean_draw_lead"] is None) == (entry["draws"] == 0)
        assert entry["games"] == 3 == entry["red_wins"] + entry["draws"] + entry["black_wins"]
        assert entry["games"] == (
            entry["self_play_games"] + entry["historical_opponent_games"] + entry["search_opponent_games"]
        )
        assert entry["learner_decisions"] >= entry["plies"] / 2 - entry["games"]
        assert entry["optimizer_steps"] >= 1
        assert entry["optimizer_samples"] >= entry["optimizer_steps"]
        assert entry["sampling_seconds"] == entry["sampling_seconds_mean"] == entry["sampling_seconds_min"]
        assert entry["iteration_seconds"] >= entry["sampling_seconds"] + entry["optimizer_seconds"]
        assert entry["plies_per_second"] == pytest.approx(entry["plies"] / entry["iteration_seconds"])
        for prefix in ("search", "historical"):
            assert sum(entry[f"{prefix}_opponent_{result}"] for result in ("wins", "draws", "losses")) == (
                entry[f"{prefix}_opponent_games"]
            )
        for name in ("policy_loss", "value_loss", "entropy", "kl", "clip_fraction", "grad_norm", "mean_game_plies",
                     "value_residual_mean"):
            assert math.isfinite(entry[name])
    assert logged[0]["self_play_games"] == 3  # No snapshot exists before the first one is saved.
    assert sum(entry["historical_opponent_games"] + entry["search_opponent_games"] for entry in logged[1:]) > 0
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    assert saved["iteration"] == 3
    assert [entry["iteration"] for entry in saved["league"]] == [1, 2, 3]
    assert saved["reward_settings"] == expected_reward


def test_legacy_resume_uses_strict_reward_except_explicit_override(tmp_path, monkeypatch):
    stats = dict.fromkeys(training.STATS, 0.0)
    stats.update(learner_decisions=1, plies=1, red_wins=1, self_play_games=1, utility_sum=1, utility_squares=1)
    observed_rewards = []

    def collect(*args):
        observed_rewards.append(args[-1])
        return [], {}, list(stats.values())

    monkeypatch.setattr(training, "collect", collect)
    monkeypatch.setattr(training, "optimize", lambda *args: {})
    args = ["--out", str(tmp_path), "--smoke-model"]
    training.main([*args, "--iterations", "1"])
    path = tmp_path / "last.pt"
    state = torch.load(path, weights_only=True)
    del state["reward_settings"]
    torch.save(state, path)

    training.main([*args, "--resume", "--iterations", "2", "--draw-reward", "-0.1"])
    training.main([*args, "--resume", "--iterations", "3", "--draw-reward", "0", "--shaping", "0.5"])
    assert observed_rewards[1:] == [
        training.RewardConfig(draw=-0.1),
        training.RewardConfig(shaping=0.5),
    ]
    saved = torch.load(path, weights_only=True)
    assert saved["reward_settings"] == dict(shaping=0.5, draw_margin=0, draw_reward=0, material_iterations=0)


def test_timing_rates_use_slowest_rank_for_each_phase():
    summary = training.summarize_timings([(2.0, 5.0, 8.0), (4.0, 3.0, 10.0)], 240, 120)
    assert summary == dict(
        sampling_seconds=4.0, sampling_seconds_min=2.0, sampling_seconds_mean=3.0, optimizer_seconds=5.0,
        iteration_seconds=10.0, sampling_plies_per_second=60.0, sampling_learner_decisions_per_second=30.0,
        plies_per_second=24.0, learner_decisions_per_second=12.0,
    )


def test_explained_variance_removes_mean_residual():
    stats = dict.fromkeys(training.STATS, 0.0)
    # Outcomes are -1 and +1, and both predictions underestimate the outcome by 0.5.
    stats.update(learner_decisions=2, plies=2, red_wins=1, utility_squares=2.0,
                 residual_sum=1.0, residual_squares=0.5)
    summary = training.summarize(stats, [0, 0, 0])
    assert summary["value_explained_variance"] == pytest.approx(1.0)
    assert summary["value_residual_mean"] == pytest.approx(0.5)
