import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import jieqi_rl.train as training


def _stats():
    stats = dict.fromkeys(training.STATS, 0.0)
    stats.update(learner_decisions=1, plies=1, red_wins=1, self_play_games=1)
    return list(stats.values())


def test_linear_warmup_reaches_the_target_and_then_holds_it():
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1e-4)
    warmup = training.LinearWarmup(1e-4, 1e-3, 4)
    rates = [warmup.apply(optimizer) for _ in range(6)]
    assert rates == pytest.approx([3.25e-4, 5.5e-4, 7.75e-4, 1e-3, 1e-3, 1e-3])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)


def test_resumed_rate_change_ramps_from_the_committed_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "collect", lambda *a, **kw: ([], {}, _stats()))
    seen = []

    def optimize(model, optimizer, samples, args, runtime, *, warmup=None):
        seen.append((optimizer.param_groups[0]["lr"], None if warmup is None else warmup.start))
        for _ in range(2):
            if warmup is not None:
                warmup.apply(optimizer)
        return {"learning_rate": optimizer.param_groups[0]["lr"]}

    monkeypatch.setattr(training, "optimize", optimize)
    base = ["--out", str(tmp_path), "--smoke-model"]
    training.main([*base, "--iterations", "1", "--lr", "1e-4", "--lr-warmup-steps", "4"])
    ramp = [*base, "--resume", "--lr", "1e-3", "--lr-warmup-steps", "4"]
    training.main([*ramp, "--iterations", "2"])
    # A restart during the ramp starts a new window from the committed intermediate rate.
    training.main([*ramp, "--iterations", "4"])
    training.main([*ramp, "--iterations", "5"])
    assert seen[0] == (pytest.approx(1e-4), None)
    assert seen[1] == (pytest.approx(1e-4), pytest.approx(1e-4))
    assert seen[2] == (pytest.approx(5.5e-4), pytest.approx(5.5e-4))
    assert seen[3] == (pytest.approx(7.75e-4), pytest.approx(5.5e-4))
    # The second ramp finished at the target, so the last resume needs no warmup.
    assert seen[4] == (pytest.approx(1e-3), None)
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    assert saved["optimizer"]["param_groups"][0]["lr"] == pytest.approx(1e-3)


def test_alphazero_updates_on_a_sliding_window_of_rank_local_rounds(tmp_path, monkeypatch):
    from jieqi_rl.ppo import Sample

    def rows(iteration):
        # The decision action tags the round that produced each row.
        return [Sample(training.Decision(None, iteration, 0.0, 0.0), 0.0, (1.0, 0.0, 0.0), 1) for _ in range(2)]

    monkeypatch.setattr(training, "collect", lambda *a, **kw: (rows(a[6]), {}, _stats()))
    seen = []

    def optimize(model, optimizer, samples, args, runtime, *, warmup=None):
        seen.append([f"round-{row.decision.action}-x" for row in samples])
        return {}

    monkeypatch.setattr(training, "optimize", optimize)
    training.main(["--out", str(tmp_path), "--smoke-model", "--algorithm", "alphazero",
                   "--iterations", "4", "--az-replay-iterations", "3"])
    rounds = [sorted(row.split("-")[1] for row in samples) for samples in seen]
    assert rounds == [["1", "1"], ["1", "1", "2", "2"], ["1", "1", "2", "2", "3", "3"],
                      ["2", "2", "3", "3", "4", "4"]]
    # The current round always leads, so the newest rows are never truncated.
    assert all(samples[0].startswith(f"round-{index}-") for index, samples in enumerate(seen, 1))
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["replay_window_iterations"] for row in rows] == [1, 2, 3, 3]
    assert [row["replay_samples"] for row in rows] == [0, 2, 4, 4]
    assert rows[-1]["optimizer_settings"]["replay_iterations"] == 3


def test_replay_beyond_one_round_requires_alphazero_targets():
    with pytest.raises(SystemExit):
        training.parse_training_args(["--out", "unused", "--az-replay-iterations", "2"])
    with pytest.raises(SystemExit):
        training.parse_training_args(["--out", "unused", "--lr-warmup-steps", "-1"])
    args = training.parse_training_args(["--out", "unused", "--algorithm", "alphazero",
                                         "--az-replay-iterations", "4", "--lr-warmup-steps", "500"])
    assert (args.az_replay_iterations, args.lr_warmup_steps) == (4, 500)


class _TwoMovePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2))

    def forward(self, batch, **options):
        size = batch.legal_actions.shape[0]
        value = (self.logits[:1] * 0).expand(size, 3)
        return self.logits.expand(size, -1), value, value


def test_optimizer_applies_the_warmup_rate_before_every_step():
    from jieqi_rl.ppo import SearchTarget

    runtime = training.Runtime(torch.device("cpu"), 0, 1, False)
    model = _TwoMovePolicy()
    with training.Game(13) as game:
        view = game.observe()
    view = replace(view, legal_actions=view.legal_actions[:2])
    decision = training.Decision(training.encode_observation(view), view.legal_actions[0], 0.0, 0.0,
                                 search_target=SearchTarget((0,), (1.,), 1.))
    sample, = training.alphazero_episode_samples([decision], result=0)
    args = SimpleNamespace(batch=1, epochs=1, grad_norm=1.0, algorithm="alphazero", az_q_weight=0.,
                           az_outcome_weight=1.)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.)
    warmup = training.LinearWarmup(0., 0.4, 4)
    metrics = training.optimize(model, optimizer, [sample, sample, sample], args, runtime, warmup=warmup)
    assert metrics["optimizer_steps"] == 3
    assert metrics["learning_rate"] == pytest.approx(0.3)
    # SGD moved the logits with rates 0.1, 0.2 and 0.3 toward the searched move.
    assert model.logits[0].item() > 0 > model.logits[1].item()
    assert math.isclose(warmup.taken, 3)


def test_replayed_rounds_train_the_policy_but_not_the_value_head(tmp_path, monkeypatch):
    from jieqi_rl.ppo import Sample

    def rows(iteration):
        return [Sample(training.Decision(None, 0, 0.0, 0.0), 0.0, (1.0, 0.0, 0.0), 1, value_label=True)
                for _ in range(2)]

    monkeypatch.setattr(training, "collect", lambda *a, **kw: (rows(a[6]), {}, _stats()))
    seen = []

    def optimize(model, optimizer, samples, args, runtime, *, warmup=None):
        seen.append([row.value_label for row in samples])
        return {}

    monkeypatch.setattr(training, "optimize", optimize)
    training.main(["--out", str(tmp_path), "--smoke-model", "--algorithm", "alphazero",
                   "--iterations", "3", "--az-replay-iterations", "2"])
    assert seen == [[True, True], [True, True, False, False], [True, True, False, False]]
