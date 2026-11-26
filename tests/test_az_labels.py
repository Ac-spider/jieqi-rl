import json
from collections import deque
from dataclasses import replace
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import jieqi_rl.train as training
from jieqi_rl.actor_shards import _encode, load_shard, publish_shard
from jieqi_rl.az_search import RootBudget, SearchResult
from jieqi_rl.ppo import SearchTarget
from jieqi_rl.rollout_batch import AlphaZeroRollout, RolloutBatch, alphazero_episode_samples


def _decision(seed=13, *, full=True, slot=0, legal=2):
    with training.Game(seed) as game:
        view = game.observe()
    view = replace(view, legal_actions=view.legal_actions[:legal])
    probabilities = tuple(1.0 if index == slot else 0.0 for index in range(legal))
    return training.Decision(training.encode_observation(view), view.legal_actions[slot], 0.0, 0.0,
                             search_target=SearchTarget(tuple(range(legal)), probabilities, 1.0), full_search=full)


class _RecordingSearch:
    def __init__(self):
        self.budgets = None

    def evaluate(self, observations, *, budgets=None, **_factories):
        self.budgets = budgets
        return [SearchResult(view.legal_actions, (1,) + (0,) * (len(view.legal_actions) - 1), 0.0,
                             (1.0,) + (0.0,) * (len(view.legal_actions) - 1), view.legal_actions[0])
                for view in observations]


def test_playout_cap_randomization_marks_fast_moves_and_passes_their_budget():
    views = []
    for seed in range(40):
        with training.Game(seed) as game:
            views.append(game.observe())
    search = _RecordingSearch()
    fast = RootBudget(4, 2, 4)
    rollout = AlphaZeroRollout(search, opening_plies=0, temperature=1.0, rng=Random(9),
                               full_fraction=0.25, fast_budget=fast, track_action_q=False)
    decisions = rollout.sample(views)
    flags = [decision.full_search for decision in decisions]
    assert search.budgets == [None if flag else fast for flag in flags]
    assert 0 < sum(flags) < len(flags)
    with pytest.raises(ValueError, match="fast budget"):
        AlphaZeroRollout(search, opening_plies=0, temperature=1.0, rng=Random(1), full_fraction=0.5)


def test_label_shards_round_trip_and_older_shards_keep_every_label():
    full, fast = _decision(full=True), _decision(full=False, slot=1)
    rows = alphazero_episode_samples([full], 1) + alphazero_episode_samples([fast], -1, value_label=False)
    data = _encode(5, 3, rows, {}, [0.0])
    assert data["full_search"].tolist() == [True, False] and data["value_label"].tolist() == [True, False]
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        assert publish_shard(directory, 5, 3, rows, {}, [0.0])
        loaded, _, _ = load_shard(directory, 5, 3)
        assert [row.decision.full_search for row in loaded] == [True, False]
        assert [row.value_label for row in loaded] == [True, False]
        # Rewrite as a version 3 shard without the label arrays.
        legacy = {name: value for name, value in data.items() if name not in ("full_search", "value_label")}
        info = json.loads(legacy["metadata"].tobytes())
        info.update(version=3, iteration=6)
        legacy["metadata"] = np.frombuffer(json.dumps(info).encode(), dtype="u1")
        np.savez_compressed(Path(directory) / "iteration-00000006-shard-00000003.npz", **legacy)
        old, _, _ = load_shard(directory, 6, 3)
        assert all(row.decision.full_search and row.value_label for row in old)


def test_fast_rows_train_no_policy_and_opponent_rows_train_no_value():
    class TwoMoves(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.zeros(2))
            self.wdl = torch.nn.Parameter(torch.zeros(3))

        def forward(self, batch, **options):
            size = batch.legal_actions.shape[0]
            return self.logits.expand(size, -1), self.wdl.expand(size, 3), self.wdl.expand(size, 3)

    runtime = training.Runtime(torch.device("cpu"), 0, 1, False)
    full = alphazero_episode_samples([_decision(full=True, slot=0)], 1)
    fast = alphazero_episode_samples([_decision(full=False, slot=1)], 1)
    opponent = alphazero_episode_samples([_decision(full=True, slot=0)], -1, value_label=False)
    args = SimpleNamespace(batch=8, epochs=1, grad_norm=10.0, algorithm="alphazero", az_q_weight=0.,
                           az_outcome_weight=1.)
    model = TwoMoves()
    metrics = training.optimize(model, torch.optim.SGD(model.parameters(), lr=0.5), full + fast + opponent,
                                args, runtime)
    # Only the full-search rows (both prefer move 0) shape the policy.
    assert model.logits[0].item() > 0 > model.logits[1].item()
    # Only the two self-play wins shape the outcome head; the opponent loss is excluded.
    assert model.wdl[0].item() > 0 and model.wdl[2].item() < 0
    assert metrics["policy_label_fraction"] == pytest.approx(2 / 3)
    assert metrics["value_label_fraction"] == pytest.approx(2 / 3)
    assert metrics["policy_loss"] == pytest.approx(np.log(2))
    assert metrics["outcome_loss"] == pytest.approx(np.log(3))
    batch = RolloutBatch.from_samples(full + fast + opponent, "cpu")
    assert batch.no_policy.tolist() == [False, True, False] and batch.no_value.tolist() == [False, False, True]


def test_replay_rounds_persist_prune_and_drop_uncommitted_attempts(tmp_path):
    rounds = {iteration: alphazero_episode_samples([_decision(seed=iteration)], 1) for iteration in range(1, 6)}
    for iteration, samples in rounds.items():
        training.persist_replay(tmp_path, iteration, 2, samples, keep=3)
    names = sorted(path.name for path in tmp_path.iterdir())
    assert names == [f"iteration-{iteration:08d}-shard-00000002.npz" for iteration in (3, 4, 5)]
    replay = deque(maxlen=3)
    # Iteration 5 was written but its checkpoint did not commit, so training resumes at 5.
    assert training.restore_replay(replay, tmp_path, 5, 2) == 2
    assert len(replay) == 2
    assert not (tmp_path / "iteration-00000005-shard-00000002.npz").exists()
    other = deque(maxlen=3)
    assert training.restore_replay(other, tmp_path, 5, 1) == 0


def test_shorter_statistics_from_older_actors_are_padded(tmp_path):
    external = alphazero_episode_samples([_decision(seed=51)], 1)
    counts = dict.fromkeys(training.STATS, 0.)
    counts.update(learner_decisions=1., red_wins=1., self_play_games=1., resigned_games=1.)
    older = list(counts.values())[:training.MIN_SHARD_STATS]
    assert publish_shard(tmp_path, 7, 10000, external, {}, older)
    assert publish_shard(tmp_path, 7, 10001, external, {}, list(counts.values()))
    runtime = training.Runtime(torch.device("cpu"), 0, 1, False)
    local, stats = [], [0.] * len(training.STATS)
    training.include_actor_shards(tmp_path, 7, local, {}, stats, runtime)
    by_name = dict(zip(training.STATS, stats, strict=True))
    assert len(local) == 2 and by_name["red_wins"] == 2 and by_name["resigned_games"] == 1
    assert publish_shard(tmp_path, 8, 10000, external, {}, older[:-1])
    with pytest.raises(ValueError, match="incompatible"):
        training.include_actor_shards(tmp_path, 8, [], {}, [0.] * len(training.STATS), runtime)


def test_self_play_resigns_with_checks_and_cap_randomized_rounds_resume_their_replay(tmp_path):
    base = ["--out", str(tmp_path), "--smoke-model", "--algorithm", "alphazero", "--az-root-selection", "gumbel",
            "--az-gumbel-candidates", "4", "--az-simulations", "8", "--games-per-rank", "6", "--batch", "32",
            "--epochs", "1", "--seed", "11", "--snapshot-every", "1", "--recent-fraction", "0.2",
            "--older-fraction", "0", "--search-fraction", "0", "--az-full-search-fraction", "0.5",
            "--az-fast-simulations", "4", "--az-fast-candidates", "2", "--az-self-play-values",
            "--az-resign-threshold", "-0.001", "--az-resign-plies", "1", "--az-resign-check-fraction", "0.5",
            "--az-replay-iterations", "3", "--az-replay-persist"]
    training.main([*base, "--iterations", "2"])
    training.main([*base, "--resume", "--iterations", "3"])
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["iteration"] for row in rows] == [1, 2, 3]
    for row in rows:
        az = row["alphazero"]
        assert 0 < az["full_search_fraction"] < 1
        assert az["resigned_games"] + az["resign_check_games"] >= 0
        assert 0 < row["policy_label_fraction"] <= 1 and 0 < row["value_label_fraction"] <= 1
    assert sum(row["alphazero"]["resigned_games"] for row in rows) > 0
    assert rows[2]["replay_restored_samples"] > 0 and rows[2]["replay_samples"] > 0
    assert rows[1]["replay_window_iterations"] == 2
    assert sorted(path.name for path in (tmp_path / "replay" / "rank-000").iterdir()) == [
        f"iteration-{iteration:08d}-shard-00000000.npz" for iteration in (2, 3)]
