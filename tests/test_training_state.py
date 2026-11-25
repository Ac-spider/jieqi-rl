import json
import math

import pytest
import torch

import jieqi_rl.train as training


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
    training.main([*args, "--iterations", "3", "--resume"])
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    logged = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert printed == logged
    assert [entry["iteration"] for entry in logged] == [1, 2, 3]
    assert [entry["shaping"] for entry in logged] == pytest.approx([0.5, 0.25, 0.0])
    assert [entry["draw_margin"] for entry in logged] == pytest.approx([1.0, 0.5, 0.0])
    for entry in logged:
        assert (entry["mean_draw_lead"] is None) == (entry["draws"] == 0)
        assert entry["games"] == 3 == entry["red_wins"] + entry["draws"] + entry["black_wins"]
        assert entry["games"] == (
            entry["self_play_games"] + entry["historical_opponent_games"] + entry["search_opponent_games"]
        )
        assert entry["learner_decisions"] >= entry["plies"] / 2 - entry["games"]
        assert entry["optimizer_steps"] >= 1
        for name in ("policy_loss", "value_loss", "entropy", "kl", "clip_fraction", "grad_norm", "mean_game_plies"):
            assert math.isfinite(entry[name])
    assert logged[0]["self_play_games"] == 3  # No snapshot exists before the first one is saved.
    assert sum(entry["historical_opponent_games"] + entry["search_opponent_games"] for entry in logged[1:]) > 0
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    assert saved["iteration"] == 3
    assert [entry["iteration"] for entry in saved["league"]] == [1, 2, 3]
