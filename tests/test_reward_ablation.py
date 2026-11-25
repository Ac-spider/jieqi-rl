import subprocess
import sys
from pathlib import Path

import pytest

from scripts import reward_ablation


def test_arms_select_distinct_rewards_and_reject_unproven_reuse(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(reward_ablation.subprocess, "run", lambda command, **_: calls.append(command))
    monkeypatch.setattr(sys, "argv", ["reward_ablation", "--out", str(tmp_path), "--seeds", "1", "--train-only"])
    reward_ablation.main()

    def option(command, name):
        return command[command.index(name) + 1]

    settings = {
        Path(option(command, "--out")).name: (
            option(command, "--shaping"), option(command, "--draw-margin"), option(command, "--draw-reward"),
        )
        for command in calls
    }
    assert settings == {
        "plain-s1": ("0", "0", "0"),
        "shaped-s1": ("1", "0", "0"),
        "graded-s1": ("0", "1", "0"),
        "both-s1": ("1", "1", "0"),
    }

    sys.argv.extend(["--iterations", "41"])
    with pytest.raises(SystemExit, match="Experiment settings differ"):
        reward_ablation.main()
    (tmp_path / "experiment.json").unlink()
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="no experiment settings"):
        reward_ablation.main()
    assert len(calls) == 4


def test_failed_evaluation_does_not_create_experiment_summary(tmp_path, monkeypatch):
    def run(command, *, stdout, check):
        if "jieqi_rl.evaluation" in command:
            assert check
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(reward_ablation.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["reward_ablation", "--out", str(tmp_path), "--arms", "plain", "--seeds", "1"])
    with pytest.raises(subprocess.CalledProcessError):
        reward_ablation.main()
    assert not (tmp_path / "summary.json").exists()
