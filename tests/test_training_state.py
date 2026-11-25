from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

import jieqi_rl.train as training


def test_parallel_referee_phase_joins_other_workers_before_propagating_a_failure():
    failed = Event()
    peer_finished = Event()

    def step(index):
        if index == 0:
            failed.set()
            raise ValueError("referee rejected move")
        assert failed.wait(timeout=1)
        peer_finished.set()

    with ThreadPoolExecutor(2) as executor:
        with pytest.raises(ValueError, match="referee rejected move"):
            training.parallel_phase(executor, step, [0, 1])
        assert peer_finished.is_set()


def test_resume_after_first_snapshot_was_written_but_iteration_was_not_committed(tmp_path, monkeypatch):
    class Interrupted(Exception):
        pass

    write = training.atomic_save

    def write_then_interrupt(payload, path):
        write(payload, path)
        if path.name == "snapshot-000001.pt":
            raise Interrupted

    monkeypatch.setattr(training, "collect", lambda *args: ([], {}, [1, 1, 0, 1, 0, 0]))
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
