import json
import os
import shlex
import subprocess
import sys

import pytest

from scripts import dashboard_inspire as source


def capacity_state(tmp_path):
    path = tmp_path / "tactical-capacity-state.json"
    path.write_text(json.dumps({
        "active": {"name": "jieqi-running", "project": "project", "tier": "paid", "nodes": 2},
        "identity": {"account": "test", "notebook": "cpu", "run_dir": "/inspire/path with spaces/run",
                     "target_iteration": 1500},
    }), encoding="utf-8")
    return path


def test_inspire_load_uses_exact_active_job_and_full_notebook_history(tmp_path, monkeypatch):
    state = capacity_state(tmp_path)
    watch = tmp_path / "tactical-actor-watch.log"
    watch.write_text(
        '{"held_gpus":7,"running_gpus":4,"max_gpus":64,"learner_phase":"RUNNING","learner_running":true}\n'
        '{"held_gpus":9,', encoding="utf-8",
    )
    local_run = tmp_path / "run"
    local_run.mkdir()
    with (local_run / "metrics.jsonl").open("w", encoding="utf-8") as stream:
        for step in range(1, 1020):
            stream.write(json.dumps({"iteration": step, "iteration_seconds": 20,
                                     "accelerator_peak_allocated_mib_by_rank": [758, 988]}) + "\n")
        stream.write('{"iteration": 1020')
    (local_run / "last.pt").touch()

    def execute(command, timeout):
        assert timeout == 35
        if "job" in command:
            assert command == ["inspire", "--account", "test", "--json", "job", "status", "--workspace",
                               source.WORKSPACE, "jieqi-running"]
            return json.dumps({"success": True, "data": {
                "name": "jieqi-running", "project": "project", "status": "RUNNING", "resource": {"nodes": 2, "gpu": 8},
            }})
        assert command[:10] == ["inspire", "--account", "test", "notebook", "exec", "cpu", "--workspace",
                                source._CPU_WORKSPACE, "--timeout", "30"]
        binary, disable_bytecode, flag, program, target, limit = shlex.split(command[10])
        assert (binary, disable_bytecode, flag, target, limit) == (
            "python", "-B", "-c", "/inspire/path with spaces/run", "1000",
        )
        # Run the actual notebook program locally against complete and truncated records.
        result = subprocess.run([sys.executable, "-B", "-c", program, str(local_run), limit],
                                capture_output=True, encoding="utf-8", check=True)
        return "bridge untrusted diagnostic\n" + result.stdout + "untrusted trailing output\n"

    monkeypatch.setattr(source, "_command", execute)
    payload = source.load_inspire(state, repo_root=tmp_path, history_limit=1000)
    assert [row["iteration"] for row in payload["history"]] == list(range(20, 1020))
    assert payload["health"]["health"] == "healthy"
    assert payload["health"]["latest_iteration"] == 1019
    assert payload["health"]["target_iterations"] == 1500
    assert payload["actor_pool"]["running_gpus"] == 4
    assert payload["inspire_job"]["gpus"] == 16
    assert payload["devices"] == []
    assert payload["history"][-1]["accelerator_peak_allocated_mib_by_rank"] == [758, 988]


def test_job_identity_failure_keeps_metrics_but_does_not_claim_liveness(tmp_path, monkeypatch):
    state = capacity_state(tmp_path)

    def execute(command, timeout):
        if "job" in command:
            return json.dumps({"success": True, "data": {"name": "wrong", "project": "project", "status": "RUNNING"}})
        return source._MARKER + source._encode_remote_payload({"history": [{"iteration": 3}]})

    monkeypatch.setattr(source, "_command", execute)
    payload = source.load_inspire(state, repo_root=tmp_path, expected_iterations=9)
    assert payload["health"]["health"] == "unverified"
    assert payload["health"]["latest_iteration"] == 3
    assert payload["health"]["target_iterations"] == 9
    assert payload["inspire_job"]["sampled_at"] is None
    assert payload["actor_pool"] is None


def test_remote_frames_are_unique_and_bridge_diagnostics_stay_private():
    def execute(command, timeout):
        return "private bridge diagnostic\n" + 2 * (source._MARKER + "invalid\n")

    with pytest.raises(source.DashboardSourceError, match="no unique") as error:
        source._read_notebook("test", "cpu", "/inspire/run", 1, 35, execute)
    assert "private bridge" not in str(error.value)


def test_command_does_not_touch_parent_no_proxy_or_show_failed_output(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "prior.example")

    def run(argv, **options):
        assert set(options["env"]["NO_PROXY"].split(",")) == {".sii.edu.cn", "prior.example"}
        raise subprocess.CalledProcessError(1, argv, output="private diagnostic", stderr="private error")

    monkeypatch.setattr(source.subprocess, "run", run)
    with pytest.raises(source.DashboardSourceError) as error:
        source._command(["inspire", "status"], 1)
    assert "private" not in str(error.value)
    assert os.environ["NO_PROXY"] == "prior.example"
