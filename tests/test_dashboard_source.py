"""Tests for dashboard refresh, report scoping, and the Ascend device-table parser."""

import json
import shlex
import subprocess
import sys

import pytest

from scripts import dashboard_source as source


def report(score=0.5):
    return {
        "players": {"a": "sample:model.pt", "b": "uci:example.json"},
        "settings": {"pairs": 4, "device": "cuda"},
        "summary": {"wdl_a": {"wins": 2, "draws": 4, "losses": 2}, "score_a_complete_pairs": score},
        "games": [{"deal": 19578, "moves": [895]}],
    }


def test_local_history_discards_partial_records_and_deduplicates(tmp_path):
    runs = tmp_path / "runs" / "main"
    runs.mkdir(parents=True)
    (runs / "metrics.jsonl").write_text(
        '{"iteration":1,"plies_per_second":5}\n'
        '{"iteration":2,"plies_per_second":1}\n'
        '{"iteration":2,"plies_per_second":7}\n'
        '{"iteration":3,"rules_wdl_diagnostics":{"true_wdl_brier":NaN}}\n'
        '{"iteration":4', encoding="utf-8",
    )
    payload = source.load_local(runs, repo_root=tmp_path, history_limit=2, expected_iterations=9)
    assert payload["health"]["latest_iteration"] == 3
    assert payload["health"]["target_iterations"] == 9
    assert payload["history"] == [
        {"iteration": 2, "plies_per_second": 7},
        {"iteration": 3, "rules_wdl_diagnostics": {"true_wdl_brier": None}},
    ]
    assert payload["evaluations"] == []
    assert payload["devices"] == []
    assert payload["device_sampled_at"] is None


def test_evaluations_are_scoped_to_selected_directories_and_skip_replays(tmp_path):
    selected = tmp_path / "runs" / "selected"
    selected.mkdir(parents=True)
    other = tmp_path / "runs" / "not-selected"
    other.mkdir()
    (other / "unrelated.json").write_text(json.dumps(report()), encoding="utf-8")
    (selected / "actual.json").write_text(json.dumps(report()), encoding="utf-8")
    (selected / "config.json").write_text('{"summary": {}}', encoding="utf-8")
    (selected / "in-progress.json").write_text('{"summary": ', encoding="utf-8")

    values = source.read_evaluations(tmp_path, (selected, selected / "actual.json"))
    assert len(values) == 1
    entry = values[0]
    assert entry["path"] == "runs/selected/actual.json"
    assert entry["summary"]["wdl_a"] == {"wins": 2, "draws": 4, "losses": 2}
    assert entry["players"]["b"] == "uci:example.json"
    assert "games" not in entry
    with pytest.raises(ValueError, match="specific report"):
        source.read_evaluations(tmp_path, (tmp_path / "runs",))
    with pytest.raises(ValueError, match="under the repository"):
        source.read_evaluations(tmp_path, (tmp_path,))


def test_evaluations_recover_legacy_lengths_and_keep_report_checkpoint_identity(tmp_path):
    selected = tmp_path / "runs" / "public"
    selected.mkdir(parents=True)
    legacy = report()
    legacy["summary"]["wdl_a"] = {"wins": 1, "draws": 1, "losses": 0}
    legacy["games"] = [
        {"score": 1.0, "moves": [2, 3]},
        {"score": 0.5, "moves": [3, 4, 8, 1]},
        {"score": None, "moves": [2]},
    ]
    (selected / "legacy.json").write_text(json.dumps(legacy), encoding="utf-8")
    newer = report()
    newer["settings"]["checkpoint_iteration"] = 20
    newer["summary"]["game_diagnostics"] = {"mean_game_plies": 42, "draw_at_no_capture_limit": 3}
    (selected / "newer.json").write_text(json.dumps(newer), encoding="utf-8")

    entries = {entry["path"].split("/")[-1]: entry for entry in source.read_evaluations(tmp_path, [selected])}
    old = entries["legacy.json"]
    assert old["checkpoint_iteration"] is None
    assert old["summary"]["game_diagnostics"]["mean_game_plies"] == 3
    assert old["summary"]["game_diagnostics"]["game_plies_histogram"] == [[2, 1], [4, 1]]
    assert old["summary"]["game_diagnostics"]["draw_at_no_capture_limit"] is None
    assert "games" not in old
    assert entries["newer.json"]["checkpoint_iteration"] == 20
    assert entries["newer.json"]["summary"]["game_diagnostics"] == newer["summary"]["game_diagnostics"]


NPU_INFO = """
+------------------------------------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+================================================================================================+
| 0     910B3               | OK            | 104.9       50                0    / 0             |
| 0                         | 0000:C1:00.0  | 5           0    / 0          31043/ 65536         |
+------------------------------------------------------------------------------------------------+
| 1     910B3               | Warning       | 222.6       71                0    / 0             |
| 0                         | 0000:01:00.0  | 92          0    / 0          50171 / 65536        |
+------------------------------------------------------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
| 0       0                 | 10221         | python                   | 12000                   |
+------------------------------------------------------------------------------------------------+
"""


def test_npu_summary_fields_associate_with_physical_card():
    assert source._parse_devices(NPU_INFO) == [
        {
            "index": 0, "name": "910B3", "health": "OK", "power_w": 104.9, "temperature_c": 50.0,
            "utilization_percent": 5, "hbm_used_mib": 31043, "hbm_total_mib": 65536,
        },
        {
            "index": 1, "name": "910B3", "health": "Warning", "power_w": 222.6, "temperature_c": 71.0,
            "utilization_percent": 92, "hbm_used_mib": 50171, "hbm_total_mib": 65536,
        },
    ]


def test_no_device_sample_when_npu_smi_times_out(monkeypatch):
    def timeout(*args, **kwargs):
        assert kwargs["timeout"] == 3
        raise subprocess.TimeoutExpired("npu-smi", 3)

    monkeypatch.setattr(source.subprocess, "run", timeout)
    assert source._read_devices() == ([], None)


def test_remote_refresh_is_single_ssh_with_quoted_arguments_and_stdin_code(tmp_path, monkeypatch):
    calls = []
    prefix = ["wsl", "-d", "Ubuntu", "--", "./gpu-host.sh"]
    remote_root = "/srv/chess project"
    remote_run = "runs/challenger'; touch bad"

    def invoke(args, **kwargs):
        calls.append((args, kwargs))
        data = {"health": {"latest_iteration": 3}, "history": [{"iteration": 3}],
                "devices": [{"index": 2}], "device_sampled_at": 155}
        return subprocess.CompletedProcess(args, 0, stdout="login banner\n" + source._encode_remote_payload(data) + "\n", stderr="")

    monkeypatch.setattr(source.subprocess, "run", invoke)
    local_reports = tmp_path / "runs" / "public"
    local_reports.mkdir(parents=True)
    (local_reports / "external.json").write_text(json.dumps(report()), encoding="utf-8")
    data = source.load_remote(prefix, remote_root, remote_run, repo_root=tmp_path,
                              evaluation_roots=(local_reports,), history_limit=12, expected_iterations=100)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[:-1] == prefix
    assert shlex.split(args[-1]) == ["cd", "--", remote_root, "&&", "python3", "-B", "-", remote_run, "12", "100"]
    assert kwargs["check"] and kwargs["timeout"] == 20
    assert not kwargs.get("shell")
    assert "npu-smi" in kwargs["input"]
    assert data["history"] == [{"iteration": 3}]
    assert data["evaluations"][0]["path"] == "runs/public/external.json"


def test_remote_stdin_program_executes_without_deployed_dashboard(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "monitor_training.py").write_text(
        'def monitor(path, **kwargs): return {"latest_iteration": 7}\n'
        'def json_safe(value): return value\n', encoding="utf-8",
    )
    runs = tmp_path / "runs" / "live"
    runs.mkdir(parents=True)
    (runs / "metrics.jsonl").write_text(
        '{"iteration":6}\n{"iteration":7}\n{"iteration":8}\n', encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-B", "-", str(runs), "1", "100"], cwd=tmp_path,
        check=True, input=source._remote_program(), capture_output=True, text=True,
    )
    data = source._decode_remote_payload(result.stdout)
    assert data["history"] == [{"iteration": 7}]
    assert data["health"] == {"latest_iteration": 7}
    assert sorted(path.name for path in scripts.iterdir()) == ["monitor_training.py"]


@pytest.mark.parametrize("block_bytes", [1, 2, 6, 17, 85, 1024])
def test_history_reverse_reader_preserves_rows_across_split_boundaries(tmp_path, block_bytes):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(
        b'{"iteration":1}\n{"iteration":2}\n{"iteration":3}\n'
        b'invalid\n{"iteration":2,"revised":true}\n{"iteration":4}\n{"iteration":5}'
    )
    # Iteration five is a partial write until its terminating newline arrives.
    expected = [{"iteration": 2, "revised": True}, {"iteration": 3}, {"iteration": 4}]
    assert source._read_history(path, 3, committed=4, block_bytes=block_bytes) == expected
    assert source._read_history(path, 3, committed=None, block_bytes=block_bytes) == expected


def test_dashboard_history_limit_is_rows_not_monitor_tail_bytes(tmp_path):
    runs = tmp_path / "runs" / "large"
    runs.mkdir(parents=True)
    path = runs / "metrics.jsonl"
    telemetry = {
        "policy_diagnostics": {"all": {"policy_normalized_entropy": 0.81}},
        "rules_wdl_diagnostics": {"true_wdl_brier": 0.34},
        "game_diagnostics": {"durations": list(range(200))},
    }
    with path.open("w", encoding="utf-8") as stream:
        for index in range(1, 1101):
            stream.write(json.dumps({"iteration": index, **telemetry}) + "\n")
        stream.write('{"iteration":1101')
    assert path.stat().st_size > 512 * 1024
    monitor_api = source._monitor_api(source._REPO_ROOT)
    health_rows, _, _ = monitor_api["read_metrics"](path)
    assert len(health_rows) < 1000  # The monitoring window is deliberately unchanged.
    payload = source.load_local(runs, repo_root=tmp_path, history_limit=1000)
    assert [row["iteration"] for row in payload["history"]] == list(range(101, 1101))
    assert payload["history"][0]["game_diagnostics"] == telemetry["game_diagnostics"]
    assert payload["history"] == source._decode_remote_payload(source._encode_remote_payload(payload))["history"]


def test_remote_bad_or_truncated_frames_raise_source_error():
    for malformed in ("banner only\n", "H4sI", ""):
        with pytest.raises(source.DashboardSourceError, match="invalid payload"):
            source._decode_remote_payload(malformed)
