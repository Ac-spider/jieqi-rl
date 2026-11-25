from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path

import pytest


SPEC = spec_from_file_location("monitor_training", Path(__file__).parents[1] / "scripts" / "monitor_training.py")
MONITOR = module_from_spec(SPEC)
SPEC.loader.exec_module(MONITOR)


class Run:
    pid = 42
    started = 10_000

    def __init__(self, base):
        self.root = base / "run"
        self.root.mkdir()
        self.proc = base / "proc"
        self.proc.mkdir()
        (self.proc / "stat").write_text("cpu 0 0 0 0\nbtime 9900\n")
        self.entry = self.proc / str(self.pid)
        self.entry.mkdir()
        self.write("launcher.pid", str(self.pid), self.started)
        self.set_process(state="S")

    def set_process(self, state="S", output=None):
        # /proc stat uses field 22 for starttime in ticks.
        fields = [state] + ["0"] * 18 + ["10000"]
        (self.entry / "stat").write_text(f"{self.pid} (torch)run with spaces) {' '.join(fields)}\n")
        cmd = ["torchrun", "--nproc-per-node=8", "-m", "jieqi_rl.train", "--out",
               str(self.root if output is None else output), "--iterations=100"]
        (self.entry / "cmdline").write_bytes(b"\0".join(os.fsencode(arg) for arg in cmd) + b"\0")

    def write(self, name, data, modified):
        path = self.root / name
        path.write_text(data, encoding="utf-8")
        os.utime(path, (modified, modified))

    def rows(self, rows, modified=10_100, fragment=""):
        self.write("metrics.jsonl", "".join(json.dumps(row) + "\n" for row in rows) + fragment, modified)

    def monitor(self, now=10_120, **kwargs):
        return MONITOR.monitor(self.root, proc=self.proc, now=now, clock_ticks=100, **kwargs)


@pytest.fixture
def run(tmp_path):
    return Run(tmp_path)


def test_running_startup_grace_before_first_progress(run):
    report = run.monitor()
    assert report["health"] == "starting"
    assert report["launcher_state"] == "running"
    assert report["target_iterations"] == 100

    report = run.monitor(now=10_601)
    assert report["health"] == "stalled"
    assert report["warnings"] == ["no_recent_committed_iteration"]


def test_reads_last_complete_metrics_checkpoint_age_and_grace(run):
    rows = [
        {"iteration": 1, "iteration_seconds": 320},
        {
            "iteration": 2, "iteration_seconds": 400, "plies_per_second": 128, "draws": 17,
            "accelerator_peak_allocated_mib_by_rank": [17, 19],
            "rules_wdl_diagnostics": {"true_wdl_brier": 0.42},
        },
    ]
    run.rows(rows, modified=10_700, fragment='{"iteration":3,')
    run.write("last.pt", "opaque checkpoint", 10_695)
    report = run.monitor(now=11_600)
    assert report["health"] == "healthy"
    assert report["latest_iteration"] == 2
    assert report["metrics_age_seconds"] == 900
    assert report["checkpoint_age_seconds"] == 905
    assert report["stale_threshold_seconds"] == 1080
    assert report["metrics"]["plies_per_second"] == 128
    assert report["metrics"]["accelerator_peak_allocated_mib_by_rank"] == [17, 19]
    assert report["metrics"]["rules_wdl_diagnostics"] == {"true_wdl_brier": 0.42}
    assert run.monitor(now=11_781)["health"] == "stalled"


@pytest.mark.parametrize("cause", ["exited", "zombie", "identity_mismatch"])
def test_detects_wrong_or_dead_launcher(run, cause):
    if cause == "exited":
        (run.entry / "stat").unlink()
    elif cause == "zombie":
        run.set_process(state="Z")
    else:
        run.set_process(output=run.root / "wrong-dir")
    report = run.monitor()
    assert report["health"] == "crashed"
    assert report["launcher_state"] == cause
    assert f"launcher_{cause}" in report["warnings"]


def test_expected_target_prevents_completion_false_alarm(run):
    (run.entry / "stat").unlink()
    run.rows([{"iteration": 100}])
    assert run.monitor(expected_iterations=100)["health"] == "completed"


def test_old_console_lines_do_not_mark_new_launch_failed(run):
    run.rows([{"iteration": 1}], modified=9_950)
    run.write("console.log", '{"iteration": 1}\nRuntimeError: old failure\nResuming\n', 10_050)
    report = run.monitor()
    assert report["health"] == "starting"
    assert "console_failure" not in report

    run.rows([{"iteration": 1}, {"iteration": 2}])
    run.write("console.log", '{"iteration": 1}\nRuntimeError: old failure\n{"iteration": 2}\n', 10_110)
    assert run.monitor()["health"] == "healthy"
    run.write("console.log", '{"iteration": 2}\nRuntimeError: Non-finite PPO gradients\n', 10_110)
    report = run.monitor()
    assert report["health"] == "warning"
    assert report["console_failure"] == "RuntimeError: Non-finite PPO gradients"


def test_console_offset_disambiguates_failure_before_first_progress(run):
    old = "RuntimeError: older run\n"
    run.write("launcher.pid", json.dumps({"pid": run.pid, "console_offset": len(old)}), 10_005)
    run.write("console.log", old + "Initializing NPU\n", 10_020)
    assert run.monitor()["health"] == "starting"
    run.write("console.log", old + "RuntimeError: current failure\n", 10_030)
    assert run.monitor()["console_failure"] == "RuntimeError: current failure"


def test_nonfinite_diagnostics_are_flagged_and_safe_to_serialize(run):
    run.rows([{"iteration": 1, "rules_wdl_diagnostics": {"true_wdl_nll": float("nan")}}])
    report = run.monitor()
    assert report["health"] == "warning"
    assert report["warnings"] == ["nonfinite_metrics"]
    assert report["metrics"]["rules_wdl_diagnostics"]["true_wdl_nll"] is None
    json.dumps(report, allow_nan=False)


def test_throughput_drop_requires_same_stage_and_three_points(run):
    baseline = [{"iteration": i, "plies_per_second": 100} for i in range(1, 4)]
    low = [{"iteration": i, "plies_per_second": 40} for i in range(4, 7)]
    run.rows(baseline + low[:2])
    assert run.monitor()["health"] == "healthy"
    run.rows(baseline + [{**row, "search_opponent_games": 3} for row in low])
    assert run.monitor()["health"] == "healthy"
    run.rows(baseline + low)
    assert run.monitor()["warnings"] == ["sustained_throughput_drop"]


def test_policy_and_wdl_warnings_require_repeated_joint_indicators(run):
    diagnostic = {
        "policy_diagnostics": {"all": {
            "policy_choice_positions": 200, "policy_top_probability": 0.98, "policy_normalized_entropy": 0.08,
        }},
        "rules_wdl_diagnostics": {
            "true_wdl_confident_count": 200, "true_wdl_confident_wrong_rate": 0.40, "true_wdl_ece": 0.25,
        },
    }
    rows = [{**diagnostic, "iteration": i} for i in range(1, 4)]
    run.rows(rows[:2])
    assert run.monitor()["health"] == "healthy"
    run.rows(rows)
    assert run.monitor()["warnings"] == ["sustained_low_policy_entropy", "sustained_wdl_overconfidence"]


def test_low_optimizer_coverage_requires_sustained_high_kl_or_clip(run):
    rows = [
        {"iteration": i, "optimizer_sample_fraction": 0.2, "optimizer_settings": {"target_kl": 0.03},
         "kl": 0.032, "clip_fraction": 0.1, "grad_norm_max": 4.5, "grad_clipped_fraction": 0.8}
        for i in range(1, 4)
    ]
    run.rows(rows[:2])
    assert run.monitor()["health"] == "healthy"
    run.rows(rows)
    report = run.monitor()
    assert report["warnings"] == ["sustained_low_optimizer_coverage"]
    assert report["metrics"]["optimizer_sample_fraction"] == 0.2
    assert report["metrics"]["grad_norm_max"] == 4.5
    assert report["metrics"]["grad_clipped_fraction"] == 0.8
    run.rows([{**row, "kl": 0.002} for row in rows])
    assert run.monitor()["health"] == "healthy"
