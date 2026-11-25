"""Read-only health check for a local torchrun Jieqi training directory."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import time


TAIL_BYTES = 512 * 1024
MIN_GRACE_SECONDS = 600
CRASH_LINE = re.compile(
    r"(?:^|\s)(?:RuntimeError|ValueError|MemoryError|OutOfMemoryError|ChildFailedError|"
    r"FileNotFoundError|AssertionError|ModuleNotFoundError|OSError):"
    r"|non[- ]finite (?:PPO|gradients|loss)|\bout of memory\b|\b(?:SIGKILL|SIGSEGV)\b",
    re.IGNORECASE,
)
METRICS = (
    "games", "red_wins", "draws", "black_wins", "mean_game_plies", "league_score", "search_opponent_score",
    "iteration_seconds", "sampling_seconds", "optimizer_seconds", "checkpoint_seconds",
    "plies_per_second", "learner_decisions_per_second", "sampling_plies_per_second",
    "sampling_learner_decisions_per_second", "rollout_phase_mean_seconds",
    "optimizer_steps", "optimizer_samples", "optimizer_sample_fraction", "policy_loss", "value_loss", "outcome_loss",
    "entropy", "kl", "clip_fraction", "grad_norm", "grad_norm_max", "grad_clipped_fraction", "value_explained_variance",
    "shaping", "draw_margin", "draw_reward", "accelerator_peak_allocated_mib_by_rank",
    "accelerator_peak_reserved_mib_by_rank", "collection_settings", "optimizer_settings",
    "policy_diagnostics", "rules_wdl_diagnostics", "game_diagnostics",
)


def launch_record(path):
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        record = {"pid": raw} if type(raw) is int else raw
        if not isinstance(record, dict) or type(record.get("pid")) is not int or record["pid"] < 1:
            return {}, "invalid_pid_file"
        for name, minimum in (("target_iterations", 1), ("console_offset", 0)):
            if name in record and (type(record[name]) is not int or record[name] < minimum):
                return {}, "invalid_pid_file"
        return record, None
    except FileNotFoundError:
        return {}, "missing_pid_file"
    except (OSError, ValueError):
        return {}, "invalid_pid_file"


def argument(args, name):
    for index in range(len(args) - 1, -1, -1):
        token = args[index]
        if token.startswith(name + "="):
            return token.partition("=")[2]
        if token == name and index + 1 < len(args):
            return args[index + 1]
    return None


def launcher_process(pid, run_dir, proc, *, clock_ticks=None):
    """Verify identity before trusting a process found under the recorded PID."""
    entry = proc / str(pid)
    try:
        fields = (entry / "stat").read_text(encoding="utf-8").rsplit(") ", 1)[1].split()
        if fields[0] in {"Z", "X", "x"}:
            return "zombie", None, None
        args = [os.fsdecode(arg) for arg in (entry / "cmdline").read_bytes().split(b"\0") if arg]
        output = argument(args, "--out")
        if not output or not any(first == "-m" and second == "jieqi_rl.train" for first, second in zip(args, args[1:])):
            return "identity_mismatch", None, None
        output = Path(output)
        if not output.is_absolute():
            output = (entry / "cwd").resolve(strict=True) / output
        if output.resolve() != run_dir:
            return "identity_mismatch", None, None
    except FileNotFoundError:
        return ("exited" if proc.is_dir() else "unverified"), None, None
    except (IndexError, OSError, ValueError):
        return "unverified", None, None

    started = None
    try:
        boot = next(float(line.split()[1]) for line in (proc / "stat").read_text().splitlines()
                    if line.startswith("btime "))
        started = boot + int(fields[19]) / (clock_ticks or os.sysconf("SC_CLK_TCK"))
    except (AttributeError, IndexError, OSError, StopIteration, ValueError):
        pass  # Identity is independent from availability of the kernel clock metadata.
    target = argument(args, "--iterations")
    return "running", started, int(target) if target and target.isascii() and target.isdecimal() and int(target) > 0 else None


def read_tail(path):
    try:
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            offset = max(0, info.st_size - TAIL_BYTES)
            stream.seek(offset)
            return stream.read(info.st_size - offset), offset, info.st_mtime
    except FileNotFoundError:
        return b"", 0, None


def read_metrics(path):
    data, offset, modified = read_tail(path)
    # Both the first chunk line and last line may be partial JSON.
    lines = data.split(b"\n")[(1 if offset else 0):-1]
    rows = []
    malformed_after_latest = False
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or type(row.get("iteration")) is not int or row["iteration"] < 1:
                raise ValueError("missing iteration")
        except (ValueError, UnicodeError):
            malformed_after_latest = True
        else:
            rows.append(row)
            malformed_after_latest = False
    return rows, modified, malformed_after_latest


def console_crash(path, launch_offset, current_iteration):
    data, offset, _ = read_tail(path)
    if launch_offset is not None:
        data = data[max(launch_offset - offset, 0):]
    lines = data.decode("utf-8", errors="replace").splitlines()
    if launch_offset is None:
        # Old stderr can still be present after a resume. Only trust text following
        # a progress record already identified as belonging to this launcher.
        marker = re.compile(rf'^\s*\{{"iteration":\s*{current_iteration}(?:,|\}})') if current_iteration else None
        marks = [i for i, line in enumerate(lines) if marker and marker.match(line)]
        if not marks:
            return None
        lines = lines[marks[-1] + 1:]
    return next((line.strip()[:200] for line in reversed(lines) if CRASH_LINE.search(line)), None)


def nonfinite(value):
    if isinstance(value, dict):
        return any(nonfinite(item) for item in value.values())
    if isinstance(value, list):
        return any(nonfinite(item) for item in value)
    return type(value) is float and not math.isfinite(value)


def json_safe(value):
    if isinstance(value, dict):
        return {name: json_safe(item) for name, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return None if type(value) is float and not math.isfinite(value) else value


def finite_values(rows, name):
    return [value for row in rows if type(value := row.get(name)) in (float, int) and math.isfinite(value)]


def stage(row):
    return (
        row.get("collection_settings"), row.get("optimizer_settings"), row.get("reward_settings"),
        bool(row.get("historical_opponent_games")), bool(row.get("search_opponent_games")),
        bool(row.get("shaping")), bool(row.get("draw_margin")), row.get("draw_reward"),
    )


def trend_warnings(rows):
    if len(rows) < 3:
        return []
    recent = rows[-3:]
    if not all(stage(row) == stage(rows[-1]) for row in recent):
        return []
    prior = []
    for row in reversed(rows[:-3]):
        if stage(row) != stage(rows[-1]) or len(prior) >= 10:
            break
        prior.append(row)

    warnings = []
    baseline = finite_values(prior, "plies_per_second")
    rates = finite_values(recent, "plies_per_second")
    if len(baseline) >= 3 and len(rates) == 3 and max(rates) < 0.55 * statistics.median(baseline):
        warnings.append("sustained_throughput_drop")

    policies = [row.get("policy_diagnostics", {}) for row in recent]
    policies = [item.get("all", item) for item in policies]
    if all(
        (item.get("policy_choice_positions") or 0) >= 128
        and (item.get("policy_top_probability") or 0) >= 0.95
        and item.get("policy_normalized_entropy") is not None
        and item["policy_normalized_entropy"] <= 0.10
        for item in policies
    ):
        warnings.append("sustained_low_policy_entropy")

    wdls = [row.get("rules_wdl_diagnostics", {}) for row in recent]
    if all(
        (item.get("true_wdl_confident_count") or 0) >= 128
        and (item.get("true_wdl_confident_wrong_rate") or 0) >= 0.35
        and (item.get("true_wdl_ece") or 0) >= 0.20
        for item in wdls
    ):
        warnings.append("sustained_wdl_overconfidence")

    coverage = finite_values(recent, "optimizer_sample_fraction")
    target_kl = recent[-1].get("optimizer_settings", {}).get("target_kl", 0)
    if len(coverage) == 3 and max(coverage) <= 0.25 and all(
        (row.get("clip_fraction") or 0) >= 0.40 or (target_kl > 0 and (row.get("kl") or 0) >= target_kl)
        for row in recent
    ):
        warnings.append("sustained_low_optimizer_coverage")
    return warnings


def monitor(run_dir, *, pid_file="launcher.pid", metrics_file="metrics.jsonl", console_file="console.log",
            expected_iterations=None, proc=Path("/proc"), now=None, clock_ticks=None):
    run_dir = run_dir.resolve()
    now = time.time() if now is None else now
    record, pid_error = launch_record(run_dir / pid_file)
    pid = record.get("pid")
    state, started, target = (
        launcher_process(pid, run_dir, proc, clock_ticks=clock_ticks) if pid else ("unverified", None, None)
    )
    target = expected_iterations or record.get("target_iterations") or target
    rows, metrics_modified, malformed = read_metrics(run_dir / metrics_file)
    latest = rows[-1] if rows else {}
    iteration = latest.get("iteration", 0)
    checkpoint = run_dir / "last.pt"
    try:
        checkpoint_modified = checkpoint.stat().st_mtime
    except FileNotFoundError:
        checkpoint_modified = None
    age = None if metrics_modified is None else max(0, now - metrics_modified)
    if pid and started is None:
        started = (run_dir / pid_file).stat().st_mtime
    current_metrics = (
        bool(rows) and started is not None and metrics_modified is not None and metrics_modified >= started
    )
    durations = finite_values(rows[-5:], "iteration_seconds")
    grace = max(MIN_GRACE_SECONDS, 3 * statistics.median(durations)) if durations else MIN_GRACE_SECONDS
    last_progress = metrics_modified if current_metrics else started
    stale = last_progress is not None and now - last_progress > grace
    crash = console_crash(run_dir / console_file, record.get("console_offset"), iteration if current_metrics else None)
    warnings = []
    if current_metrics and nonfinite(latest):
        warnings.append("nonfinite_metrics")
    if malformed and current_metrics:
        warnings.append("malformed_metrics_after_latest_record")
    if crash:
        warnings.append("console_failure")
    if pid_error:
        warnings.append(pid_error)
    if state in {"exited", "zombie", "identity_mismatch"}:
        if target is not None and iteration >= target and not warnings:
            health = "completed"
        else:
            warnings.append("launcher_" + state)
            health = "crashed"
    elif state != "running":
        health = "unverified"
    elif stale:
        warnings.append("no_recent_committed_iteration")
        health = "stalled"
    elif warnings:
        health = "warning"
    elif not current_metrics:
        health = "starting"
    else:
        warnings.extend(trend_warnings(rows))
        health = "warning" if warnings else "healthy"
    result = {
        "health": health,
        "run_dir": str(run_dir),
        "launcher_pid": pid,
        "launcher_state": state,
        "target_iterations": target,
        "latest_iteration": iteration if rows else None,
        "metrics_age_seconds": round(age) if age is not None else None,
        "checkpoint_age_seconds": round(max(0, now - checkpoint_modified)) if checkpoint_modified is not None else None,
        "stale_threshold_seconds": round(grace),
        "warnings": warnings,
        "metrics": {name: latest[name] for name in METRICS if name in latest},
    }
    if crash:
        result["console_failure"] = crash
    return json_safe(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--pid-file", default="launcher.pid", help="relative to run directory")
    parser.add_argument("--metrics-file", default="metrics.jsonl", help="relative to run directory")
    parser.add_argument("--console-file", default="console.log", help="relative to run directory")
    parser.add_argument("--expected-iterations", type=int, help="target when the recorded process has already exited")
    args = parser.parse_args()
    if args.expected_iterations is not None and args.expected_iterations < 1:
        parser.error("--expected-iterations must be positive")
    if not args.run_dir.is_dir():
        parser.error("run directory does not exist")
    print(json.dumps(monitor(**vars(args)), separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
