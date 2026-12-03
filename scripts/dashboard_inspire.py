"""Read-only dashboard source for an Inspire capacity-managed Jieqi run."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import statistics
import subprocess
import time

from .dashboard_source import (
    DashboardSourceError, _decode_remote_payload, _encode_remote_payload, _read_history, _validate_options,
    read_evaluations,
)
from .inspire_jieqi_capacity import run_notebook_exec, scoped_cli_environment
from .inspire_jieqi_queue import WORKSPACE
from .monitor_training import MIN_GRACE_SECONDS, finite_values, json_safe, nonfinite, trend_warnings


_REPO_ROOT = Path(__file__).resolve().parents[1]
_MARKER = "JIEQI_DASHBOARD_PAYLOAD "
_CPU_WORKSPACE = "CPU资源空间"


def _controller_state(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        active, identity = data["active"], data["identity"]
        name = active["name"]
        remote_run = active.get("run_dir", identity.get("run_dir"))
        account, notebook = identity["account"], identity["notebook"]
        if (not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name)
                or not isinstance(remote_run, str) or not remote_run.startswith("/inspire/")
                or ".." in PurePosixPath(remote_run).parts
                or any(not isinstance(value, str) or not value or value.startswith("-") for value in (account, notebook))):
            raise ValueError("invalid source identity")
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        raise DashboardSourceError("could not read the Inspire dashboard capacity state") from None
    return active, identity, account, notebook, remote_run


def _notebook_data(run_dir: Path, history_limit: int) -> dict:
    if not run_dir.is_dir():
        raise FileNotFoundError("training directory does not exist")

    def modified(path):
        try:
            return path.stat().st_mtime
        except FileNotFoundError:
            return None

    metrics = run_dir / "metrics.jsonl"
    # The trainer appends each metrics row after committing its checkpoint.
    history = _read_history(metrics, history_limit, None)
    return {
        "history": json_safe(history), "nonfinite_latest": bool(history and nonfinite(history[-1])),
        "metrics_modified": modified(metrics), "checkpoint_modified": modified(run_dir / "last.pt"),
    }


def _remote_program():
    header = "import base64, gzip, json, math, sys\nfrom pathlib import Path\n"
    functions = "\n".join(inspect.getsource(function) for function in (
        _read_history, nonfinite, json_safe, _notebook_data, _encode_remote_payload,
    ))
    return header + functions + f"\nprint({_MARKER!r} + _encode_remote_payload(_notebook_data(Path(sys.argv[1]), int(sys.argv[2]))), flush=True)\n"


def _command(argv, timeout):
    try:
        run = run_notebook_exec if argv[3:5] == ["notebook", "exec"] else subprocess.run
        result = run(argv, capture_output=True, encoding="utf-8", errors="replace", check=True,
                     timeout=timeout, env=scoped_cli_environment())
    except (OSError, subprocess.SubprocessError):
        # The notebook bridge may print connection secrets. Never expose raw stdout/stderr.
        raise DashboardSourceError("Inspire dashboard read command failed") from None
    return result.stdout


def _read_job(account, active, timeout, command):
    output = command(
        ["inspire", "--account", account, "--json", "job", "status", "--workspace", WORKSPACE, active["name"]],
        timeout,
    )
    try:
        payload = json.loads(output)
        job = payload["data"]
        status = job["status"]
        if (payload.get("success") is not True or job.get("name") != active["name"]
                or (active.get("project") is not None and job.get("project") != active["project"])
                or not isinstance(status, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", status)):
            raise ValueError("unexpected job identity")
        resource = job.get("resource") or {}
        nodes, per_node = resource.get("nodes"), resource.get("gpu")
    except (ValueError, LookupError, TypeError, AttributeError):
        raise DashboardSourceError("Inspire job status did not match the configured job") from None
    nodes = nodes if type(nodes) is int and nodes > 0 else None
    gpus = nodes * per_node if nodes is not None and type(per_node) is int and per_node > 0 else None
    return {
        "name": active["name"], "status": status, "project": job.get("project"), "tier": active.get("tier"),
        "nodes": nodes, "gpus": gpus, "sampled_at": time.time(),
    }


def _read_notebook(account, notebook, run, history_limit, timeout, command):
    remote = shlex.join(("python", "-B", "-c", _remote_program(), run, str(history_limit)))
    output = command([
        "inspire", "--account", account, "notebook", "exec", notebook,
        "--workspace", _CPU_WORKSPACE, "--timeout", str(max(1, int(timeout) - 5)), remote,
    ], timeout)
    lines = [line[len(_MARKER):] for line in output.splitlines() if line.startswith(_MARKER)]
    if len(lines) != 1:
        raise DashboardSourceError("Inspire notebook returned no unique dashboard payload")
    payload = _decode_remote_payload(lines[0])
    if (not isinstance(payload, dict) or not isinstance(payload.get("history"), list)
            or any(not isinstance(row, dict) for row in payload["history"])):
        raise DashboardSourceError("Inspire notebook returned an unexpected dashboard payload")
    return payload


def _actor_stats(state_path: Path, watch_path: Path | None):
    path = watch_path or state_path.with_name(state_path.name.removesuffix("capacity-state.json") + "actor-watch.log")
    try:
        with path.open("rb") as stream:
            total = stream.seek(0, 2)
            offset = max(total - 64 * 1024, 0)
            stream.seek(offset)
            lines = stream.read().split(b"\n")[(1 if offset else 0):-1]
        modified = path.stat().st_mtime
    except OSError:
        return None
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except (UnicodeError, ValueError):
            continue
        if not isinstance(row, dict):
            continue
        fields = ("held_gpus", "running_gpus", "max_gpus")
        if not all(type(row.get(key)) is int and row[key] >= 0 for key in fields):
            continue
        phase = row.get("learner_phase")
        return {
            **{key: row[key] for key in fields},
            "learner_phase": phase if isinstance(phase, str) and re.fullmatch(r"[A-Z][A-Z0-9_]*", phase) else None,
            "learner_running": row.get("learner_running") is True, "draining": row.get("draining") is True,
            "halted": bool(row.get("halted")), "sampled_at": modified,
        }
    return None


def _health(metrics, job, run, target):
    history = metrics["history"]
    latest = history[-1] if history else {}
    iteration = latest.get("iteration")
    now = time.time()

    def age(key):
        modified = metrics.get(key)
        return round(max(0, now - modified)) if type(modified) in (float, int) else None

    metrics_age = age("metrics_modified")
    grace = round(max(MIN_GRACE_SECONDS, 3 * statistics.median(durations))) if (
        durations := finite_values(history[-5:], "iteration_seconds")
    ) else MIN_GRACE_SECONDS
    warnings = ["nonfinite_metrics"] if metrics.get("nonfinite_latest") else []
    status = job["status"]
    if status == "RUNNING":
        warnings.extend(trend_warnings(history))
        if metrics_age is not None and metrics_age > grace:
            warnings.append("no_recent_committed_iteration")
            health = "stalled"
        else:
            health = "warning" if warnings else "healthy" if history else "starting"
    elif status in {"PENDING", "QUEUING", "INITIALIZING"}:
        health = "starting"
    elif status == "SUCCEEDED" and (target is None or (iteration or 0) >= target):
        health = "completed"
    elif status in {"FAILED", "CANCELLED", "SUCCEEDED"}:
        health = "crashed"
        warnings.append("launcher_exited")
    else:
        health = "unverified"
    return {
        "health": health, "run_dir": run, "launcher_pid": None, "launcher_state": status,
        "target_iterations": target, "latest_iteration": iteration, "metrics_age_seconds": metrics_age,
        "checkpoint_age_seconds": age("checkpoint_modified"), "stale_threshold_seconds": grace,
        "warnings": warnings, "metrics": latest,
    }


def load_inspire(
    state_path: Path, *, repo_root: Path | None = None, evaluation_roots: Sequence[Path] = (),
    history_limit: int = 200, expected_iterations: int | None = None,
    timeout: float = 35, actor_watch_path: Path | None = None,
) -> dict:
    """Read the current job and committed shared-storage history without cloud mutations."""
    _validate_options(history_limit, expected_iterations)
    active, identity, account, notebook, run = _controller_state(state_path)
    target = expected_iterations or identity.get("target_iteration")
    if type(target) is not int or target < 1:
        target = None
    with ThreadPoolExecutor(max_workers=2) as workers:
        future = workers.submit(_read_job, account, active, timeout, _command)
        metrics = _read_notebook(account, notebook, run, history_limit, timeout, _command)
        try:
            job = future.result()
        except DashboardSourceError:
            job = {"name": active["name"], "status": "UNKNOWN", "project": active.get("project"),
                   "tier": active.get("tier"), "nodes": None, "gpus": None, "sampled_at": None}
    return json_safe({
        "health": _health(metrics, job, run, target), "history": metrics["history"],
        "inspire_job": job, "actor_pool": _actor_stats(state_path, actor_watch_path),
        "devices": [], "device_sampled_at": None,
        "evaluations": read_evaluations(_REPO_ROOT if repo_root is None else repo_root, evaluation_roots),
    })
