"""Read-only data sources for the Jieqi training dashboard."""

from __future__ import annotations

import base64
from collections.abc import Sequence
import gzip
import inspect
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import time
import zlib

from jieqi_rl.evaluation_metrics import summarize_game_diagnostics


_REPO_ROOT = Path(__file__).resolve().parents[1]
_MAX_EVALUATION_BYTES = 32 * 1024 * 1024


class DashboardSourceError(RuntimeError):
    """A configured source could not be read or returned an invalid payload."""


def _parse_devices(text):
    """Parse the NPU summary table emitted by npu-smi info for Ascend 910B."""
    devices = []
    current = None
    for line in text.splitlines():
        fields = [field.strip() for field in line.strip().strip("|").split("|")]
        if len(fields) != 3:
            continue
        first, second, readings = fields
        header = re.fullmatch(r"(\d+)\s+(\S+)", first)
        if header and readings:
            values = readings.split()

            def number(index):
                value = values[index] if index < len(values) else ""
                return float(value) if re.fullmatch(r"\d+(?:\.\d+)?", value) else None

            current = {
                "index": int(header[1]), "name": header[2], "health": second,
                "power_w": number(0), "temperature_c": number(1),
                "utilization_percent": None, "hbm_used_mib": None, "hbm_total_mib": None,
            }
            devices.append(current)
        elif current is not None and first.isdecimal() and re.fullmatch(
            r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", second
        ):
            utilization = readings.split(maxsplit=1)[0] if readings else ""
            memory = re.search(r"(\d+)\s*/\s*(\d+)\s*$", readings)
            current["utilization_percent"] = int(utilization) if utilization.isdecimal() else None
            if memory and int(memory[2]) > 0:
                current["hbm_used_mib"] = int(memory[1])
                current["hbm_total_mib"] = int(memory[2])
            current = None
    return devices


def _read_devices():
    try:
        info = subprocess.run(
            ["npu-smi", "info"], check=True, capture_output=True, encoding="utf-8",
            errors="replace", timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return [], None
    devices = _parse_devices(info.stdout)
    return devices, time.time() if devices else None


def _read_history(path, limit, committed, *, block_bytes=128 * 1024):
    """Read newest complete metrics rows without the monitoring tail limit."""
    rows = {}
    remaining = b""
    discard_newest_fragment = True
    try:
        with path.open("rb") as stream:
            offset = stream.seek(0, 2)
            while offset:
                amount = min(block_bytes, offset)
                offset -= amount
                stream.seek(offset)
                pieces = (stream.read(amount) + remaining).split(b"\n")
                if discard_newest_fragment:
                    if len(pieces) == 1:
                        remaining = pieces[0]
                        continue
                    pieces.pop()
                    discard_newest_fragment = False
                remaining = pieces.pop(0) if offset else b""
                for piece in reversed(pieces):
                    try:
                        row = json.loads(piece)
                    except (ValueError, UnicodeError):
                        continue  # A log may contain an incomplete or malformed row.
                    if not isinstance(row, dict):
                        continue
                    iteration = row.get("iteration")
                    if type(iteration) is not int or iteration < 1 or committed is not None and iteration > committed:
                        continue
                    if committed is None:
                        committed = iteration
                    rows.setdefault(iteration, row)
                # Once the final N consecutive iterations are found, no earlier
                # record can add another point to the selected range.
                count = min(limit, committed) if committed is not None else limit
                if committed is not None and all(point in rows for point in range(committed - count + 1, committed + 1)):
                    break
    except FileNotFoundError:
        return []
    return [rows[iteration] for iteration in sorted(rows)[-limit:]]


def _training_data(run_dir, history_limit, expected_iterations, monitor_api, *, include_devices):
    """Shared collection body executed on the host where the training directory lives."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"training directory does not exist: {run_dir}")
    health = monitor_api["monitor"](run_dir, expected_iterations=expected_iterations)
    ordered = _read_history(run_dir / "metrics.jsonl", history_limit, health.get("latest_iteration"))
    devices, sampled_at = _read_devices() if include_devices else ([], None)
    return {
        "health": health,
        "history": monitor_api["json_safe"](ordered),
        "devices": devices,
        "device_sampled_at": sampled_at,
    }


def _monitor_api(repo_root):
    return runpy.run_path(str(repo_root / "scripts" / "monitor_training.py"), run_name="_jieqi_dashboard_monitor")


def _validate_options(history_limit, expected_iterations):
    if type(history_limit) is not int or not 1 <= history_limit <= 1000:
        raise ValueError("history_limit must be an integer between 1 and 1000")
    if expected_iterations is not None and (type(expected_iterations) is not int or expected_iterations < 1):
        raise ValueError("expected_iterations must be a positive integer")


def read_evaluations(repo_root: Path, roots: Sequence[Path] = ()) -> list[dict]:
    """Return compact summaries of completed JSON reports from explicitly selected paths."""
    repo_root = repo_root.resolve()
    runs_root = repo_root / "runs"
    candidates = set()
    for root in roots:
        path = (repo_root / root).resolve()
        if path == runs_root or not path.is_relative_to(runs_root):
            raise ValueError("select report files or specific report directories under the repository runs directory")
        if path.is_dir():
            candidates.update(child.resolve() for child in path.glob("*.json"))
        elif path.suffix == ".json":
            candidates.add(path)

    evaluations = []
    for path in sorted(candidates):
        if not path.is_relative_to(runs_root):
            continue
        try:
            with path.open("rb") as stream:
                file = stream.read(_MAX_EVALUATION_BYTES + 1)
                if len(file) > _MAX_EVALUATION_BYTES:
                    continue
                report = json.loads(file)
                modified = os.fstat(stream.fileno()).st_mtime
        except (OSError, ValueError):
            continue  # A report can be incomplete while its arena process is writing it.
        if not isinstance(report, dict):
            continue
        metadata = {key: report.get(key) for key in ("summary", "players", "settings")}
        if not all(isinstance(value, dict) for value in metadata.values()):
            continue
        scores = metadata["summary"].get("wdl_a")
        if not isinstance(scores, dict) or any(
            type(scores.get(outcome)) is not int or scores[outcome] < 0
            for outcome in ("wins", "draws", "losses")
        ):
            continue
        games = report.get("games")
        if "game_diagnostics" not in metadata["summary"] and isinstance(games, list):
            metadata["summary"]["game_diagnostics"] = summarize_game_diagnostics(
                [game for game in games if isinstance(game, dict)]
            )
        iteration = metadata["settings"].get("checkpoint_iteration")
        if type(iteration) is not int or iteration < 0:
            iteration = None
        # The configured legacy iteration is supplied separately by the dashboard, so
        # a historical report's own checkpoint always takes precedence.
        evaluations.append({
            "path": path.relative_to(repo_root).as_posix(), "modified_at": modified,
            "checkpoint_iteration": iteration, **metadata,
        })
    return sorted(evaluations, key=lambda report: (report["modified_at"], report["path"]), reverse=True)


def load_local(
    run_dir: Path, *, repo_root: Path | None = None, evaluation_roots: Sequence[Path] = (),
    history_limit: int = 200, expected_iterations: int | None = None,
) -> dict:
    _validate_options(history_limit, expected_iterations)
    repo_root = _REPO_ROOT if repo_root is None else repo_root
    api = _monitor_api(_REPO_ROOT)
    payload = _training_data(run_dir, history_limit, expected_iterations, api, include_devices=False)
    payload["evaluations"] = api["json_safe"](read_evaluations(repo_root, evaluation_roots))
    return payload


def _encode_remote_payload(payload):
    clear = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return base64.b64encode(gzip.compress(clear, compresslevel=1)).decode("ascii")


def _decode_remote_payload(output):
    try:
        frame = output.rstrip().rsplit("\n", 1)[-1]
        return json.loads(gzip.decompress(base64.b64decode(frame, validate=True)))
    except (ValueError, EOFError, OSError, zlib.error) as error:
        raise DashboardSourceError("remote dashboard returned an invalid payload") from error


def _remote_program():
    header = "import base64, gzip, json, re, runpy, subprocess, sys, time\nfrom pathlib import Path\n"
    functions = "\n".join(inspect.getsource(function) for function in (
        _parse_devices, _read_devices, _read_history, _training_data, _encode_remote_payload,
    ))
    footer = """
api = runpy.run_path('scripts/monitor_training.py', run_name='_jieqi_dashboard_monitor')
directory, history_limit, target = sys.argv[1:]
data = _training_data(Path(directory), int(history_limit), int(target) if target else None, api, include_devices=True)
print(_encode_remote_payload(data))
"""
    return header + functions + footer


def load_remote(
    ssh_command: Sequence[str], remote_repo: str, remote_run_dir: str, *,
    repo_root: Path | None = None, evaluation_roots: Sequence[Path] = (),
    history_limit: int = 200, expected_iterations: int | None = None, timeout: float = 20,
) -> dict:
    """Fetch one training payload with one SSH call. Evaluation reports stay local."""
    _validate_options(history_limit, expected_iterations)
    if not ssh_command:
        raise ValueError("ssh_command must contain the configured SSH launcher")
    args = shlex.join(("python3", "-B", "-", remote_run_dir, str(history_limit), str(expected_iterations or "")))
    command = f"cd -- {shlex.quote(remote_repo)} && {args}"
    try:
        result = subprocess.run(
            [*ssh_command, command], input=_remote_program(), capture_output=True,
            encoding="utf-8", errors="replace", check=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise DashboardSourceError("remote dashboard refresh timed out") from error
    except (OSError, subprocess.CalledProcessError) as error:
        raise DashboardSourceError(f"remote dashboard refresh failed ({type(error).__name__})") from error

    payload = _decode_remote_payload(result.stdout)
    if not isinstance(payload, dict) or not isinstance(payload.get("health"), dict) or not isinstance(
        payload.get("history"), list
    ) or not isinstance(payload.get("devices"), list):
        raise DashboardSourceError("remote dashboard returned an unexpected payload")
    repo_root = _REPO_ROOT if repo_root is None else repo_root
    api = _monitor_api(_REPO_ROOT)
    return api["json_safe"]({**payload, "evaluations": read_evaluations(repo_root, evaluation_roots)})
