"""Watch Inspire's idle full GPU nodes and hand off a paused Jieqi run to one free job."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import time
from uuid import uuid4

if __package__:
    from .inspire_jieqi_queue import (
        Inspire, PENDING, QueueError, TERMINAL, Tier, WORKSPACE, controller_lock, create_args, save_state, shared_path,
        was_reclaimed,
    )
else:
    from inspire_jieqi_queue import (
        Inspire, PENDING, QueueError, TERMINAL, Tier, WORKSPACE, controller_lock, create_args, save_state, shared_path,
        was_reclaimed,
    )


FREE_PROJECT = "公共兜底"
IMAGE = "ngc-pytorch:25.02-cuda12.8.0-py3"
FULL_NODE_GPUS = 8
MAX_NODES = 8
AZ_MIN_GAMES_PER_RANK = 16
GROUPS = {
    "L40s-cuda13.2": ("L40S", "8,210,800"),
    "4090-2-cuda12.8": ("4090", "8,110,800"),
    "4090-2-cuda13.2": ("4090", "8,110,800"),
}
EXCLUDED_GROUP = "4090-2-cuda12.4"  # The selected CUDA 12.8 image has not been validated here.
INSTANCE_TERMINAL = {"FAILED", "SUCCEEDED", "SUCCESS", "CANCELLED", "STOPPED", "COMPLETED", "TERMINATED", "DELETED"}
MARKER_PREFIX = "JIEQI_CAPACITY_JSON "


def scoped_cli_environment() -> dict[str, str]:
    env = dict(os.environ)
    hosts = {value.strip() for key in ("NO_PROXY", "no_proxy") for value in env.get(key, "").split(",") if value.strip()}
    env["NO_PROXY"] = env["no_proxy"] = ",".join(sorted(hosts | {".sii.edu.cn"}))
    env["PYTHONIOENCODING"] = "utf-8"
    return env


# `inspire notebook exec` picks SSH for every non-H100/H200 notebook, but cpu-server reports
# start_config.allow_ssh=false (its rtunnel proxy answers 404), so the CLI's ssh hangs until the timeout
# (2026-11-29). The SDK's JupyterTerminal transport works; the SDK lives in the inspire uv-tool venv.
INSPIRE_SDK_PYTHON = os.environ.get("INSPIRE_SDK_PYTHON", r"E:\AI3D\tools\uv-tools\inspire-skill\Scripts\python.exe")
_NOTEBOOK_RUNNER = r"""
import inspect, json, sys
from inspire.sdk import InspireClient
a = json.loads(sys.argv[1])
try:
    client = InspireClient(account=a["account"]) if a["account"] and "account" in inspect.signature(InspireClient).parameters else InspireClient()
    r = client.notebooks.exec(a["notebook"], command=sys.stdin.read(), workspace=a["workspace"], transport="jupyter",
                              timeout=a["timeout"])
    rc, out = r.returncode, r.output or ""
    if not r.completed:
        rc, out = (rc or 124), out + "\n[notebook exec] command did not complete in time"
except Exception as e:
    rc, out = 1, f"[notebook exec] failed: {type(e).__name__}"
sys.stdout.write(f"{rc}\n" + out.replace("\r", ""))
"""


def run_notebook_exec(argv, *, timeout=None, env=None, check=False, **_ignored) -> subprocess.CompletedProcess:
    """Drop-in for subprocess.run(["inspire", "--account", A, "notebook", "exec", NB, "--workspace", W,
    "--timeout", T, COMMAND], capture_output=True, text...) that runs COMMAND over JupyterTerminal.
    Always returns text stdout; raises TimeoutExpired / CalledProcessError (with check) like subprocess.run."""
    argv = list(argv)
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default
    spec = {"account": opt("--account"), "notebook": argv[argv.index("exec") + 1], "workspace": opt("--workspace"),
            "timeout": float(opt("--timeout", 600))}
    result = subprocess.run([INSPIRE_SDK_PYTHON, "-X", "utf8", "-c", _NOTEBOOK_RUNNER, json.dumps(spec)],
                            input=argv[-1], capture_output=True, encoding="utf-8", errors="replace",
                            env=env or scoped_cli_environment(), timeout=timeout)
    rc, _, out = result.stdout.partition("\n")
    if not rc.strip().lstrip("-").isdigit():  # the runner itself crashed; keep its traceback out of stdout
        rc, out = str(result.returncode or 1), ""
    done = subprocess.CompletedProcess(argv, int(rc), out, "")
    if check and done.returncode:
        raise subprocess.CalledProcessError(done.returncode, argv, output=out, stderr="")
    return done


class Platform(Inspire):
    def __init__(self, account: str, notebook: str):
        super().__init__(account, WORKSPACE)
        self.notebook = notebook

    def _json(self, *arguments: str) -> dict:
        command = ["inspire", "--account", self.account, "--json", *arguments]
        try:
            result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                                    env=scoped_cli_environment(), timeout=55)
            payload = json.loads(result.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            raise QueueError(f"Inspire {' '.join(arguments[:2])} did not return usable JSON") from exc
        if result.returncode or not isinstance(payload, dict) or payload.get("success") is not True:
            error = payload.get("error", {}) if isinstance(payload, dict) else {}
            raise QueueError(f"Inspire {' '.join(arguments[:2])} failed ({error.get('type', 'unknown error')})")
        if not isinstance(payload.get("data"), dict):
            raise QueueError(f"Inspire {' '.join(arguments[:2])} returned incomplete data")
        return payload["data"]

    def call(self, operation: str, *arguments: str) -> dict:
        return self._json("job", operation, "--workspace", self.workspace, *arguments)

    def availability(self) -> dict:
        return self._json("resources", "availability", "--workspace", self.workspace, "--all")

    def verify_offer(self, group: str) -> None:
        gpu, quota = GROUPS[group]
        quota_data = self.call("quota", "--group", group, "--all")
        matches = [row for row in _rows(quota_data) if row.get("compute_group") == group
                   and row.get("quota") == quota and gpu in row.get("gpu_type", "").upper()]
        images = self._json("image", "list", "--workspace", self.workspace, "--source", "official",
                            "--keyword", IMAGE, "--all")
        verified = [row for row in _rows(images) if row.get("name") == IMAGE
                    and row.get("visibility") == "official" and row.get("status") in {"SUCCESS", "READY"}]
        if len(matches) != 1 or len(verified) != 1:
            raise QueueError(f"No verified 8-GPU quota or ready official image for {group}")

    def shared_probe(self, action: str, run: str, gate: str, target: int, seed: int) -> dict:
        remote = shlex.join(("env", "PYTHONDONTWRITEBYTECODE=1", "python", "-c", NOTEBOOK_PROBE,
                             action, run, gate, str(target), str(seed)))
        try:
            result = run_notebook_exec(
                ["inspire", "--account", self.account, "notebook", "exec", self.notebook,
                 "--workspace", "CPU资源空间", "--timeout", "35", remote],
                capture_output=True, encoding="utf-8", errors="replace", env=scoped_cli_environment(), timeout=55,
            )
            # SSH bridge diagnostics can include connection credentials, so only decode
            # the structured line produced by our own notebook command.
            lines = [line[len(MARKER_PREFIX):] for line in result.stdout.splitlines() if line.startswith(MARKER_PREFIX)]
            data = json.loads(lines[0]) if len(lines) == 1 else None
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            raise QueueError(f"Shared-storage {action} probe failed") from exc
        if result.returncode or not isinstance(data, dict):
            raise QueueError(f"Shared-storage {action} probe could not be verified")
        return data


NOTEBOOK_PROBE = r'''
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

action, run, gate, target, seed = sys.argv[1:]
run, gate = Path(run), Path(gate) if gate else None
if action == "arrivals":
    markers = [json.loads(path.read_text()) for path in sorted(gate.glob("rank-*.json"))]
    report = {"arrivals": markers, "open": (gate / "ready.json").is_file(),
              "writable": os.access(gate, os.W_OK | os.X_OK)}
else:
    import torch
    ready = gate / "ready.json" if gate else None
    if ready and ready.is_file():
        report = {**json.loads(ready.read_text()), "open": True}
    else:
        payload = torch.load(run / "last.pt", map_location="cpu", weights_only=True, mmap=True)
        step = payload["iteration"]
        if type(step) is not int or step < 0 or payload["seed"] != int(seed):
            raise ValueError("checkpoint iteration or seed is invalid")
        if not payload["model"] or not payload["optimizer"]["state"]:
            raise ValueError("checkpoint is missing model or optimizer state")
        for entry in payload["league"]:
            snapshot = run / f"snapshot-{entry['iteration']:06d}.pt"
            if not snapshot.is_file() or snapshot.stat().st_size == 0:
                raise ValueError("an active league snapshot is missing or empty")
        report = {"iteration": step, "complete": step >= int(target), "open": False}
        if action == "open" and not report["complete"]:
            with NamedTemporaryFile(dir=gate, mode="w", delete=False) as stage:
                json.dump(report, stage)
            try:
                os.link(stage.name, ready)  # Publish exactly once even after an uncertain response.
            except FileExistsError:
                pass
            finally:
                Path(stage.name).unlink()
            report = {**json.loads(ready.read_text()), "open": True}
print("JIEQI_CAPACITY_JSON " + json.dumps(report), flush=True)
'''


GATED_WORKER = r'''
import json
import os
from pathlib import Path
import sys
import time
from scripts.inspire_jieqi_train import resolve_topology, verify_devices

gate, nodes, expires, *training = sys.argv[1:]
gate, nodes, expires = Path(gate), int(nodes), float(expires)
topology = resolve_topology(os.environ, nodes, 8)
verify_devices(topology, True)
gate.mkdir(parents=True, exist_ok=True)
marker = gate / f"rank-{topology.node_rank}.json"
with marker.with_suffix(".tmp").open("w") as stream:
    json.dump({"rank": topology.node_rank, "nodes": topology.nodes, "gpus": topology.gpus_per_node}, stream)
marker.with_suffix(".tmp").replace(marker)
ready = gate / "ready.json"
while time.time() < expires:
    if ready.is_file():
        os.execv(sys.executable, [sys.executable, "-u", "scripts/inspire_jieqi_train.py", *training])
    time.sleep(2)
raise SystemExit("Jieqi migration gate expired before the previous job handed off")
'''


def _rows(data: dict) -> list[dict]:
    if data.get("truncated") or data.get("incomplete_slices") or not isinstance(data.get("items"), list):
        raise QueueError("Inspire returned incomplete resources or instances")
    return data["items"]


def free_capacity(data: dict) -> dict[str, int]:
    tracked = {**GROUPS, EXCLUDED_GROUP: None}
    result = {}
    for row in _rows(data):
        group = row.get("compute_group")
        if group not in tracked:
            continue
        if group in result or type(row.get("full_free_nodes")) is not int or type(row.get("available_gpus")) is not int:
            raise QueueError("Ambiguous Inspire full-node capacity")
        result[group] = max(0, min(MAX_NODES, row["full_free_nodes"], row["available_gpus"] // FULL_NODE_GPUS))
    if set(result) != set(tracked):
        raise QueueError("Inspire did not return all the monitored GPU groups")
    return result


def best_offer(capacity: dict[str, int], minimum: int) -> tuple[str, int] | None:
    eligible = [(group, capacity[group]) for group in GROUPS if capacity.get(group, 0) >= minimum]
    return max(eligible, key=lambda choice: choice[1]) if eligible else None


def _instance_status(item: dict) -> str:
    return str(item.get("status", "")).upper().removeprefix("INSTANCE_")


def ready_nodes(instances: list[dict], arrivals: list[dict], nodes: int) -> bool:
    ranks = set(range(nodes))
    return (
        len(instances) == len(arrivals) == nodes
        and {row.get("rank") for row in instances} == ranks
        and {row.get("rank") for row in arrivals} == ranks
        and all(_instance_status(row) == "RUNNING" and row.get("node") for row in instances)
        and len({row["node"] for row in instances}) == nodes
        and all(row.get("nodes") == nodes and row.get("gpus") == FULL_NODE_GPUS for row in arrivals)
    )


def _check_identity(job: dict, known: dict) -> dict:
    resource = job.get("resource") or {}
    expected = {
        "name": known["name"], "project": known["project"],
        **({"compute_group": known["group"]} if known.get("group") else {}),
    }
    if any(job.get(field) != value for field, value in expected.items()) or (
        resource.get("nodes") != known["nodes"] or resource.get("gpu") != FULL_NODE_GPUS
    ):
        raise QueueError(f"Job identity or full-node allocation does not match {known['name']}")
    return job


OPTIMIZER_FLAGS = ("lr", "lr_warmup_steps", "az_replay_iterations")


def candidate_command(args, candidate: dict) -> str:
    ranks = candidate["nodes"] * FULL_NODE_GPUS
    az = getattr(args, "algorithm", "ppo") == "alphazero"
    minimum_games = getattr(args, "az_min_games_per_rank", AZ_MIN_GAMES_PER_RANK)
    games = max(minimum_games, args.global_games // ranks) if az else 4096 // ranks
    default_width = min(64 if getattr(args, "az_root_selection", "puct") == "gumbel" else 128, games)
    active = min(getattr(args, "az_active_games_per_rank", None) or default_width, games) if az else default_width
    inference = (getattr(args, "az_inference_batch", None) or default_width) if az else default_width
    batch = max(64, default_width) if az else games
    training = [
        "--run-dir", args.run_dir, "--target-iteration", str(args.target_iteration),
        "--nodes", str(candidate["nodes"]), "--gpus-per-node", str(FULL_NODE_GPUS),
        "--global-games", str(games * ranks), "--global-batch", str(batch * ranks),
        "--active-games-per-rank", str(active), "--inference-batch", str(inference),
        "--search-fraction", str(args.search_fraction), "--search-start", "1", "--checkpoint-mmap", "--prioritized",
        "--opponent-cache-size", "2",
        "--seed", str(args.seed), "--referee-root", str(PurePosixPath(args.code_dir) / "jqe"),
    ]
    if az:
        training.extend(("--algorithm", "alphazero", "--warm-start-ppo", "--az-simulations", str(args.az_simulations)))
        if getattr(args, "az_root_selection", "puct") == "gumbel":
            training.extend(("--az-root-selection", "gumbel", "--az-gumbel-candidates", str(args.az_gumbel_candidates),
                             "--az-gumbel-c-scale", str(args.az_gumbel_c_scale)))
        if getattr(args, "use_actor_shards", False):
            training.append("--use-actor-shards")
        if getattr(args, "critic_aux", False):
            training.append("--critic-aux")
        if getattr(args, "search_cpu_workers", 1) > 1:
            training.extend(("--search-cpu-workers", str(args.search_cpu_workers)))
        # A handoff must keep the learner's optimizer settings; the launcher default is a PPO-era rate.
        for name in OPTIMIZER_FLAGS:
            value = getattr(args, name, None)
            if value is not None:
                training.extend((f"--{name.replace('_', '-')}", str(value)))
        if getattr(args, "az_upgrade", False):
            training.append("--az-upgrade")
            for name in ("az_max_simulations", "az_reanalysis_candidates", "az_reanalysis_simulations"):
                value = getattr(args, name, None)
                if value is not None:
                    training.extend((f"--{name.replace('_', '-')}", str(value)))
        training.extend(shlex.split(getattr(args, "extra_train_flags", None) or ""))
    else:
        training.extend(("--search-targets-per-rank", str(max(1, round(1024 / ranks)))))
    command = shlex.join(["python", "-u", "-c", GATED_WORKER, candidate["gate"], str(candidate["nodes"]),
                          str(candidate["expires"]), *training])
    cwd = shlex.quote(str(PurePosixPath(args.code_dir) / "repo"))
    return f"cd {cwd} && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && exec {command}"


class Watcher:
    def __init__(self, args, platform, state: dict, *, now=time.time, emit=print):
        self.args, self.platform, self.state = args, platform, state
        self.now, self.emit = now, emit

    def log(self, event: str, **data) -> None:
        self.emit(json.dumps({"time": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                              "event": event, **data}, ensure_ascii=False, sort_keys=True), flush=True)

    def save(self) -> None:
        save_state(self.args.state, self.state)

    def status(self, known: dict, *, optional=False) -> dict | None:
        matches = [row for row in self.platform.list(known["name"]) if row.get("name") == known["name"]]
        if len(matches) > 1 or (not matches and not optional):
            raise QueueError(f"Job {known['name']} is missing or ambiguous")
        return _check_identity(self.platform.call("status", known["name"]), known) if matches else None

    def instances(self, known: dict) -> list[dict]:
        return _rows(self.platform.call("instances", known["name"], "--all"))

    def quiescent(self, known: dict, status: dict, *, require_ranks=False) -> bool:
        if status["status"] not in TERMINAL:
            return False
        instances = self.instances(known)
        return (
            (not require_ranks or set(range(known["nodes"])) <= {row.get("rank") for row in instances})
            and all(_instance_status(row) in INSTANCE_TERMINAL for row in instances)
        )

    def checkpoint(self, action="checkpoint", gate="") -> dict:
        return self.platform.shared_probe(action, self.args.run_dir, gate, self.args.target_iteration, self.args.seed)

    def request_candidate(self, group, nodes):
        self.platform.verify_offer(group)
        name = f"jieqi-free-cap-{uuid4().hex[:12]}"
        now = self.now()
        gate = str(PurePosixPath(self.args.run_dir) / ".inspire-capacity" / name)
        deadline = now + self.args.candidate_timeout
        candidate = dict(name=name, project=FREE_PROJECT, tier="free", group=group, nodes=nodes, gate=gate,
                         deadline=deadline, expires=deadline + 180, phase="requested")
        tier = Tier(FREE_PROJECT, group, GROUPS[group][1], IMAGE, 1)
        command = candidate_command(self.args, candidate)
        self.state["candidate"] = candidate
        self.save()  # A create with an unknown response is reconciled by exact name, never resent.
        self.log("candidate_requested", job=name, group=group, nodes=nodes)
        self.platform.call("create", *create_args(tier, name, nodes, command, shm_size=64))

    def stop(self, name: str) -> None:
        self.platform.call("stop", name)

    def clear_candidate(self, candidate: dict, reason: str) -> None:
        self.state["candidate"] = None
        self.state["next_candidate_at"] = self.now() + self.args.poll_seconds
        self.save()
        self.log("candidate_cleared", job=candidate["name"], reason=reason)

    def watch_candidate(self, active, active_status, candidate):
        status = self.status(candidate, optional=True)
        if status is None:
            if candidate["phase"] == "requested" and self.now() >= candidate["expires"]:
                self.clear_candidate(candidate, "not visible before the closed gate's worker deadline")
                return
            self.log("candidate_lookup_pending", job=candidate["name"], timed_out=self.now() >= candidate["deadline"])
            return
        if status["status"] in TERMINAL:
            if self.quiescent(candidate, status):
                self.clear_candidate(candidate, status["status"])
            return
        if candidate["phase"] == "cancelling":
            self.stop(candidate["name"])
            return
        if (candidate["phase"] == "requested" and active_status["status"] == "RUNNING"
                and candidate["nodes"] < active["nodes"]):
            candidate["phase"] = "cancelling"
            self.save()
            self.log("candidate_smaller_than_running_learner", job=candidate["name"], active_job=active["name"])
            self.stop(candidate["name"])
            return

        arrivals = self.checkpoint("arrivals", candidate["gate"]) if status["status"] == "RUNNING" else {}
        if arrivals.get("open") and candidate["phase"] == "opening":
            # Opening was already verified and sent before an interrupted local update.
            self.adopt(candidate)
            return
        ready = arrivals.get("writable") is True and ready_nodes(
            self.instances(candidate), arrivals.get("arrivals", []), candidate["nodes"]
        )
        if self.now() >= candidate["expires"] and not arrivals.get("open"):
            candidate["phase"] = "cancelling"
            self.save()
            self.stop(candidate["name"])
            return
        if ready and self.quiescent(active, active_status, require_ranks=True):
            if not self.can_replace_terminal(active, active_status):
                self.log("active_failure_requires_review", job=active["name"], status=active_status["status"])
                candidate["phase"] = "cancelling"
                self.save()
                self.stop(candidate["name"])
                return
            candidate["phase"] = "opening"
            self.save()
            checkpoint = self.checkpoint("open", candidate["gate"])
            if checkpoint.get("complete"):
                candidate["phase"] = "cancelling"
                self.save()
                self.stop(candidate["name"])
            elif checkpoint.get("open"):
                self.adopt(candidate, iteration=checkpoint["iteration"])
            return
        if self.now() >= candidate["deadline"] and candidate["phase"] == "requested":
            candidate["phase"] = "cancelling"
            self.save()
            self.log("candidate_timeout", job=candidate["name"])
            self.stop(candidate["name"])
            return
        if ready and self.now() < candidate["deadline"] and active_status["status"] in PENDING | {"RUNNING"}:
            active["retire_intent"] = True
            candidate["phase"] = "waiting_terminal"
            self.save()
            self.log("active_stop_requested", job=active["name"], candidate=candidate["name"])
            self.stop(active["name"])

    def adopt(self, candidate, *, iteration=None):
        fields = ("name", "project", "tier", "group", "nodes")
        self.state.update(active={key: candidate[key] for key in fields}, candidate=None)
        self.save()
        self.log("free_handoff", job=candidate["name"], group=candidate["group"], nodes=candidate["nodes"],
                 iteration=iteration)

    def can_replace_terminal(self, active, status) -> bool:
        return ((active.get("retire_intent") is True and status["status"] == "CANCELLED")
                or was_reclaimed(self.platform, active["name"], status))

    def tick(self) -> bool:
        active, candidate = self.state["active"], self.state["candidate"]
        capacity = free_capacity(self.platform.availability())
        active_status = self.status(active)
        self.log("capacity", full_idle_nodes=capacity, active=active["name"], status=active_status["status"],
                 candidate=candidate["name"] if candidate else None)
        if candidate:
            self.watch_candidate(active, active_status, candidate)
            return True
        if active_status["status"] == "RUNNING":
            minimum = active["nodes"] + (active["tier"] == "free")
        elif active_status["status"] in PENDING and active["tier"] == "paid":
            minimum = 1
        elif self.quiescent(active, active_status):
            checkpoint = self.checkpoint()
            if checkpoint.get("complete"):
                self.log("complete", job=active["name"], iteration=checkpoint["iteration"])
                return False
            if not self.can_replace_terminal(active, active_status):
                self.log("active_failure_requires_review", job=active["name"], status=active_status["status"])
                return True
            minimum = 1
        else:
            return True
        offer = best_offer(capacity, minimum)
        if self.args.dry_run:
            self.log("dry_run", offer=offer, minimum_nodes=minimum)
            return False
        if offer and self.now() >= self.state.get("next_candidate_at", 0):
            self.request_candidate(*offer)
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active-job", required=True)
    parser.add_argument("--active-nodes", required=True, type=int, choices=range(1, MAX_NODES + 1))
    parser.add_argument("--active-tier", required=True, choices=("paid", "free"))
    parser.add_argument("--active-paid-project", default="公共科研项目")
    parser.add_argument("--target-iteration", type=int, required=True)
    parser.add_argument("--code-dir", required=True, type=shared_path)
    parser.add_argument("--run-dir", required=True, type=shared_path)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--account", default="sii")
    parser.add_argument("--notebook", default="cpu-server")
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--search-fraction", type=float, default=0.05)
    parser.add_argument("--algorithm", choices=("ppo", "alphazero"), default="ppo")
    parser.add_argument("--az-simulations", type=int, default=32)
    parser.add_argument("--global-games", type=int, default=256, help="AlphaZero games per round across all ranks")
    parser.add_argument("--az-root-selection", choices=("puct", "gumbel"), default="puct")
    parser.add_argument("--az-gumbel-candidates", type=int, default=4)
    parser.add_argument("--az-gumbel-c-scale", type=float, default=0.25)
    parser.add_argument("--az-min-games-per-rank", type=int, default=AZ_MIN_GAMES_PER_RANK)
    parser.add_argument("--az-active-games-per-rank", type=int)
    parser.add_argument("--az-inference-batch", type=int)
    parser.add_argument("--search-cpu-workers", type=int, default=1)
    parser.add_argument("--lr", type=float, help="learner rate for handoffs, otherwise the launcher default")
    parser.add_argument("--lr-warmup-steps", type=int)
    parser.add_argument("--az-replay-iterations", type=int)
    parser.add_argument("--extra-train-flags", default="",
                        help="further launcher flags for handoff jobs, as one shell-quoted string")
    parser.add_argument("--use-actor-shards", action="store_true")
    parser.add_argument("--az-upgrade", action="store_true")
    parser.add_argument("--critic-aux", action="store_true")
    parser.add_argument("--az-max-simulations", type=int)
    parser.add_argument("--az-reanalysis-candidates", type=int)
    parser.add_argument("--az-reanalysis-simulations", type=int)
    parser.add_argument("--poll-seconds", type=int, default=45)
    parser.add_argument("--candidate-timeout", type=int, default=360)
    parser.add_argument("--dry-run", action="store_true", help="print one live capacity decision without mutations")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.active_job):
        parser.error("--active-job must be an exact lowercase Inspire job name")
    if (args.poll_seconds < 1 or args.candidate_timeout < 2 * args.poll_seconds
            or args.target_iteration < 1 or not 0 <= args.seed < 2**63 or not 0 <= args.search_fraction <= 0.6):
        parser.error("Invalid polling, timeout, seed, target or search fraction")
    if args.algorithm == "alphazero" and min(args.global_games, args.az_simulations - 1, args.az_min_games_per_rank) < 1:
        parser.error("AlphaZero requires positive games and at least two simulations")
    concurrency = {name: getattr(args, name) for name in ("az_active_games_per_rank", "az_inference_batch")
                   if getattr(args, name) is not None}
    if concurrency and (args.algorithm != "alphazero" or min(concurrency.values()) < 1):
        parser.error("Collection concurrency overrides require AlphaZero and positive counts")
    if args.search_cpu_workers < 1 or (args.search_cpu_workers > 1 and
            (args.algorithm != "alphazero" or args.az_root_selection != "gumbel")):
        parser.error("Parallel search requires a positive worker count and Gumbel AlphaZero")
    identity = {key: getattr(args, key) for key in (
        "active_job", "active_nodes", "active_tier", "active_paid_project", "target_iteration", "code_dir", "run_dir",
        "account", "notebook", "seed", "search_fraction",
    )}
    if args.algorithm == "alphazero":
        identity.update(algorithm=args.algorithm, az_simulations=args.az_simulations, global_games=args.global_games)
        identity.update(concurrency)
        if args.search_cpu_workers > 1:
            identity["search_cpu_workers"] = args.search_cpu_workers
        identity.update({name: getattr(args, name) for name in OPTIMIZER_FLAGS if getattr(args, name) is not None})
        if args.extra_train_flags:
            identity["extra_train_flags"] = args.extra_train_flags
        if args.az_root_selection == "gumbel":
            identity.update(az_root_selection=args.az_root_selection, az_gumbel_candidates=args.az_gumbel_candidates,
                            az_gumbel_c_scale=args.az_gumbel_c_scale)
        if args.az_min_games_per_rank != AZ_MIN_GAMES_PER_RANK:
            identity["az_min_games_per_rank"] = args.az_min_games_per_rank
        if args.use_actor_shards:
            identity["use_actor_shards"] = True
        if args.critic_aux:
            identity["critic_aux"] = True
        if args.az_upgrade:
            identity["az_upgrade"] = True
            for name in ("az_max_simulations", "az_reanalysis_candidates", "az_reanalysis_simulations"):
                value = getattr(args, name)
                if value is not None:
                    identity[name] = value
    elif args.critic_aux:
        parser.error("--critic-aux requires --algorithm alphazero")
    def load_state():
        if args.state.exists():
            state = json.loads(args.state.read_text(encoding="utf-8"))
            if state.get("identity") != identity or state.get("version") != 1:
                parser.error("Watcher state belongs to a different run or configuration")
            return state
        project = args.active_paid_project if args.active_tier == "paid" else FREE_PROJECT
        return dict(identity=identity, version=1, candidate=None,
                    active=dict(name=args.active_job, project=project, tier=args.active_tier, nodes=args.active_nodes))

    platform = Platform(args.account, args.notebook)
    if args.dry_run:
        # Existing durable candidate states may contain stop/gate intents. A dry-run
        # keeps those intents visible in the state file and never executes them.
        watcher = Watcher(args, platform, {**load_state(), "candidate": None})
        watcher.tick()
        return
    with controller_lock(args.account, WORKSPACE, args.run_dir):
        watcher = Watcher(args, platform, load_state())
        watcher.save()
        while True:
            try:
                if not watcher.tick():
                    return
            except (QueueError, OSError, ValueError) as exc:
                watcher.log("watch_error", error=str(exc))
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
