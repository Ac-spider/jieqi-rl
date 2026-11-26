"""Queue one fixed-size Jieqi GPU job on Inspire, with an optional bounded paid fallback."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
from tempfile import gettempdir
import time


WORKSPACE = "可上网GPU资源"
SHARED_ROOT = PurePosixPath("/inspire/hdd/global_user/USER/lvx")
PENDING = {"PENDING", "QUEUING"}
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED"}
RECLAIMED = {"preempted", "nodeevicted", "nodelost", "nodeshutdown", "spotinstancetermination",
             "spotinstanceinterruption", "reclaimed"}
PREEMPTION_CONFIRMED = re.compile(
    r"\b(?:evicted,?\s+because of preempt(?:ion)?|(?:was|has been) preempted by higher[ -]priority tasks?)\b",
    re.IGNORECASE,
)


class QueueError(RuntimeError):
    pass


class Inspire:
    def __init__(self, account: str, workspace: str):
        self.account = account
        self.workspace = workspace

    def call(self, operation: str, *args: str) -> dict:
        verb = ["project", "list", "--all"] if operation == "projects" else ["job", operation, "--workspace", self.workspace]
        command = ["inspire", "--account", self.account, "--json", *verb, *args]
        attempts = 3 if operation in {"list", "status", "events", "quota", "projects"} else 1
        for attempt in range(attempts):
            try:
                return self._request(operation, command)
            except QueueError:
                if attempt + 1 == attempts:
                    raise
                time.sleep(5 * (attempt + 1))

    @staticmethod
    def _request(operation, command):
        try:
            result = subprocess.run(command, capture_output=True, encoding="utf-8", timeout=60)
            payload = json.loads(result.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError) as error:
            raise QueueError(f"Inspire job {operation} did not return a valid response") from error
        if not isinstance(payload, dict):
            raise QueueError(f"Inspire {operation} did not return a JSON object")
        if result.returncode or payload.get("success") is not True or not isinstance(payload.get("data"), dict):
            error = payload.get("error")
            kind = error.get("type") if isinstance(error, dict) else None
            code = error.get("code") if isinstance(error, dict) else None
            detail = f"{kind}, code {code}" if code is not None else kind
            raise QueueError(f"Inspire job {operation} failed ({detail or 'no successful response'})")
        return payload["data"]

    def list(self, name: str) -> list[dict]:
        data = self.call("list", "--keyword", name, "--all")
        if data.get("truncated") or data.get("incomplete_slices") or not isinstance(data.get("items"), list):
            raise QueueError("Incomplete Inspire job history")
        return data["items"]


@dataclass(frozen=True)
class Tier:
    project: str
    group: str
    quota: str
    image: str
    priority: int


def create_args(tier, name, nodes, command, max_hours=None, *, shm_size=64):
    args = ["--name", name, "--project", tier.project, "--group", tier.group, "--quota", tier.quota,
            "--image", tier.image, "--priority", str(tier.priority), "--nodes", str(nodes),
            "--shm-size", str(shm_size),
            "--no-auto-fault-tolerance", "--no-enable-notification", "--command", command]
    if max_hours is not None:
        args.extend(("--max-time", str(max_hours)))
    return args


def positive_decimal(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("expected a positive number") from error
    if not number.is_finite() or number <= 0 or not -12 <= number.adjusted() <= 12:
        raise argparse.ArgumentTypeError("expected a finite positive number within range")
    return number


def verify_quota(cli, tier, nodes, *, max_hours=None, max_points=None):
    data = cli.call("quota", "--group", tier.group, "--all")
    matches = [row for row in data["items"] if row.get("compute_group") == tier.group
               and row.get("quota") == tier.quota and re.search(r"\bL40S\b", row.get("gpu_type", ""), re.I)]
    if data.get("truncated") or len(matches) != 1:
        raise QueueError(f"Could not verify one exact L40S quota in {tier.group}")
    if max_hours is not None:
        try:
            rate = positive_decimal(matches[0].get("points_per_hour"))
        except argparse.ArgumentTypeError as error:
            raise QueueError("Paid L40S price is missing or invalid") from error
        total = rate * nodes * max_hours
        if total > max_points:
            raise QueueError(f"Paid job estimate {total:f} points exceeds the approved limit of {max_points:f}")
        projects = cli.call("projects")
        matches = [row for row in projects["items"] if row.get("name") == tier.project]
        if projects.get("truncated") or len(matches) != 1:
            raise QueueError("Could not verify a unique paid project budget")
        try:
            available = positive_decimal(matches[0].get("my_remaining_budget"))
        except argparse.ArgumentTypeError as error:
            raise QueueError("Paid project has no verified positive member budget") from error
        if total > available:
            raise QueueError(f"Paid job estimate {total:f} points exceeds the current member budget of {available:f}")
        return total
    return None


@contextmanager
def controller_lock(account, workspace, name):
    import hashlib

    key = hashlib.sha256(f"{account}\0{workspace}\0{name}".encode()).hexdigest()
    with open(Path(gettempdir()) / f"jieqi-inspire-{key}.lock", "a+b") as stream:
        try:
            if sys.platform == "win32":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise QueueError("Another controller is running for this Inspire job") from error
        yield


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(state, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def validate_job(job, name, tier, workspace, *, detail=False):
    expected = dict(project=tier.project, compute_group=tier.group, workspace=workspace)
    # List rows carry the workspace. The scoped single-job detail endpoint may
    # omit it even for a valid match just found in that list.
    if (job.get("name") != name or any(job.get(key) != value and not (detail and not job.get(key))
                                       for key, value in expected.items())):
        raise QueueError(f"Inspire job {name} does not match its configured scheduling identity")
    return job


def find_job(cli, base, attempt, tier, *, existing_free_job=None):
    # The CLI documents that job names are not unique. Scan all sibling attempts
    # and refuse to act on any ambiguous or concurrently active allocation.
    family = re.compile(rf"{re.escape(base)}-(?:free-[0-9]+|paid)")
    items = [row for row in cli.list(base)
             if family.fullmatch(row.get("name", ""))
             or (existing_free_job and row.get("name", "").startswith(base + "-"))]
    matches = [row for row in items if row["name"] == attempt]
    if len(matches) > 1 or any(job["name"] != attempt and job.get("status") not in TERMINAL for job in items):
        raise QueueError("Ambiguous or concurrently active Inspire jobs for this run")
    return validate_job(matches[0], attempt, tier, cli.workspace) if matches else None


def validate_node_count(job, nodes):
    resource = job.get("resource") or {}
    observed = resource.get("nodes")
    if observed is not None and str(observed) != str(nodes):
        raise QueueError(f"Inspire job {job['name']} reports {observed} nodes, expected {nodes}")


def was_reclaimed(cli, name, job):
    def key(value):
        return re.sub(r"[^a-z]", "", str(value).casefold())

    def seconds(value):
        value = str(value or "")
        if value.isdigit():
            stamp = int(value)
            return stamp / 1000 if stamp > 10**12 else stamp
        try:
            return datetime.fromisoformat(value).timestamp()
        except (ValueError, OSError):
            return None

    if key(job.get("sub_status")) in RECLAIMED:
        return True
    finished = seconds(job.get("finished_at"))
    if finished is None:
        return False
    data = cli.call("events", name, "--tail", "50")
    events = data.get("items", [])
    for event in events:
        observed = seconds(event.get("time"))
        if observed is None or abs(finished - observed) > 300:
            continue
        reason = key(event.get("reason"))
        message = str(event.get("message", ""))
        # Inspire records completed preemption as Evict, on the pod or workload.
        # Evict alone can also mean resource pressure, and a prospective event
        # announces intent without proving that the job was actually preempted.
        if reason in {"evict", "preempted"} and PREEMPTION_CONFIRMED.search(message):
            return True
    warnings = [event for event in events if str(event.get("type", "")).casefold() == "warning"]
    if not warnings:
        return False
    latest = warnings[-1]
    reason = key(latest.get("reason"))
    observed = seconds(latest.get("time"))
    return (reason in RECLAIMED and observed is not None and abs(finished - observed) <= 300
            and (reason != "preempted" or "will be preempted" not in str(latest.get("message", "")).casefold()))


def run_queue(args, free, paid, command, cli, *, paid_command=None, now=time.time, sleep=time.sleep, emit=print):
    existing = getattr(args, "existing_free_job", None)
    identity = dict(account=args.account, workspace=args.workspace, name=args.name, nodes=args.nodes,
                    command=command, shm_size=args.shm_size, free=asdict(free), paid=asdict(paid) if paid else None,
                    paid_hours=str(args.paid_hours), paid_max_points=str(args.paid_max_points),
                    paid_nodes=args.paid_nodes, paid_command=paid_command)
    if existing is not None:
        identity["existing_free_job"] = existing
    state = json.loads(args.state.read_text(encoding="utf-8")) if args.state.exists() else None
    adopted_status = None
    if state is None:
        state = dict(identity=identity, stage="paid" if args.start_paid else "free", retry=0, attempted_at=None,
                     queued_at=None, stop_at=None, ran=False, result=None)
        if existing is not None:
            job = find_job(cli, args.name, existing, free, existing_free_job=existing)
            if job is None or job.get("status") not in PENDING | {"RUNNING"}:
                raise QueueError(f"Cannot adopt {existing}: no matching live free job")
            adopted_status = cli.call("status", existing)
            validate_job(adopted_status, existing, free, cli.workspace, detail=True)
            validate_node_count(adopted_status, args.nodes)
            state["attempted_at"] = now()
            save_state(args.state, state)
            emit(f"{existing}: adopting the existing free allocation")
    if state["identity"] != identity:
        raise QueueError("Controller state belongs to a different run or configuration")

    def save():
        save_state(args.state, state)

    def finish(result, name):
        state["result"] = result
        save()
        emit(f"{name}: {result}")
        return 0 if result == "SUCCEEDED" else 1

    def next_attempt(stage, retry):
        state.update(stage=stage, retry=retry, attempted_at=None, queued_at=None, stop_at=None, ran=False)
        save()

    while True:
        is_paid = state["stage"] == "paid"
        tier = paid if is_paid else free
        nodes = args.paid_nodes if is_paid else args.nodes
        launch = paid_command if is_paid and paid_command is not None else command
        name = f"{args.name}-paid" if is_paid else (
            existing if existing and state["retry"] == 0 else f"{args.name}-free-{state['retry']}"
        )
        if state["result"] is not None:
            return finish(state["result"], name)
        if state["attempted_at"] is None:
            if find_job(cli, args.name, name, tier, existing_free_job=existing) is not None:
                raise QueueError(f"{name} already exists without a matching submission intent")
            hours = args.paid_hours if is_paid else None
            if is_paid:
                total = verify_quota(cli, tier, nodes, max_hours=hours, max_points=args.paid_max_points)
                emit(f"{name}: up to {hours:f} hours, estimated at most {total:f} points")
            state["attempted_at"] = now()
            save()
            try:
                cli.call("create", *create_args(tier, name, nodes, launch, hours, shm_size=args.shm_size))
            except QueueError as error:
                emit(f"{name}: {error}. Reconciling this exact name without retrying create.")

        status, adopted_status = adopted_status, None
        if status is None:
            job = find_job(cli, args.name, name, tier, existing_free_job=existing)
            if job is None:
                if now() - state["attempted_at"] >= args.confirm_timeout:
                    raise QueueError(f"Cannot confirm {name}; rerun with the same local state to reconcile")
                sleep(args.poll_seconds)
                continue
            status = cli.call("status", name)
        validate_job(status, name, tier, cli.workspace, detail=True)
        validate_node_count(status, nodes)
        phase = status.get("status")
        if phase == "RUNNING" and (not state["ran"] or state.get("queued_at") is not None):
            state.update(ran=True, queued_at=None)
            save()
            emit(f"{name}: RUNNING")
        if phase in TERMINAL:
            if phase == "SUCCEEDED" or is_paid:
                return finish(phase, name)
            if state["stop_at"] is not None:
                if phase == "CANCELLED" and paid is not None:
                    next_attempt("paid", 0)
                    continue
                return finish("QUEUE_TIMEOUT" if phase == "CANCELLED" else phase, name)
            if was_reclaimed(cli, name, status):
                if state["retry"] < args.free_retries:
                    next_attempt("free", state["retry"] + 1)
                    continue
                if paid is not None:
                    next_attempt("paid", 0)
                    continue
            return finish(phase, name)
        if phase in PENDING and state.get("queued_at") is None:
            state["queued_at"] = now() if state["ran"] else state["attempted_at"]
            save()
        if state["stop_at"] is not None:
            if now() - state["stop_at"] >= args.confirm_timeout:
                raise QueueError(f"No terminal status for {name} after stop; replacement is blocked")
        elif phase in PENDING and now() - state["queued_at"] >= args.queue_seconds:
            state["stop_at"] = now()
            save()
            try:
                cli.call("stop", name)
            except QueueError:
                emit(f"{name}: stop unconfirmed. Waiting for terminal status before any replacement.")
        elif phase not in PENDING | {"RUNNING"}:
            raise QueueError(f"Unrecognized status for {name}: {phase}")
        sleep(args.poll_seconds)


def shared_path(value):
    path = PurePosixPath(value)
    if not path.is_relative_to(SHARED_ROOT) or ".." in path.parts:
        raise argparse.ArgumentTypeError(f"expected an absolute path under {SHARED_ROOT}")
    return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", default="sii")
    parser.add_argument("--workspace", default=WORKSPACE)
    parser.add_argument("--name", required=True, help="run-specific job name prefix")
    parser.add_argument("--existing-free-job", help="monitor an existing free job instead of submitting the first attempt")
    parser.add_argument("--nodes", type=int, default=8)
    parser.add_argument("--shm-size", type=int, default=64, help="NCCL shared memory per instance, in GiB")
    parser.add_argument("--code-dir", required=True, type=shared_path)
    parser.add_argument("--run-dir", required=True, type=shared_path)
    parser.add_argument("--command", required=True, help="remote job entrypoint; receives JIEQI_RUN_DIR")
    parser.add_argument("--state", required=True, type=Path, help="local state file; reuse it when resuming")
    parser.add_argument("--queue-seconds", type=int, default=1800)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--confirm-timeout", type=int, default=300)
    parser.add_argument("--free-retries", type=int, default=1)
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--start-paid", action="store_true", help="skip the free attempt when its shortage is already verified")
    parser.add_argument("--paid-nodes", type=int, help="node count for paid fallback, defaults to --nodes")
    parser.add_argument("--paid-command", help="remote entrypoint for the paid topology")
    parser.add_argument("--paid-hours", type=positive_decimal)
    parser.add_argument("--paid-max-points", type=positive_decimal)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--dry-run", action="store_true", help="print the command plan without calling Inspire (default)")
    for tier in ("free", "paid"):
        for field in ("project", "group", "quota", "image"):
            parser.add_argument(f"--{tier}-{field}", required=tier == "free")
        parser.add_argument(f"--{tier}-priority", type=int, default=1 if tier == "free" else 4)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", args.name):
        parser.error("Use a unique 1–40-character ASCII job prefix")
    if args.existing_free_job is not None:
        prefix = args.name + "-"
        suffix = args.existing_free_job.removeprefix(prefix)
        retry_suffix = re.fullmatch(r"free-([1-9][0-9]*)", suffix)
        if (args.start_paid or not args.existing_free_job.startswith(prefix) or not re.fullmatch(r"[A-Za-z0-9_-]+", suffix)
                or suffix == "paid" or (retry_suffix and int(retry_suffix[1]) <= args.free_retries)):
            parser.error("--existing-free-job must use the job prefix, cannot use a reserved retry or paid name, and cannot start paid")
    if min(args.nodes, args.shm_size, args.queue_seconds, args.poll_seconds, args.confirm_timeout) < 1 or args.free_retries < 0:
        parser.error("Nodes, shared memory and time limits must be positive; retries must be nonnegative")
    if args.allow_paid and (args.paid_hours is None or args.paid_max_points is None
                           or not Decimal("0.001") <= args.paid_hours <= 24 * 24):
        parser.error("Paid fallback requires --paid-hours from 0.001 to 576 and --paid-max-points")
    if args.start_paid and not args.allow_paid:
        parser.error("--start-paid requires --allow-paid and its budget limits")
    if args.paid_nodes is None:
        args.paid_nodes = args.nodes
    if args.paid_nodes < 1 or (args.allow_paid and args.paid_nodes != args.nodes and not args.paid_command):
        parser.error("A different paid topology requires a positive --paid-nodes and --paid-command")

    def config(tier):
        fields = {key: getattr(args, f"{tier}_{key}") for key in ("project", "group", "quota", "image", "priority")}
        if not all(fields.values()) or not re.fullmatch(r"8,[1-9][0-9]*,[1-9][0-9]*", fields["quota"]):
            parser.error(f"{tier} tier requires project, group, image and an exact full 8-GPU quota")
        if not 1 <= fields["priority"] <= 10:
            parser.error(f"{tier} priority must be between 1 and 10")
        if args.shm_size > int(fields["quota"].rsplit(",", 1)[1]):
            parser.error(f"Shared memory must fit the {tier} instance's memory quota")
        return Tier(**fields)

    free, paid = config("free"), config("paid") if args.allow_paid else None
    context = f"cd {shlex.quote(args.code_dir)} && export JIEQI_RUN_DIR={shlex.quote(args.run_dir)} && "
    command = context + shlex.join(("exec", "bash", "-lc", args.command))
    paid_command = context + shlex.join(("exec", "bash", "-lc", args.paid_command)) if args.paid_command else None
    cli = Inspire(args.account, args.workspace)
    if not args.submit:
        prefix = ["inspire", "--account", args.account, "--json", "job", "create", "--workspace", args.workspace]
        if args.existing_free_job is not None:
            plan = {"existing_free_job": args.existing_free_job}
            if args.free_retries:
                plan["free_retry"] = prefix + create_args(free, args.name + "-free-1", args.nodes, command,
                                                          shm_size=args.shm_size)
        else:
            plan = {"free": prefix + create_args(free, args.name + "-free-0", args.nodes, command,
                                                  shm_size=args.shm_size)}
        if paid:
            plan["paid"] = prefix + create_args(paid, args.name + "-paid", args.paid_nodes, paid_command or command, args.paid_hours,
                                                shm_size=args.shm_size)
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    try:
        with controller_lock(args.account, args.workspace, args.name):
            return run_queue(args, free, paid, command, cli, paid_command=paid_command,
                             emit=lambda line: print(line, flush=True))
    except (QueueError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
