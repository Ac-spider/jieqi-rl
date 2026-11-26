"""Schedule independent, preemptible Inspire Jieqi actor jobs in public LOW."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import time

if __package__:
    from .inspire_jieqi_actor import MAX_COHORTS_PER_VERSION
    from .inspire_jieqi_capacity import FREE_PROJECT, GROUPS, IMAGE, Platform, _rows
    from .inspire_jieqi_queue import (
        PENDING, QueueError, TERMINAL, Tier, WORKSPACE, controller_lock, create_args, save_state, shared_path,
        validate_job, was_reclaimed,
    )
else:
    from inspire_jieqi_actor import MAX_COHORTS_PER_VERSION
    from inspire_jieqi_capacity import FREE_PROJECT, GROUPS, IMAGE, Platform, _rows
    from inspire_jieqi_queue import (
        PENDING, QueueError, TERMINAL, Tier, WORKSPACE, controller_lock, create_args, save_state, shared_path,
        validate_job, was_reclaimed,
    )


SHAPES = (1, 2, 4, 8)
MAX_GPUS = 64
ACTOR_SEARCH_OVERRIDES = dict(
    az_simulations=12, az_gumbel_candidates=3, az_max_simulations=None,
    az_reanalysis_candidates=None, az_reanalysis_simulations=None,
)
ROLLOUT_PROFILE_FIELDS = {"code", "games", "inference_batch", "cohorts_per_version", "search_cpu_workers",
                          "extra_train_flags"}
LOW_PRIORITY = 1
EFFECTIVE_LOW = 11
ACTOR_END = TERMINAL | {"CANCELED", "STOPPED", "COMPLETED"}
CANCELLED = {"CANCELLED", "CANCELED", "STOPPED"}
RUNTIME_LIMIT = {"deadlineexceeded", "maxtimeexceeded", "runtimelimitexceeded", "jobtimeout"}
NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
GPU_FAULT_WINDOW = 3600
GPU_FAULT_RETRIES = 3
GPU_FAULT_BACKOFF = 60
EXCEPTION_LINE = re.compile(
    r"^(?:\[[^\]\r\n]+\]:\s*)?(?P<kind>(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception)):\s*(?P<message>.*)$"
)
WORKER_EXIT = re.compile(r"Actor worker [0-9]+ exited with status -?[0-9]+")
RECOVERABLE_CUDA_FAULTS = {"cuda error: invalid program counter": "cuda_invalid_program_counter"}


def gpu_runtime_fault(logs):
    """Classify specific unhandled CUDA failures without retaining log content."""
    fault = None
    for entry in logs:
        if not isinstance(entry, dict):
            continue
        message = next((entry.get(key) for key in ("message", "log", "content") if entry.get(key)), None)
        if not isinstance(message, str):
            continue
        for line in message.splitlines():
            match = EXCEPTION_LINE.fullmatch(line.strip())
            if match is None:
                continue
            kind = match["kind"].rsplit(".", maxsplit=1)[-1]
            detail = match["message"].strip()
            if kind == "RuntimeError" and WORKER_EXIT.fullmatch(detail):
                continue  # The supervisor repeats the failing worker's nonzero exit.
            current = RECOVERABLE_CUDA_FAULTS.get(detail.casefold().removesuffix("."))
            if kind not in {"RuntimeError", "AcceleratorError", "CUDAError"} or current is None:
                return "application_error"  # A separate application error takes precedence.
            fault = current
    return fault


def quota_parts(quota):
    match = re.fullmatch(r"([1248]),([1-9][0-9]*),([1-9][0-9]*)", quota or "")
    if match:
        return tuple(map(int, match.groups()))
    return None


def select_offer(group, rows, *, total_remaining, quota_headroom, full_free, retry_max, search_cpu_workers=1):
    supported = {}
    for row in rows:
        parts = quota_parts(row.get("quota"))
        levels = row.get("allowed_priority_levels")
        if (
            parts is not None and parts[1] >= parts[0] * search_cpu_workers
            and row.get("workspace") == WORKSPACE and row.get("compute_group") == group
            and GROUPS[group][0] in str(row.get("gpu_type", "")).upper()
            and isinstance(levels, list) and (not levels or "low" in levels)
        ):
            size = parts[0]
            if size in supported:
                raise QueueError(f"Inspire returned ambiguous {size}-GPU shapes for {group}")
            supported[size] = row["quota"]

    # Guaranteed quota reports do not describe scattered idle devices. One
    # pending job per group probes partial placement, even when quota is zero.
    upper = 8 if full_free > 0 and quota_headroom >= 8 else min(4, max(1, quota_headroom))
    return next(((size, supported[size]) for size in reversed(SHAPES)
                 if size <= min(total_remaining, retry_max, upper) and size in supported), None)


def process_shape(job, entry, workspace):
    tier = Tier(FREE_PROJECT, entry["group"], entry["quota"], IMAGE, LOW_PRIORITY)
    validate_job(job, entry["name"], tier, workspace, detail=True)
    gpus, cpus, memory = quota_parts(entry["quota"])
    resource = job.get("resource") or {}
    if (
        job.get("priority") != EFFECTIVE_LOW
        or (resource.get("gpu"), resource.get("cpu"), resource.get("memory_gib"), resource.get("nodes"))
        != (gpus, cpus, memory, 1)
    ):
        raise QueueError(f"Actor {entry['name']} does not match its public LOW scheduling intent")
    return job


def learner_name(args):
    if args.learner_state is not None:
        try:
            saved = json.loads(args.learner_state.read_text(encoding="utf-8"))
        except FileNotFoundError:
            saved = None
        if saved is not None:
            if not isinstance(saved, dict) or not isinstance(saved.get("identity"), dict):
                raise QueueError("Learner state has an invalid identity")
            identity = saved["identity"]
            if (
                identity.get("run_dir") != args.run_dir or identity.get("account") != args.account
                or identity.get("target_iteration", args.target_iteration) != args.target_iteration
            ):
                raise QueueError("Learner state belongs to a different Inspire run, account or target")
            active = saved.get("active") or {}
            if not isinstance(active, dict):
                raise QueueError("Learner state has invalid active job metadata")
            if active.get("name"):
                if not NAME.fullmatch(active["name"]):
                    raise QueueError("Learner state does not contain a valid exact job name")
                return active["name"], active.get("project")
    return args.learner_job, None


def learner_phase(args, platform):
    name, project = learner_name(args)
    if name is None:
        return None
    matching = [job for job in platform.list(name) if job.get("name") == name]
    if len(matching) > 1:
        raise QueueError("The configured learner name matches multiple jobs")
    if not matching:
        return None
    job = matching[0]
    if job.get("workspace") != WORKSPACE or (project and job.get("project") != project):
        raise QueueError("The learner does not match its recorded workspace or project")
    return job.get("status")


def actor_command(args, entry):
    bundle = PurePosixPath(args.code_dir)
    command = [
        "env", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1", "PYTHONDONTWRITEBYTECODE=1",
        "python", "-u", "-m", "scripts.inspire_jieqi_actor",
        "--run-dir", args.run_dir, "--target-iteration", str(args.target_iteration),
        "--gpus-per-node", str(entry["gpus"]), "--first-shard-id", str(entry["first_id"]),
        "--referee-root", str(bundle / "jqe"), "--games-per-gpu", str(args.games_per_gpu),
        "--inference-batch", str(args.inference_batch),
    ]
    cohorts = getattr(args, "cohorts_per_version", 1)
    if cohorts > 1:
        command.extend(("--cohorts-per-version", str(cohorts)))
    cpu_workers = getattr(args, "search_cpu_workers", 1)
    upgrade, critic_aux = getattr(args, "az_upgrade", False), getattr(args, "critic_aux", False)
    extra = shlex.split(getattr(args, "extra_train_flags", None) or "")
    if upgrade or critic_aux or cpu_workers > 1 or extra:
        command.append("--")
    if cpu_workers > 1:
        command.extend(("--search-cpu-workers", str(cpu_workers)))
    if critic_aux:
        command.append("--critic-aux")
    if upgrade:
        command.append("--az-upgrade")
        for name, default in ACTOR_SEARCH_OVERRIDES.items():
            value = getattr(args, name, default)
            if value is not None:
                command.extend((f"--{name.replace('_', '-')}", str(value)))
    command.extend(extra)
    return f"cd -- {shlex.quote(str(bundle / 'repo'))} && exec {shlex.join(command)}"


class ActorPlatform(Platform):
    def __init__(self, account):
        super().__init__(account, "")

    def verify_free(self):
        projects = _rows(self._json("project", "list", "--all"))
        matches = [row for row in projects if row.get("name") == FREE_PROJECT]
        if len(matches) != 1 or matches[0].get("priority") != "LOW":
            raise QueueError("Could not verify the exact public LOW actor project")
        images = _rows(self._json("image", "list", "--workspace", WORKSPACE, "--source", "official",
                                 "--keyword", IMAGE, "--all"))
        matches = [row for row in images if row.get("name") == IMAGE and row.get("visibility") == "official"
                   and row.get("status") in {"SUCCESS", "READY"}]
        if len(matches) != 1:
            raise QueueError("Could not verify the official actor image")


class ActorPool:
    def __init__(self, args, platform, *, now=time.time):
        if type(args.max_gpus) is not int or not 1 <= args.max_gpus <= MAX_GPUS:
            raise QueueError("Actor GPU capacity must be in [1, 64]")
        self.args = args
        self.platform = platform
        self.now = now
        self.search_cpu_workers = getattr(args, "search_cpu_workers", 1)
        suffix = hashlib.sha256(args.run_dir.encode()).hexdigest()[:12]
        self.prefix = f"jieqi-actors-{suffix}"
        self.identity = dict(
            account=args.account, workspace=WORKSPACE, project=FREE_PROJECT, image=IMAGE, run=args.run_dir,
            code=args.code_dir, target=args.target_iteration, first_id=args.first_shard_id,
            games=args.games_per_gpu, inference_batch=args.inference_batch,
        )
        for field in ("cohorts_per_version", "search_cpu_workers"):
            value = getattr(args, field, 1)
            if value != 1:
                self.identity[field] = value
        if getattr(args, "az_upgrade", False):
            self.identity["az_upgrade"] = True
            for name, default in ACTOR_SEARCH_OVERRIDES.items():
                value = getattr(args, name, default)
                if value != default:
                    self.identity[name] = value
        if getattr(args, "critic_aux", False):
            self.identity["critic_aux"] = True
        if getattr(args, "extra_train_flags", ""):
            self.identity["extra_train_flags"] = args.extra_train_flags
        adopt_profile = getattr(args, "adopt_rollout_profile", False)
        if adopt_profile and (not args.submit or not args.state.is_file()):
            raise QueueError("Adopting a rollout profile requires --submit and an existing actor ledger")
        if args.state.is_file():
            self.state = json.loads(args.state.read_text(encoding="utf-8"))
            previous = self.state.get("identity")
            if self.state.get("version") != 1 or not isinstance(previous, dict):
                raise QueueError("Actor state belongs to a different run or source configuration")
            if previous != self.identity:
                changes = previous.keys() ^ self.identity.keys()
                changes |= {field for field in previous.keys() & self.identity.keys()
                            if previous[field] != self.identity[field]}
                if not adopt_profile or not changes <= ROLLOUT_PROFILE_FIELDS:
                    raise QueueError("Actor state belongs to a different run or source configuration")
        else:
            self.state = dict(version=1, identity=self.identity, next_id=args.first_shard_id, jobs=[],
                              probes={}, halted=None)
        self._validate_reservations()
        if self.state["identity"] != self.identity:
            # The CLI holds the run's controller lock. Commit the new profile
            # before it can reserve any GPUs, leaving every earlier job intact.
            self.state["identity"] = self.identity
            self.save()

    def _validate_reservations(self):
        cursor = self.args.first_shard_id
        for entry in self.state["jobs"]:
            parts = quota_parts(entry.get("quota"))
            if (
                parts is None or entry.get("first_id") != cursor or entry.get("name") != f"{self.prefix}-{cursor}"
                or entry.get("gpus") != parts[0] or entry.get("group") not in GROUPS
            ):
                raise QueueError("Actor state has malformed or overlapping shard reservations")
            cursor += parts[0]
        if cursor != self.state["next_id"]:
            raise QueueError("Actor state cursor does not follow its saved shard reservations")

    def save(self):
        if self.args.submit:
            save_state(self.args.state, self.state)

    def _detail(self, entry):
        return process_shape(self.platform.call("status", entry["name"]), entry, WORKSPACE)

    def _verify_gpu_fault(self, entry, now):
        first = entry.setdefault("failure_seen_at", now)
        try:
            data = self.platform.call("logs", entry["name"], "--tail", "100")
        except QueueError:
            data = {}
        logs = data.get("logs")
        fault = gpu_runtime_fault(logs) if isinstance(logs, list) else None
        if fault == "application_error":
            return None
        if fault is not None:
            return fault
        return "pending" if now - first < self.args.confirm_seconds else None

    def _cool_down_group(self, entry, now):
        faults = self.state.setdefault("gpu_faults", {})
        group = entry["group"]
        recent = [stamp for stamp in faults.get(group, {}).get("times", ()) if now - stamp < GPU_FAULT_WINDOW]
        recent.append(now)
        count = len(recent)
        until = now + GPU_FAULT_BACKOFF * 2 ** min(count - 1, GPU_FAULT_RETRIES - 1)
        if count > GPU_FAULT_RETRIES:
            until = max(until, recent[-(GPU_FAULT_RETRIES + 1)] + GPU_FAULT_WINDOW)
        faults[group] = {"times": recent[-(GPU_FAULT_RETRIES + 1):], "until": until}

    def _finish(self, entry, job, now):
        phase = job["status"]
        reason = re.sub(r"[^a-z]", "", str(job.get("sub_status") or "").casefold())
        if phase in {"SUCCEEDED", "COMPLETED"}:
            self.state["halted"] = "actor reached its configured training target"
        elif entry["stop_at"] is not None and phase in CANCELLED and not entry["ran"]:
            self.state["probes"][entry["group"]] = {
                "upper": max(1, entry["gpus"] // 2),
                "until": now + self.args.queue_seconds if entry["gpus"] == 1 else None,
            }
        elif reason not in RUNTIME_LIMIT and not was_reclaimed(self.platform, entry["name"], job):
            fault = self._verify_gpu_fault(entry, now) if phase == "FAILED" else None
            if fault == "pending":
                entry["status"] = "FAILURE_UNCONFIRMED"
                self.save()
                return
            if fault is None:
                self.state["halted"] = (
                    f"actor {entry['name']} ended without confirmed preemption, runtime limit, or recoverable GPU fault"
                )
            else:
                entry["runtime_fault"] = fault
                self._cool_down_group(entry, now)
        entry["status"] = phase
        entry["terminal"] = True
        self.save()

    def reconcile(self, now):
        jobs = self.state["jobs"]
        known = {entry["name"]: entry for entry in jobs}
        if len(known) != len(jobs):
            raise QueueError("Actor state contains duplicate reservations")
        observed = {}
        for job in self.platform.list(self.prefix):
            name = job.get("name", "")
            if not name.startswith(self.prefix + "-"):
                continue
            if name not in known or name in observed:
                raise QueueError("Unrecorded or ambiguous Inspire actor job, no mutations attempted")
            entry = known[name]
            validate_job(job, name, Tier(FREE_PROJECT, entry["group"], entry["quota"], IMAGE, LOW_PRIORITY), WORKSPACE)
            observed[name] = job

        for name, entry in known.items():
            job = observed.get(name)
            phase = job and job.get("status")
            if entry["terminal"]:
                if phase and phase not in ACTOR_END:
                    raise QueueError(f"Previously terminal actor {name} is listed as active")
                continue
            if not phase:
                # Neither a lost response nor absence in the eventual-consistency
                # job list proves the job never ran. Keep its GPU/ID reservation.
                if entry["verified"]:
                    entry["status"] = "MISSING_UNCONFIRMED"
                    self.save()
                continue
            if not entry["verified"] or entry["status"] == "MISSING_UNCONFIRMED" or phase in ACTOR_END:
                job = self._detail(entry)
                phase = job.get("status")
                entry["verified"] = True
            entry["status"] = phase
            if phase == "RUNNING":
                entry["ran"] = True
                entry["queued_at"] = None
            elif phase in PENDING and entry["queued_at"] is None:
                entry["queued_at"] = entry["created_at"] if not entry["ran"] else now
            if phase in ACTOR_END:
                self._finish(entry, job, now)
            else:
                self.save()

    def _expired_pending(self, entry, now):
        if (
            entry["status"] in PENDING and entry["stop_at"] is None and entry["queued_at"] is not None
            and (self.state["halted"] is not None or now - entry["queued_at"] >= self.args.queue_seconds)
        ):
            job = self._detail(entry)
            if job.get("status") in PENDING:
                if self.args.submit:
                    entry["stop_at"] = now
                    self.save()
                    try:
                        self.platform.call("stop", entry["name"])
                    except QueueError:
                        return "pending stop unconfirmed"
                return "pending queue deadline"
        return None

    def _submit(self, group, gpus, quota, now):
        first_id = self.state["next_id"]
        entry = dict(
            name=f"{self.prefix}-{first_id}", group=group, quota=quota, gpus=gpus, first_id=first_id,
            created_at=now, queued_at=None, stop_at=None,
            status="CREATE_UNCONFIRMED", terminal=False, verified=False, ran=False,
        )
        self.state["next_id"] += gpus
        self.state["jobs"].append(entry)
        if not self.args.submit:
            return entry["name"], "plan"
        self.save()
        tier = Tier(FREE_PROJECT, group, quota, IMAGE, LOW_PRIORITY)
        try:
            self.platform.call("create", *create_args(
                tier, entry["name"], 1, actor_command(self.args, entry), self.args.max_job_hours,
                shm_size=min(64, quota_parts(quota)[2]),
            ))
        except QueueError:
            return entry["name"], "create unconfirmed"
        return entry["name"], "submitted"

    def tick(self):
        now = self.now()
        self.reconcile(now)
        active = [entry for entry in self.state["jobs"] if not entry["terminal"]]
        held = sum(entry["gpus"] for entry in active)
        if held > MAX_GPUS:
            raise QueueError("Saved actor reservations exceed the absolute GPU cap")
        phase = learner_phase(self.args, self.platform)
        if phase in {"SUCCEEDED", "COMPLETED"} and not self.state["halted"]:
            self.state["halted"] = "learner reached its configured training target"
            self.save()
        proposals = []
        notices = []
        for entry in active:
            name = entry["name"]
            if entry["status"] == "CREATE_UNCONFIRMED" and now - entry["created_at"] >= self.args.confirm_seconds:
                notices.append([name, "create still unconfirmed; reserved"])
            if entry["stop_at"] is not None and now - entry["stop_at"] >= self.args.confirm_seconds:
                notices.append([name, "stop still unconfirmed; reserved"])
            if entry["status"] == "FAILURE_UNCONFIRMED":
                notices.append([name, "terminal failure evidence unavailable; reserved"])
            event = self._expired_pending(entry, now)
            if event:
                notices.append([name, event])

        cooldowns = {group: entry["until"] for group, entry in self.state.get("gpu_faults", {}).items()
                     if entry["until"] > now}
        running = phase == "RUNNING"
        left = self.args.max_gpus - held
        if running and not self.state["halted"] and left > 0:
            blocked = {
                entry["group"] for entry in active
                if entry["status"] != "RUNNING" or entry["stop_at"] is not None
            }
            availability = {}
            for row in _rows(self.platform.availability()):
                group = row.get("compute_group")
                if group not in GROUPS:
                    continue
                if (
                    group in availability or row.get("workspace") != WORKSPACE
                    or GROUPS[group][0] not in str(row.get("gpu_type", "")).upper()
                    or type(row.get("available_gpus")) is not int or type(row.get("full_free_nodes")) is not int
                    or row["full_free_nodes"] < 0
                ):
                    raise QueueError("Inspire actor availability is ambiguous")
                availability[group] = row

            verified = False
            for group, row in sorted(availability.items(), key=lambda pair: (
                pair[1]["full_free_nodes"], pair[1]["available_gpus"], pair[0],
            ), reverse=True):
                if group in blocked or group in cooldowns or left <= 0:
                    continue
                probe = self.state["probes"].get(group, {})
                until = probe.get("until")
                if until and now < until:
                    continue
                retry_max = probe.get("upper", 8) if until is None else 8
                offer = select_offer(
                    group, _rows(self.platform.call("quota", "--group", group, "--all")),
                    total_remaining=left, quota_headroom=row["available_gpus"],
                    full_free=row["full_free_nodes"], retry_max=retry_max,
                    search_cpu_workers=self.search_cpu_workers,
                )
                if offer is None:
                    continue
                if not verified:
                    self.platform.verify_free()
                    verified = True
                gpus, quota = offer
                name, action = self._submit(group, gpus, quota, now)
                proposals.append(dict(name=name, group=group, gpus=gpus, action=action))
                left -= gpus

        live = [entry for entry in self.state["jobs"] if not entry["terminal"]]
        return dict(
            learner_running=running, learner_phase=phase,
            held_gpus=sum(entry["gpus"] for entry in live) if self.args.submit else held,
            running_gpus=sum(entry["gpus"] for entry in live if entry["status"] == "RUNNING"),
            max_gpus=self.args.max_gpus, halted=self.state["halted"],
            draining=bool(self.state["halted"]) and any(
                entry["status"] != "RUNNING" or entry["stop_at"] is not None for entry in live
            ),
            launches=proposals, notices=notices, gpu_fault_cooldowns=cooldowns,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", default="sii")
    parser.add_argument("--learner-state", type=Path, help="durable state of the capacity watcher for this run")
    parser.add_argument("--learner-job", help="exact active learner name while watcher state has yet to be created")
    parser.add_argument("--state", type=Path, required=True, help="local durable actor reservations")
    parser.add_argument("--run-dir", type=shared_path, required=True)
    parser.add_argument("--code-dir", type=shared_path, required=True)
    parser.add_argument("--target-iteration", type=int, required=True)
    for name, default in dict(
        max_gpus=64, first_shard_id=10000, games_per_gpu=16, inference_batch=64, search_cpu_workers=1,
        poll_seconds=30, queue_seconds=180, confirm_seconds=300, max_job_hours=4,
    ).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    parser.add_argument("--cohorts-per-version", type=int, choices=range(1, MAX_COHORTS_PER_VERSION + 1), default=1)
    parser.add_argument("--adopt-rollout-profile", action="store_true",
                        help="apply new actor launch settings to an existing ledger while keeping all reservations")
    parser.add_argument("--submit", action="store_true", help="permit writes to local state and public LOW actor jobs")
    parser.add_argument("--az-upgrade", action="store_true", help="use the learner's tactical AlphaZero setup")
    parser.add_argument("--extra-train-flags", default="",
                        help="further trainer flags for actor collection, as one shell-quoted string")
    parser.add_argument("--critic-aux", action="store_true", help="record targets for the learner's auxiliary critic")
    for name, default in ACTOR_SEARCH_OVERRIDES.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    parser.add_argument("--once", action="store_true", help="perform a single controller poll")
    args = parser.parse_args(argv)
    if not (args.learner_state or args.learner_job) or (args.learner_job and not NAME.fullmatch(args.learner_job)):
        parser.error("Specify a learner-state path or one exact learner job name")
    if not 1 <= args.max_gpus <= MAX_GPUS or args.first_shard_id < 10000:
        parser.error("Actor GPU capacity must be in [1, 64] and shard IDs begin at 10000 or above")
    if (
        min(args.target_iteration, args.games_per_gpu, args.inference_batch, args.queue_seconds, args.confirm_seconds) < 1
        or args.search_cpu_workers < 1 or args.poll_seconds < 5 or not 1 <= args.max_job_hours <= 24
    ):
        parser.error("Invalid actor size, intervals or runtime")
    if args.adopt_rollout_profile and not args.submit:
        parser.error("--adopt-rollout-profile requires --submit")
    if args.learner_state and args.state.resolve() == args.learner_state.resolve():
        parser.error("Actor state must be separate from the learner state")
    platform = ActorPlatform(args.account)
    if not args.submit:
        print(json.dumps(ActorPool(args, platform).tick(), ensure_ascii=False), flush=True)
        return
    with controller_lock(args.account, WORKSPACE, "actors:" + args.run_dir):
        pool = ActorPool(args, platform)
        while True:
            try:
                record = pool.tick()
                print(json.dumps(record, ensure_ascii=False), flush=True)
                if args.once or (record["halted"] is not None and not record["draining"]):
                    return
            except (QueueError, OSError, ValueError) as error:
                if args.once:
                    raise
                print(json.dumps({"actor_pool_error": str(error)}, ensure_ascii=False), flush=True)
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
