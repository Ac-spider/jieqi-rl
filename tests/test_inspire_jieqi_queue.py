from decimal import Decimal
import json
from types import SimpleNamespace

import pytest

from scripts import inspire_jieqi_queue as queue
from scripts.inspire_jieqi_queue import QueueError, Tier, run_queue


FREE = Tier("free", "free-l40s", "8,64,512", "image", 1)
PAID = Tier("paid", "paid-l40s", "8,64,512", "image", 4)


def test_platform_reads_recover_from_transient_errors_without_retrying_mutations(monkeypatch):
    calls = []

    def request(operation, _command):
        calls.append(operation)
        if calls != ["status", "status"]:
            raise QueueError("network interruption")
        return {"status": "RUNNING"}

    monkeypatch.setattr(queue.Inspire, "_request", staticmethod(request))
    monkeypatch.setattr(queue.time, "sleep", lambda _: None)
    client = queue.Inspire("test", "workspace")
    assert client.call("status", "job") == {"status": "RUNNING"}
    with pytest.raises(QueueError, match="network interruption"):
        client.call("create", "job")
    assert calls == ["status", "status", "create"]


class Platform:
    workspace = "workspace"

    def __init__(self, statuses, *, price=2, budget=1000, ambiguous=False, disappears=False, events=()):
        self.statuses = {name: iter(values) for name, values in statuses.items()}
        self.price = price
        self.budget = budget
        self.ambiguous = ambiguous
        self.disappears = disappears
        self.events = events
        self.jobs = {}
        self.mutations = []
        self.timestamp = 0

    def list(self, name):
        return list(self.jobs.values())

    def call(self, verb, *args):
        if verb == "quota":
            return {"items": [{"compute_group": args[1], "quota": FREE.quota, "gpu_type": "NVIDIA L40S (45GB)",
                                "points_per_hour": self.price}]}
        if verb == "projects":
            return {"items": [{"name": "paid", "my_remaining_budget": self.budget}]}
        if verb == "create":
            opts = {name: args[args.index(name) + 1] for name in ("--name", "--project", "--group", "--nodes")}
            name = opts["--name"]
            self.mutations.append((verb, name, args))
            assert all(job["status"] in {"FAILED", "SUCCEEDED", "CANCELLED"} for job in self.jobs.values())
            if not self.disappears:
                self.jobs[name] = dict(name=name, status="PENDING", workspace=self.workspace,
                                       project=opts["--project"], compute_group=opts["--group"])
            if self.ambiguous:
                raise QueueError("ambiguous create response")
            return {"name": name, "status": "created"}
        if verb == "status":
            name = args[0]
            job = self.jobs[name]
            status = next(self.statuses[name], {})
            self.jobs[name] = {**job, **status}
            return {key: value for key, value in self.jobs[name].items() if key != "workspace"}
        if verb == "stop":
            self.mutations.append((verb, args[0], args))
            self.stopped_at = self.timestamp
            return {"name": args[0], "status": "stopped"}
        if verb == "events":
            return {"items": list(self.events)}
        raise AssertionError(verb)

    def sleep(self, duration):
        self.timestamp += duration


def controller(tmp_path, platform, *, paid=PAID, hours=Decimal("2"), cap=Decimal("100"), paid_nodes=8,
               paid_command=None, start_paid=False, existing_free_job=None, free_retries=1):
    args = SimpleNamespace(state=tmp_path / "state.json", account="sii", workspace=platform.workspace,
                           name="train", nodes=8, paid_nodes=paid_nodes, shm_size=64, paid_hours=hours, paid_max_points=cap,
                           confirm_timeout=5, queue_seconds=2, poll_seconds=1, free_retries=free_retries,
                           start_paid=start_paid, existing_free_job=existing_free_job)
    return run_queue(args, FREE, paid, "bash train.sh", platform, paid_command=paid_command, now=lambda: platform.timestamp,
                     sleep=platform.sleep, emit=lambda _: None)


def test_paid_fallback_prices_and_launches_two_nodes_even_when_free_uses_eight(tmp_path):
    platform = Platform({
        "train-free-0": ({"status": "PENDING"},) * 4 + ({"status": "CANCELLED"},),
        "train-paid": ({"status": "RUNNING"}, {"status": "SUCCEEDED"}),
    })
    assert controller(tmp_path, platform, cap=Decimal("10"), paid_nodes=2, paid_command="bash train.sh --nodes 2") == 0
    free, paid = platform.mutations[0][2], platform.mutations[-1][2]
    assert free[free.index("--nodes") + 1] == "8"
    assert paid[paid.index("--nodes") + 1] == "2"
    assert paid[paid.index("--command") + 1] == "bash train.sh --nodes 2"


def test_already_confirmed_free_shortage_can_start_only_the_capped_paid_job(tmp_path):
    platform = Platform({"train-paid": ({"status": "RUNNING"}, {"status": "SUCCEEDED"})})
    assert controller(tmp_path, platform, paid_nodes=2, paid_command="bash train.sh --nodes 2", start_paid=True) == 0
    assert [(verb, name) for verb, name, _ in platform.mutations] == [("create", "train-paid")]


def test_fallback_waits_for_terminal_stop_and_creates_only_one_bounded_paid_job(tmp_path):
    platform = Platform({
        "train-free-0": ({"status": "PENDING"},) * 4 + ({"status": "CANCELLED"},),
        "train-paid": ({"status": "RUNNING"}, {"status": "FAILED", "sub_status": "Preempted"}),
    })
    assert controller(tmp_path, platform) == 1
    assert [(verb, name) for verb, name, _ in platform.mutations] == [
        ("create", "train-free-0"), ("stop", "train-free-0"), ("create", "train-paid"),
    ]
    request = platform.mutations[-1][2]
    assert request[request.index("--max-time") + 1] == "2"
    assert request[request.index("--nodes") + 1] == "8"
    assert request[request.index("--shm-size") + 1] == "64"
    assert "--no-auto-fault-tolerance" in request


def test_stop_ack_without_terminal_status_blocks_replacement(tmp_path):
    platform = Platform({"train-free-0": ({"status": "PENDING"},)})
    for _ in range(2):
        with pytest.raises(QueueError, match="No terminal status"):
            controller(tmp_path, platform)
    assert [(verb, name) for verb, name, _ in platform.mutations] == [
        ("create", "train-free-0"), ("stop", "train-free-0"),
    ]


@pytest.mark.parametrize("budget,cap", [(1000, Decimal("31.9")), (31.9, Decimal("100"))])
def test_paid_fallback_is_blocked_by_cap_or_budget(tmp_path, budget, cap):
    platform = Platform({"train-free-0": ({"status": "QUEUING"},) * 3 + ({"status": "CANCELLED"},)}, budget=budget)
    with pytest.raises(QueueError, match="estimated|exceeds"):
        controller(tmp_path, platform, cap=cap)
    assert [(verb, name) for verb, name, _ in platform.mutations] == [
        ("create", "train-free-0"), ("stop", "train-free-0"),
    ]


def test_ambiguous_create_reconciles_exact_name_or_fails_without_duplicate(tmp_path):
    platform = Platform({"train-free-0": ({"status": "SUCCEEDED"},)}, ambiguous=True)
    assert controller(tmp_path, platform, paid=None) == 0
    assert len(platform.mutations) == 1
    assert controller(tmp_path, platform, paid=None) == 0
    assert len(platform.mutations) == 1


def test_missing_ambiguous_submission_remains_blocked_across_controller_restart(tmp_path):
    platform = Platform({}, ambiguous=True, disappears=True)
    for _ in range(2):
        with pytest.raises(QueueError, match="Cannot confirm train-free-0"):
            controller(tmp_path, platform)
    assert len(platform.mutations) == 1
    assert json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["attempted_at"] == 0


def test_generic_failure_stops_and_verified_preemption_can_retry_once(tmp_path):
    failed = Platform({"train-free-0": ({"status": "FAILED"},)})
    assert controller(tmp_path / "failed", failed) == 1
    assert len(failed.mutations) == 1

    preempted = Platform({
        "train-free-0": ({"status": "FAILED", "sub_status": "Preempted"},),
        "train-free-1": ({"status": "SUCCEEDED"},),
    })
    assert controller(tmp_path / "preempted", preempted) == 0
    assert [(verb, name) for verb, name, _ in preempted.mutations] == [
        ("create", "train-free-0"), ("create", "train-free-1"),
    ]


def test_paid_follows_exhausted_verified_free_reclaims(tmp_path):
    platform = Platform({
        "train-free-0": ({"status": "FAILED", "sub_status": "Preempted"},),
        "train-free-1": ({"status": "CANCELLED", "sub_status": "NodeEvicted"},),
        "train-paid": ({"status": "SUCCEEDED"},),
    })
    assert controller(tmp_path, platform) == 0
    assert [(verb, name) for verb, name, _ in platform.mutations] == [
        ("create", "train-free-0"), ("create", "train-free-1"), ("create", "train-paid"),
    ]


def test_rescheduling_has_a_new_continuous_queue_deadline(tmp_path):
    platform = Platform({
        "train-free-0": ({"status": "RUNNING"}, {"status": "RUNNING"}, {"status": "PENDING"},
                         {"status": "RUNNING"}, {"status": "PENDING"}, {"status": "QUEUING"},
                         {"status": "PENDING"}, {"status": "CANCELLED"}),
        "train-paid": ({"status": "SUCCEEDED"},),
    })
    assert controller(tmp_path, platform) == 0
    assert platform.stopped_at == 6


def live_free_job(platform, name, **changes):
    platform.jobs[name] = dict(name=name, status="RUNNING", workspace=platform.workspace, project=FREE.project,
                               compute_group=FREE.group, resource={"nodes": 8}) | changes


def test_existing_free_job_is_adopted_without_submitting_and_restarts_safely(tmp_path):
    existing = "train-free-1126"
    platform = Platform({existing: ({"status": "RUNNING"}, {"status": "SUCCEEDED"})})
    live_free_job(platform, existing)
    assert controller(tmp_path, platform, existing_free_job=existing) == 0
    assert controller(tmp_path, platform, existing_free_job=existing) == 0
    assert platform.mutations == []


@pytest.mark.parametrize("kind,error", [
    ("missing", "no matching live"), ("terminal", "no matching live"),
    ("concurrent", "concurrently active"), ("project", "scheduling identity"), ("nodes", "expected 8"),
])
def test_adoption_refuses_unverified_or_incompatible_job(tmp_path, kind, error):
    existing = "train-free-1126"
    platform = Platform({existing: ()})
    if kind != "missing":
        changes = {"terminal": {"status": "FAILED"}, "project": {"project": "not-free"},
                   "nodes": {"resource": {"nodes": 3}}}.get(kind, {})
        live_free_job(platform, existing, **changes)
    if kind == "concurrent":
        live_free_job(platform, "train-external-sibling")
    with pytest.raises(QueueError, match=error):
        controller(tmp_path, platform, existing_free_job=existing)
    assert platform.mutations == []
    assert not (tmp_path / "state.json").exists()


def test_verified_reclaim_of_adopted_free_job_can_retry_then_use_capped_paid_topology(tmp_path):
    existing = "train-free-1126"
    platform = Platform({existing: ({"status": "FAILED", "sub_status": "Preempted"},),
                         "train-free-1": ({"status": "FAILED", "sub_status": "Preempted"},),
                         "train-paid": ({"status": "SUCCEEDED"},)})
    live_free_job(platform, existing)
    assert controller(tmp_path, platform, existing_free_job=existing, paid_nodes=2,
                      paid_command="bash train.sh --nodes 2", cap=Decimal("10")) == 0
    assert [(verb, name) for verb, name, _ in platform.mutations] == [
        ("create", "train-free-1"), ("create", "train-paid"),
    ]
    request = platform.mutations[-1][2]
    assert request[request.index("--nodes") + 1] == "2"
    assert request[request.index("--command") + 1] == "bash train.sh --nodes 2"


@pytest.mark.parametrize("event_type,message", [
    ("Warning", "Pod is evicted, because of preempt"),
    ("Normal", "TrainJob instance:worker-2 was preempted by higher priority tasks."),
])
def test_inspire_evict_event_path_retries_a_confirmed_preemption(tmp_path, event_type, message):
    platform = Platform({
        "train-free-0": ({"status": "FAILED", "finished_at": "1795669369000"},),
        "train-free-1": ({"status": "SUCCEEDED"},),
    }, events=[
        {"time": "2026-11-26T13:02:50+08:00", "type": event_type, "reason": "Evict", "message": message},
        {"time": "2026-11-26T13:02:51+08:00", "type": "Warning", "reason": "Cleanup", "message": "Job cleanup"},
    ])
    assert controller(tmp_path, platform) == 0
    assert [(verb, name) for verb, name, _ in platform.mutations] == [("create", "train-free-0"), ("create", "train-free-1")]


@pytest.mark.parametrize("event_type,reason,message,when", [
    ("Warning", "Evict", "Pod was evicted due to insufficient ephemeral storage", "13:02:49"),
    ("Normal", "Preempted", "This pod will be preempted by task xyz", "13:02:49"),
    ("Warning", "Preempted", "This pod will be preempted by task xyz", "13:02:49"),
    ("Normal", "Evict", "TrainJob was preempted by higher priority tasks.", "12:55:49"),
    ("Warning", "ApplicationExit", "Application received exit code 1", "13:02:49"),
])
def test_nonterminal_or_unrelated_evidence_cannot_trigger_reclaim_retry(event_type, reason, message, when):
    platform = Platform({}, events=[
        {"time": f"2026-11-26T{when}+08:00", "type": event_type, "reason": reason, "message": message},
    ])
    assert not queue.was_reclaimed(platform, "train-free-0", {"status": "FAILED", "finished_at": "1795669369000"})
