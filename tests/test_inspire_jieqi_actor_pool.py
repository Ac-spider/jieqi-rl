from argparse import Namespace
import json
from pathlib import PurePosixPath
import shlex

import pytest

from scripts import inspire_jieqi_actor_pool as pool
from scripts.inspire_jieqi_queue import QueueError, SHARED_ROOT


L40 = "L40s-cuda13.2"
RTX = "4090-2-cuda12.8"


def options(tmp_path, **override):
    return Namespace(**({
        "account": "sii", "learner_state": None, "learner_job": "current-learner",
        "state": tmp_path / "actors.json", "run_dir": str(SHARED_ROOT / "run"), "code_dir": str(SHARED_ROOT / "code"),
        "target_iteration": 1000, "max_gpus": 64, "first_shard_id": 10000, "games_per_gpu": 16,
        "inference_batch": 64, "queue_seconds": 180, "confirm_seconds": 300, "max_job_hours": 4, "submit": True,
    } | override))


def quota(group, size, priority=None):
    return {
        "workspace": pool.WORKSPACE, "compute_group": group, "gpu_type": pool.GROUPS[group][0],
        "quota": f"{size},{size * 8},{size * 100}",
        "allowed_priority_levels": [] if priority is None else priority,
    }


class Platform:
    def __init__(self, args):
        self.args = args
        self.jobs = {}
        self.logs = {}
        self.created = []
        self.commands = []
        self.stopped = []
        self.unconfirmed = False
        self.verify = True
        self.capacity = {L40: (6, 0)}
        self.learners = {"current-learner": ("RUNNING", "paid-learner-project")}

    def list(self, name):
        if name in self.learners:
            status, project = self.learners[name]
            return [dict(name=name, status=status, project=project, workspace=pool.WORKSPACE)]
        return [job.copy() for job in self.jobs.values() if job["name"].startswith(name)]

    def availability(self):
        return {"items": [
            {"compute_group": group, "workspace": pool.WORKSPACE, "gpu_type": pool.GROUPS.get(group, ("4090",))[0],
             "available_gpus": headroom, "full_free_nodes": free}
            for group, (headroom, free) in self.capacity.items()
        ]}

    def verify_free(self):
        if not self.verify:
            raise QueueError("public LOW not verified")

    def call(self, verb, *args):
        if verb == "quota":
            return {"items": [quota(args[1], size) for size in (1, 2, 4, 8)]}
        if verb == "status":
            return self.jobs[args[0]].copy()
        if verb == "events":
            return {"items": []}
        if verb == "logs":
            assert args[1:] == ("--tail", "100")
            return {"logs": self.logs.get(args[0], [{"message": "ValueError: bad application state"}])}
        if verb == "stop":
            name = args[0]
            saved = json.loads(self.args.state.read_text(encoding="utf-8"))
            assert next(job for job in saved["jobs"] if job["name"] == name)["stop_at"] is not None
            self.stopped.append(name)
            return {}
        if verb != "create":
            raise AssertionError(verb)
        flags = {args[index]: args[index + 1] for index in range(len(args) - 1) if args[index].startswith("--")}
        name = flags["--name"]
        assert flags["--priority"] == "1" and flags["--project"] == pool.FREE_PROJECT and flags["--nodes"] == "1"
        assert flags["--image"] == pool.IMAGE
        saved = json.loads(self.args.state.read_text(encoding="utf-8"))
        assert saved["jobs"][-1]["name"] == name and saved["jobs"][-1]["status"] == "CREATE_UNCONFIRMED"
        assert f'--first-shard-id {saved["jobs"][-1]["first_id"]}' in flags["--command"]
        assert str(PurePosixPath(self.args.code_dir) / "repo") in flags["--command"]
        gpus, cpus, memory = map(int, flags["--quota"].split(","))
        self.created.append(name)
        self.commands.append(shlex.split(flags["--command"]))
        if self.unconfirmed:
            raise QueueError("create had no successful response")
        self.jobs[name] = dict(
            name=name, project=pool.FREE_PROJECT, compute_group=flags["--group"], workspace=pool.WORKSPACE,
            priority=11, resource=dict(gpu=gpus, cpu=cpus, memory_gib=memory, nodes=1), status="PENDING",
        )
        return {}


def test_partial_offers_distinguish_workspace_quota_from_idle_cards(tmp_path):
    args = options(tmp_path, submit=False, max_gpus=13)
    platform = Platform(args)
    platform.capacity = {L40: (24, 0), RTX: (15, 1), "4090-2-cuda13.2": (0, 0), "4090-2-cuda12.4": (16, 8)}
    result = pool.ActorPool(args, platform).tick()
    assert [(row["group"], row["gpus"]) for row in result["launches"]] == [
        (RTX, 8), (L40, 4), ("4090-2-cuda13.2", 1),
    ]
    assert len({row["name"] for row in result["launches"]}) == 3
    assert platform.created == [] and not args.state.exists()


def test_exact_quota_rejects_unknown_high_only_and_duplicate_shapes():
    rows = [quota(L40, 8, ["high"]), quota(L40, 4, ["low"]), quota(L40, 2)]
    rows[2]["allowed_priority_levels"] = None
    offer = dict(total_remaining=20, quota_headroom=20, full_free=1, retry_max=8)
    assert pool.select_offer(L40, rows, **offer) == (4, "4,32,400")
    with pytest.raises(QueueError, match="ambiguous"):
        pool.select_offer(L40, rows + [quota(L40, 4)], **offer)


def test_pending_limit_and_gpu_reservations_survive_restart(tmp_path):
    args = options(tmp_path, max_gpus=6)
    platform = Platform(args)
    first = pool.ActorPool(args, platform).tick()
    name = first["launches"][0]["name"]
    assert first["held_gpus"] == 4
    assert pool.ActorPool(args, platform).tick()["launches"] == []
    platform.jobs[name]["status"] = "RUNNING"
    next_report = pool.ActorPool(args, platform).tick()
    assert next_report["held_gpus"] == 6
    assert next_report["running_gpus"] == 4
    assert next_report["launches"][0]["gpus"] == 2
    assert next_report["launches"][0]["name"].endswith("-10004")
    assert pool.ActorPool(args, platform).tick()["launches"] == []


def test_rollout_profile_adoption_preserves_live_and_ambiguous_reservations(tmp_path):
    args = options(tmp_path, max_gpus=8)
    platform = Platform(args)
    scheduler = pool.ActorPool(args, platform, now=lambda: 10)
    original = scheduler.tick()["launches"][0]["name"]
    platform.jobs[original]["status"] = "RUNNING"
    platform.unconfirmed = True
    uncertain = scheduler.tick()["launches"][0]["name"]
    old = json.loads(args.state.read_text(encoding="utf-8"))
    assert old["next_id"] == 10008

    upgraded = options(tmp_path, max_gpus=8, code_dir=str(SHARED_ROOT / "wide code"), games_per_gpu=32,
                       inference_batch=128, cohorts_per_version=2, search_cpu_workers=4)
    platform.args = upgraded
    with pytest.raises(QueueError, match="different run or source configuration"):
        pool.ActorPool(upgraded, platform)
    upgraded.adopt_rollout_profile = True
    scheduler = pool.ActorPool(upgraded, platform, now=lambda: 20)
    new = json.loads(upgraded.state.read_text(encoding="utf-8"))
    assert {key: val for key, val in new.items() if key != "identity"} == {
        key: val for key, val in old.items() if key != "identity"
    }
    assert new["identity"] == old["identity"] | dict(code=upgraded.code_dir, games=32, inference_batch=128,
                                                    cohorts_per_version=2, search_cpu_workers=4)
    result = scheduler.tick()
    assert result["running_gpus"] == 4 and result["held_gpus"] == 8
    assert not result["launches"] and not platform.stopped
    assert platform.created == [original, uncertain]

    upgraded.adopt_rollout_profile = False
    platform.unconfirmed = False
    platform.jobs[original].update(status="CANCELLED", sub_status="DeadlineExceeded")
    platform.capacity = {RTX: (4, 0)}
    replacement = pool.ActorPool(upgraded, platform, now=lambda: 21).tick()["launches"][0]
    assert replacement["name"].endswith("-10008") and replacement["gpus"] == 4
    assert not platform.stopped
    command = platform.commands[-1]
    assert command[command.index("--cohorts-per-version") + 1:] == ["2", "--", "--search-cpu-workers", "4"]


def test_rollout_profile_adoption_requires_submit_and_rejects_foreign_or_invalid_ledgers(tmp_path):
    args = options(tmp_path)
    platform = Platform(args)
    migration = options(tmp_path, adopt_rollout_profile=True, games_per_gpu=32)
    with pytest.raises(QueueError, match="existing actor ledger"):
        pool.ActorPool(migration, platform)
    pool.ActorPool(args, platform, now=lambda: 10).tick()
    contents = args.state.read_bytes()

    for override, error in [({"submit": False}, "requires --submit"),
                            ({"run_dir": str(SHARED_ROOT / "foreign")}, "different run"),
                            ({"first_shard_id": 20000}, "different run"),
                            ({"target_iteration": 1001}, "different run")]:
        adopt = options(tmp_path, **({"adopt_rollout_profile": True, "games_per_gpu": 32} | override))
        with pytest.raises(QueueError, match=error):
            pool.ActorPool(adopt, platform)
        assert args.state.read_bytes() == contents

    invalid = json.loads(contents)
    invalid["next_id"] -= 1
    args.state.write_text(json.dumps(invalid), encoding="utf-8")
    malformed = args.state.read_bytes()
    with pytest.raises(QueueError, match="cursor"):
        pool.ActorPool(migration, platform)
    assert args.state.read_bytes() == malformed


def test_cpu_lanes_filter_actor_quota_and_are_omitted_at_default(tmp_path):
    rows = [quota(L40, 4), quota(L40, 2)]
    rows[0]["quota"] = "4,15,400"
    offer = dict(total_remaining=4, quota_headroom=4, full_free=0, retry_max=4, search_cpu_workers=4)
    assert pool.select_offer(L40, rows, **offer) == (2, "2,16,200")
    command = pool.actor_command(options(tmp_path), {"gpus": 1, "first_id": 10000})
    assert "--cohorts-per-version" not in command and "--search-cpu-workers" not in command


def test_ambiguous_create_is_reserved_no_retry(tmp_path):
    args = options(tmp_path)
    platform = Platform(args)
    platform.unconfirmed = True
    first = pool.ActorPool(args, platform, now=lambda: 10).tick()
    assert first["launches"][0]["action"] == "create unconfirmed"
    later = pool.ActorPool(args, platform, now=lambda: 1000).tick()
    assert later["held_gpus"] == 4
    assert not later["launches"]
    assert "still unconfirmed" in later["notices"][0][1]
    assert len(platform.created) == 1


def test_adjacent_smaller_probe_only_after_confirmed_cancel(tmp_path):
    args = options(tmp_path)
    platform = Platform(args)
    stamp = [10]
    scheduler = pool.ActorPool(args, platform, now=lambda: stamp[0])
    name = scheduler.tick()["launches"][0]["name"]
    stamp[0] = 191
    assert scheduler.tick()["launches"] == []
    assert platform.stopped == [name]
    stamp[0] += 350
    assert scheduler.tick()["launches"] == []
    assert platform.stopped == [name]

    platform.jobs[name]["status"] = "CANCELLED"
    result = scheduler.tick()
    assert result["launches"][0]["gpus"] == 2
    assert result["launches"][0]["name"].endswith("-10004")
    assert result["held_gpus"] == 2


def test_confirmed_preemption_can_be_replaced_but_unknown_failure_stops(tmp_path):
    args = options(tmp_path, max_gpus=4)
    platform = Platform(args)
    scheduler = pool.ActorPool(args, platform)
    first = scheduler.tick()["launches"][0]["name"]
    platform.jobs[first].update(status="FAILED", sub_status="Preempted")
    second = scheduler.tick()["launches"][0]["name"]
    assert second.endswith("-10004")
    platform.jobs[second].update(status="FAILED", sub_status="AppFailure")
    result = scheduler.tick()
    assert not result["launches"]
    assert "without confirmed" in result["halted"]


def test_confirmed_gpu_failure_isolates_one_group_and_cools_down_across_restart(tmp_path):
    args = options(tmp_path, max_gpus=8)
    platform = Platform(args)
    platform.capacity = {L40: (6, 0), RTX: (6, 0)}
    stamp = [20]
    scheduler = pool.ActorPool(args, platform, now=lambda: stamp[0])
    original = {entry["group"]: entry["name"] for entry in scheduler.tick()["launches"]}
    crashed, healthy = original[L40], original[RTX]
    platform.jobs[healthy]["status"] = "RUNNING"
    platform.jobs[crashed].update(status="FAILED", sub_status="AppFailure")
    platform.capacity = {L40: (6, 0)}
    platform.logs[crashed] = [
        {"message": "Traceback (most recent call last):\n    example_path = 'never-forward-this-log'\n"
                    "torch.AcceleratorError: CUDA error: invalid program counter"},
        {"log": "RuntimeError: Actor worker 0 exited with status 1"},
    ]
    result = scheduler.tick()
    saved = args.state.read_text(encoding="utf-8")
    assert result["halted"] is None and result["running_gpus"] == 4
    assert result["gpu_fault_cooldowns"] == {L40: 20 + pool.GPU_FAULT_BACKOFF}
    assert not result["launches"]
    assert next(job for job in scheduler.state["jobs"] if job["name"] == crashed)["runtime_fault"] == (
        "cuda_invalid_program_counter"
    )
    assert "never-forward-this-log" not in saved + json.dumps(result)
    assert platform.stopped == []
    # Capacity becomes available in the previously affected group, but it must
    # wait for its own cooldown without touching the healthy job.
    stamp[0] += pool.GPU_FAULT_BACKOFF
    platform.capacity = {L40: (6, 0)}
    replaced = pool.ActorPool(args, platform, now=lambda: stamp[0]).tick()
    assert [entry["group"] for entry in replaced["launches"]] == [L40]
    assert replaced["launches"][0]["name"] not in original.values()
    assert platform.stopped == []


def test_gpu_fault_budget_restricts_retries_in_a_rolling_window(tmp_path):
    args = options(tmp_path, max_gpus=4)
    platform = Platform(args)
    stamp = [10]
    scheduler = pool.ActorPool(args, platform, now=lambda: stamp[0])
    launch = scheduler.tick()
    for count in range(1, pool.GPU_FAULT_RETRIES + 2):
        name = launch["launches"][0]["name"]
        platform.jobs[name].update(status="FAILED", sub_status="AppFailure")
        platform.logs[name] = [{"content": "[rank0]: RuntimeError: CUDA error: invalid program counter"}]
        failed = scheduler.tick()
        assert failed["halted"] is None and not failed["launches"]
        until = failed["gpu_fault_cooldowns"][L40]
        if count <= pool.GPU_FAULT_RETRIES:
            stamp[0] = until
            launch = scheduler.tick()
    assert until == 10 + pool.GPU_FAULT_WINDOW
    stamp[0] = until - 1
    assert not scheduler.tick()["launches"]
    stamp[0] = until
    assert scheduler.tick()["launches"]


def test_empty_fault_logs_wait_bounded_time_and_release_no_reservation(tmp_path):
    args = options(tmp_path, max_gpus=4)
    platform = Platform(args)
    stamp = [5]
    scheduler = pool.ActorPool(args, platform, now=lambda: stamp[0])
    name = scheduler.tick()["launches"][0]["name"]
    platform.jobs[name].update(status="FAILED", sub_status="AppFailure")
    platform.logs[name] = []
    waiting = scheduler.tick()
    assert waiting["halted"] is None and waiting["held_gpus"] == 4
    assert "unavailable" in waiting["notices"][0][1]
    stamp[0] += args.confirm_seconds
    completed = scheduler.tick()
    assert "without confirmed" in completed["halted"]
    assert not completed["launches"]


def test_cuda_phrase_is_insufficient_when_application_also_failed():
    gpu = {"message": "RuntimeError: CUDA error: invalid program counter"}
    assert pool.gpu_runtime_fault([gpu, {"message": "AssertionError: impossible game result"}]) == "application_error"
    assert pool.gpu_runtime_fault([{"message": 'readme: "RuntimeError: CUDA error: invalid program counter"'}]) is None
    assert pool.gpu_runtime_fault([{"message": "torch.OutOfMemoryError: CUDA out of memory."}]) == "application_error"


def test_actor_launcher_preamble_can_arrive_before_terminal_trace(tmp_path):
    args = options(tmp_path, max_gpus=4)
    platform = Platform(args)
    scheduler = pool.ActorPool(args, platform, now=lambda: 5)
    name = scheduler.tick()["launches"][0]["name"]
    platform.jobs[name].update(status="FAILED", sub_status="AppFailure")
    platform.logs[name] = [{"message": "RuntimeError: Actor worker 0 exited with status 1"}]
    first = scheduler.tick()
    assert first["halted"] is None and first["held_gpus"] == 4
    platform.logs[name].append({"message": "torch.AcceleratorError: CUDA error: invalid program counter."})
    classified = scheduler.tick()
    assert classified["halted"] is None and classified["held_gpus"] == 0
    assert classified["gpu_fault_cooldowns"] == {L40: 5 + pool.GPU_FAULT_BACKOFF}


def test_learner_state_supports_verified_live_handoff(tmp_path):
    state = tmp_path / "learner.json"
    args = options(tmp_path, learner_state=state)
    platform = Platform(args)
    platform.learners["new-learner"] = ("PENDING", pool.FREE_PROJECT)
    learner = {"identity": {"run_dir": args.run_dir, "account": args.account},
               "active": {"name": "new-learner", "project": pool.FREE_PROJECT}}
    state.write_text(json.dumps(learner), encoding="utf-8")
    scheduler = pool.ActorPool(args, platform)
    assert not scheduler.tick()["launches"]
    platform.learners["new-learner"] = ("RUNNING", pool.FREE_PROJECT)
    assert scheduler.tick()["launches"]
    learner["identity"]["run_dir"] += "/other"
    state.write_text(json.dumps(learner), encoding="utf-8")
    with pytest.raises(QueueError, match="different Inspire run"):
        scheduler.tick()


def test_unrecorded_or_mispriced_actor_never_adopted(tmp_path):
    args = options(tmp_path)
    platform = Platform(args)
    scheduler = pool.ActorPool(args, platform)
    name = scheduler.tick()["launches"][0]["name"]
    platform.jobs[name]["priority"] = 20
    with pytest.raises(QueueError, match="LOW scheduling intent"):
        scheduler.tick()
    args.state.unlink()
    with pytest.raises(QueueError, match="Unrecorded or ambiguous"):
        pool.ActorPool(args, platform).tick()


def test_free_scope_must_verify_before_reserving_or_creating(tmp_path):
    args = options(tmp_path)
    platform = Platform(args)
    platform.verify = False
    with pytest.raises(QueueError, match="public LOW"):
        pool.ActorPool(args, platform).tick()
    assert not args.state.exists() and platform.created == []


def test_completed_learner_retires_queued_actor_without_replacement(tmp_path):
    args = options(tmp_path)
    platform = Platform(args)
    scheduler = pool.ActorPool(args, platform, now=lambda: 10)
    name = scheduler.tick()["launches"][0]["name"]
    platform.learners["current-learner"] = ("SUCCEEDED", "paid-learner-project")
    report = scheduler.tick()
    assert report["learner_phase"] == "SUCCEEDED"
    assert report["draining"]
    assert platform.stopped == [name]
    assert not report["launches"]
    platform.jobs[name]["status"] = "CANCELLED"
    report = scheduler.tick()
    assert report["held_gpus"] == 0 and not report["draining"]
    assert not report["launches"]


def test_extra_train_flags_follow_the_actor_separator_and_join_the_profile(tmp_path):
    extra = "--az-self-play-values --az-full-search-fraction 0.25 --recent-fraction 0.05"
    command = pool.actor_command(options(tmp_path, extra_train_flags=extra), {"gpus": 1, "first_id": 10000})
    assert command.endswith(" -- " + extra)
    assert "extra_train_flags" in pool.ROLLOUT_PROFILE_FIELDS
