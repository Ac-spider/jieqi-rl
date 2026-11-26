import json
from types import SimpleNamespace

import pytest

from scripts import inspire_jieqi_capacity as capacity


def _availability(**counts):
    return {"items": [
        {"compute_group": group, "full_free_nodes": counts.get(group, 0), "available_gpus": 64}
        for group in (*capacity.GROUPS, capacity.EXCLUDED_GROUP)
    ]}


def _job(name, *, phase="RUNNING", nodes=2, project=capacity.FREE_PROJECT, group="4090-2-cuda12.8"):
    return dict(name=name, status=phase, project=project, compute_group=group,
                resource=dict(nodes=nodes, gpu=8), finished_at="1795669369000")


def _instances(nodes, *, phase="instance_running"):
    return [dict(rank=rank, status=phase, node=f"node-{rank}") for rank in range(nodes)]


class FakePlatform:
    def __init__(self):
        self.jobs = {"paid-job": _job("paid-job", project="公共科研项目")}
        self.placements = {"paid-job": _instances(2)}
        self.arrivals = []
        self.offers = _availability(**{"4090-2-cuda12.8": 2})
        self.mutations = []
        self.checkpoint_error = False
        self.create_timeout = False
        self.opened = False
        self.gate_writable = True
        self.events = []

    def availability(self):
        return self.offers

    def list(self, name):
        return [self.jobs[name]] if name in self.jobs else []

    def verify_offer(self, group):
        assert group in capacity.GROUPS

    def call(self, operation, *args):
        if operation == "status":
            return self.jobs[args[0]]
        if operation == "instances":
            return {"items": self.placements.get(args[0], [])}
        if operation == "events":
            return {"items": self.events}
        self.mutations.append((operation, *args))
        if operation == "create" and self.create_timeout:
            raise capacity.QueueError("Create response lost")
        return {}

    def shared_probe(self, action, run, gate, target, seed):
        if action == "arrivals":
            return dict(arrivals=self.arrivals, open=self.opened, writable=self.gate_writable)
        assert gate or action == "checkpoint"
        if self.checkpoint_error:
            raise capacity.QueueError("Cannot read last.pt")
        if action == "open":
            self.opened = True
            self.mutations.append(("open", gate))
        return dict(iteration=391, complete=False, open=action == "open")


@pytest.fixture
def watch(tmp_path):
    args = SimpleNamespace(
        run_dir="/inspire/hdd/global_user/example/lvx/run", code_dir="/inspire/hdd/global_user/example/lvx/code",
        state=tmp_path / "watcher.json", target_iteration=1383, seed=20261125, search_fraction=0.05,
        candidate_timeout=360, poll_seconds=45, dry_run=False,
    )
    state = {"active": dict(name="paid-job", project="公共科研项目", tier="paid", nodes=2), "candidate": None}
    time = [1000]
    platform = FakePlatform()
    controller = capacity.Watcher(args, platform, state, now=lambda: time[0], emit=lambda *args, **kwargs: None)
    return controller, platform, time


def _publish_candidate(watcher, platform, *, arrivals=2, phase="RUNNING"):
    candidate = watcher.state["candidate"]
    name, nodes = candidate["name"], candidate["nodes"]
    platform.jobs[name] = _job(name, nodes=nodes, phase=phase, group=candidate["group"])
    platform.placements[name] = _instances(nodes)
    platform.arrivals = [dict(rank=rank, nodes=nodes, gpus=8) for rank in range(arrivals)]
    return candidate


def test_only_full_free_nodes_and_validated_groups_count():
    data = _availability(**{"4090-2-cuda12.8": 5, "4090-2-cuda13.2": 3, "4090-2-cuda12.4": 8})
    data["items"][1]["available_gpus"] = 25
    data["items"][1]["high_priority_free_nodes"] = 12
    result = capacity.free_capacity(data)
    assert result["4090-2-cuda12.8"] == 3
    assert capacity.best_offer(result, 3) == ("4090-2-cuda12.8", 3)
    assert capacity.best_offer(result, 4) is None


def test_no_stop_until_all_verified_gpus_arrive_then_waits_for_training_to_be_offline(watch):
    watcher, platform, _ = watch
    watcher.tick()
    candidate = _publish_candidate(watcher, platform, arrivals=1)
    watcher.tick()
    assert [mutation[0] for mutation in platform.mutations] == ["create"]

    platform.arrivals.append(dict(rank=1, nodes=2, gpus=8))
    platform.placements[candidate["name"]][1]["node"] = "node-0"
    watcher.tick()
    assert [mutation[0] for mutation in platform.mutations] == ["create"]

    platform.placements[candidate["name"]][1]["node"] = "node-1"
    platform.gate_writable = False
    watcher.tick()
    assert [mutation[0] for mutation in platform.mutations] == ["create"]
    platform.gate_writable = True
    watcher.tick()
    assert platform.mutations[-1] == ("stop", "paid-job")
    assert json.loads(watcher.args.state.read_text(encoding="utf-8"))["candidate"]["phase"] == "waiting_terminal"

    platform.jobs["paid-job"]["status"] = "CANCELLED"
    watcher.tick()
    assert not platform.opened  # The instance list still shows both old workers alive.
    platform.placements["paid-job"] = []
    watcher.tick()
    assert not platform.opened  # The platform has yet to report terminal ranks.
    platform.placements["paid-job"] = _instances(2, phase="instance_failed")
    platform.checkpoint_error = True
    with pytest.raises(capacity.QueueError, match="last.pt"):
        watcher.tick()
    assert not platform.opened
    assert json.loads(watcher.args.state.read_text(encoding="utf-8"))["candidate"]["phase"] == "opening"

    platform.checkpoint_error = False
    watcher.tick()
    assert platform.mutations[-1] == ("open", candidate["gate"])
    assert watcher.state["active"]["name"] == candidate["name"]
    assert watcher.state["candidate"] is None


def test_lost_create_response_is_reconciled_without_a_duplicate(watch):
    watcher, platform, now = watch
    platform.create_timeout = True
    with pytest.raises(capacity.QueueError, match="lost"):
        watcher.tick()
    stored = json.loads(watcher.args.state.read_text(encoding="utf-8"))
    name = stored["candidate"]["name"]
    watcher.state = stored  # Restart with the original on-disk intent.
    watcher.tick()
    assert [mutation[0] for mutation in platform.mutations] == ["create"]
    assert watcher.state["candidate"]["name"] == name

    now[0] = stored["candidate"]["expires"] + 1
    watcher.tick()
    assert watcher.state["candidate"] is None
    assert [mutation[0] for mutation in platform.mutations] == ["create"]


def test_user_cancelled_paid_job_cannot_be_resumed_automatically(watch):
    watcher, platform, _ = watch
    platform.jobs["paid-job"]["status"] = "CANCELLED"
    platform.placements["paid-job"] = _instances(2, phase="instance_cancelled")
    watcher.tick()
    assert not platform.mutations
    assert watcher.state["candidate"] is None


def test_candidate_timeout_only_stops_exact_candidate(watch):
    watcher, platform, now = watch
    watcher.tick()
    candidate = _publish_candidate(watcher, platform, arrivals=0, phase="PENDING")
    now[0] = candidate["deadline"] + 1
    watcher.tick()
    assert platform.mutations[-1] == ("stop", candidate["name"])
    assert not platform.opened
    assert all(mutation[1] != "paid-job" for mutation in platform.mutations)


def test_queued_paid_job_yields_to_one_ready_free_node(watch):
    watcher, platform, _ = watch
    platform.jobs["paid-job"]["status"] = "QUEUING"
    platform.offers = _availability(**{"4090-2-cuda12.8": 1})
    watcher.tick()
    candidate = _publish_candidate(watcher, platform, arrivals=1)
    assert candidate["nodes"] == 1
    watcher.tick()
    assert platform.mutations[-1] == ("stop", "paid-job")
    assert not platform.opened


def test_smaller_candidate_does_not_displace_paid_learner_that_started_while_waiting(watch):
    watcher, platform, _ = watch
    platform.jobs["paid-job"]["status"] = "QUEUING"
    platform.offers = _availability(**{"4090-2-cuda12.8": 1})
    watcher.tick()
    candidate = _publish_candidate(watcher, platform, arrivals=1)
    platform.jobs["paid-job"]["status"] = "RUNNING"
    watcher.tick()
    assert candidate["phase"] == "cancelling"
    assert platform.mutations[-1] == ("stop", candidate["name"])
    assert not platform.opened
    assert ("stop", "paid-job") not in platform.mutations


def test_recover_published_gate_from_disconnected_notebook(watch):
    watcher, platform, _ = watch
    watcher.tick()
    candidate = _publish_candidate(watcher, platform)
    candidate["phase"] = "opening"
    platform.opened = True
    platform.jobs["paid-job"]["status"] = "CANCELLED"
    platform.placements["paid-job"] = _instances(2, phase="instance_stopped")

    watcher.tick()

    assert watcher.state["active"]["name"] == candidate["name"]
    assert [mutation[0] for mutation in platform.mutations] == ["create"]


def test_free_upgrade_requires_more_nodes_and_unknown_failure_does_not_resume(watch):
    watcher, platform, _ = watch
    active = watcher.state["active"]
    active.update(project=capacity.FREE_PROJECT, tier="free")
    platform.jobs["paid-job"]["project"] = capacity.FREE_PROJECT
    watcher.tick()
    assert not platform.mutations  # Already running on two free nodes.

    platform.jobs["paid-job"]["status"] = "FAILED"
    platform.placements["paid-job"] = _instances(2, phase="instance_failed")
    watcher.tick()
    assert not platform.mutations  # Failure is not a confirmed reclaim.


def test_remote_worker_uses_a_fixed_gate_and_exact_24_rank_batch(watch):
    watcher, _, _ = watch
    candidate = dict(nodes=3, gate=watcher.args.run_dir + "/.inspire-capacity/unique", expires=1500)
    command = capacity.candidate_command(watcher.args, candidate)
    assert "--global-games 4080 --global-batch 4080" in command
    assert "--active-games-per-rank 128 --inference-batch 128" in command
    assert "--search-targets-per-rank 43" in command
    assert "--target-iteration 1383" in command
    assert "ready.json" in command


def test_alpha_zero_candidate_keeps_per_gpu_search_batches_populated(watch):
    watcher, _, _ = watch
    watcher.args.algorithm = "alphazero"
    watcher.args.global_games = 256
    watcher.args.az_simulations = 32
    command = capacity.candidate_command(watcher.args, dict(nodes=8, gate="/inspire/test/gate", expires=1500))
    assert "--global-games 1024 --global-batch 4096" in command
    assert "--active-games-per-rank 16 --inference-batch 16" in command
    assert "--algorithm alphazero --warm-start-ppo --az-simulations 32" in command
    assert "--search-targets-per-rank" not in command


def test_extended_collection_width_preserves_optimizer_batch_during_migration(watch):
    watcher, _, _ = watch
    vars(watcher.args).update(
        algorithm="alphazero", az_root_selection="gumbel", az_simulations=48,
        az_gumbel_candidates=8, az_gumbel_c_scale=0.25, global_games=4096,
        az_min_games_per_rank=256, az_active_games_per_rank=256, az_inference_batch=512,
    )
    command = capacity.candidate_command(watcher.args, dict(nodes=2, gate="/inspire/test/gate", expires=1500))
    assert "--global-games 4096 --global-batch 1024" in command
    assert "--active-games-per-rank 256 --inference-batch 512" in command


def test_handoff_keeps_the_learner_rate_ramp_and_replay_window(watch):
    watcher, _, _ = watch
    vars(watcher.args).update(
        algorithm="alphazero", az_root_selection="gumbel", az_simulations=48, az_gumbel_candidates=8,
        az_gumbel_c_scale=0.25, global_games=5120, search_cpu_workers=8,
        lr=5e-5, lr_warmup_steps=500, az_replay_iterations=4,
    )
    command = capacity.candidate_command(watcher.args, dict(nodes=2, gate="/inspire/test/gate", expires=1500))
    assert "--search-cpu-workers 8 --lr 5e-05 --lr-warmup-steps 500 --az-replay-iterations 4" in command
    vars(watcher.args).update(lr=None, lr_warmup_steps=None, az_replay_iterations=None)
    command = capacity.candidate_command(watcher.args, dict(nodes=2, gate="/inspire/test/gate", expires=1500))
    assert "--lr" not in command and "--az-replay-iterations" not in command


def test_handoff_appends_extra_launcher_flags(watch):
    watcher, _, _ = watch
    vars(watcher.args).update(algorithm="alphazero", az_root_selection="gumbel", az_simulations=48,
                              az_gumbel_candidates=8, az_gumbel_c_scale=0.25, global_games=5120,
                              extra_train_flags="--az-self-play-values --recent-fraction 0.05")
    command = capacity.candidate_command(watcher.args, dict(nodes=2, gate="/inspire/test/gate", expires=1500))
    assert command.endswith("--az-self-play-values --recent-fraction 0.05")
