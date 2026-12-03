from types import SimpleNamespace
import json
import random
from collections import Counter
from dataclasses import asdict

import numpy as np
import pytest
import torch

from jieqi_rl import jqe_data, learner
from jieqi_rl.model import ACTIONS, ModelConfig, PolicyValueNet


def test_frozen_replay_read_error_stops_the_stream(tmp_path, monkeypatch):
    shard = tmp_path / "shard-000000.npz"
    failures = iter([OSError("shard read failed"), RuntimeError("shard read was retried")])

    def fail_read(path, value_targets):
        assert path == shard
        raise next(failures)

    monkeypatch.setattr(learner, "newest_shards", lambda *args, **kwargs: [shard])
    monkeypatch.setattr(learner, "load_selfplay", fail_read)
    stream = learner.SelfplayStream(
        [tmp_path], 1, window_shards=3000, shards_per_group=16, result_weight=0.25, seed=1, rank=0, world_size=1,
    )
    with pytest.raises(OSError, match="shard read failed"):
        next(iter(stream))


class _RandomEngine:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def new_game(self):
        pass

    def search(self, observation, nodes):
        return jqe_data.SearchLabel(self.rng.choice(observation.legal_actions), 10, 0, 3)

    def close(self):
        pass


def _jqe_shard(path, seeds):
    engines = [_RandomEngine(seeds[0]), _RandomEngine(seeds[0] + 1)]
    games = [jqe_data.play_game(seed, engines, nodes=1, opening=2, max_plies=40) for seed in seeds]
    path.parent.mkdir(parents=True, exist_ok=True)
    jqe_data.write_shard(path, games, {"nodes": 1})
    return jqe_data.load_shard(path)[0]


def _selfplay_shard(path, seeds, *, target_version=None, fast_only=False):
    """A jqe shard rewritten in the self-play layout: a soft policy, a full-search flag and a root value."""
    arrays = _jqe_shard(path.with_suffix(".jqe.npz"), seeds)
    path.with_suffix(".jqe.npz").unlink()
    rows = len(arrays["move"])
    policy = np.zeros(len(arrays["legal"]), np.float32)
    for row in range(rows):
        first, last = arrays["legal_offsets"][row:row + 2]
        legal = arrays["legal"][first:last]
        policy[first:last] = 0.5 / len(legal)
        policy[first + int(np.flatnonzero(legal == arrays["move"][row])[0])] += 0.5
    extra = dict(policy=policy.astype(np.float16), full=np.arange(rows) % 2 == 0,
                 root_value=np.linspace(-0.5, 0.5, rows).astype(np.float16), selected=arrays["move"])
    if target_version is not None:
        extra["policy_target_version"] = np.int8(target_version)
    if fast_only:
        extra["full"][:] = False
    keep = {key: value for key, value in arrays.items() if key not in ("move", "score", "bound", "depth")}
    np.savez_compressed(path, **keep, **extra, meta=np.array(json.dumps({"format": learner.SELFPLAY_FORMAT})))
    return learner.load_selfplay(path)


def test_selfplay_batches_carry_soft_targets(tmp_path):
    arrays = _selfplay_shard(tmp_path / "worker-000" / "shard-000000.npz", (3, 4))
    rows = np.arange(min(12, len(arrays["result"])))
    batch = learner.selfplay_batch(arrays, rows, result_weight=0.75)
    weight = batch["policy_weight"]
    assert weight.tolist() == [float(row % 2 == 0) for row in rows]
    target = batch["policy_target"]
    assert torch.allclose(target[weight > 0].sum(1), torch.ones(int(weight.sum())), atol=1e-3)
    assert bool((target[weight == 0] == 0).all())
    assert bool((target[batch["legal_actions"] == ACTIONS] == 0).all())
    played = batch["legal_actions"].gather(1, target.argmax(1, keepdim=True)).squeeze(1)
    assert played[weight > 0].tolist() == arrays["selected"][rows][weight.numpy() > 0].tolist()
    wdl = batch["wdl"]
    assert torch.allclose(wdl.sum(1), torch.ones(len(rows)))
    value = torch.from_numpy(arrays["root_value"][rows].astype(np.float32))
    result = torch.from_numpy(arrays["result"][rows].astype(np.float32))
    # Positions of games stopped by the ply cap learn from the search value alone.
    capped = torch.from_numpy(arrays["game_capped"][arrays["game"][rows]])
    weight = torch.where(capped, 0.0, 0.75)
    assert torch.allclose(wdl[:, 0] - wdl[:, 2], weight * result + (1 - weight) * value, atol=1e-3)


def test_capped_games_keep_only_the_search_value(tmp_path):
    path = tmp_path / "worker-000" / "shard-000000.npz"
    arrays = _selfplay_shard(path, (8, 9))
    for capped in (False, True):
        arrays["capped"] = np.full(len(arrays["result"]), capped)
        batch = learner.selfplay_batch(arrays, np.arange(6), result_weight=0.75)
        value = torch.from_numpy(arrays["root_value"][:6].astype(np.float32))
        result = torch.from_numpy(arrays["result"][:6].astype(np.float32))
        expected = value if capped else 0.75 * result + 0.25 * value
        assert torch.allclose(batch["wdl"][:, 0] - batch["wdl"][:, 2], expected, atol=1e-3)


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
def test_fast_policy_weight_uses_native_targets_only(tmp_path, weight):
    arrays = _selfplay_shard(tmp_path / "shard-000000.npz", (10,))
    rows = np.arange(6)
    # Alternate full/fast in each pair: native targets, legacy targets, then empty native targets.
    arrays["target_version"][rows] = [2, 2, 1, 1, 2, 2]
    arrays["policy"][arrays["legal_offsets"][4]:arrays["legal_offsets"][6]] = 0
    baseline = learner.selfplay_batch(arrays, rows, 0.75)
    batch = learner.selfplay_batch(arrays, rows, 0.75, fast_policy_weight=weight)
    assert batch["policy_weight"].tolist() == [1, weight, 1, 0, 0, 0]
    assert torch.equal(batch["wdl"], baseline["wdl"])
    assert torch.equal(batch["value_weight"], baseline["value_weight"])
    for row, row_weight in enumerate(batch["policy_weight"]):
        start, stop = arrays["legal_offsets"][row:row + 2]
        label = arrays["policy"][start:stop].astype(np.float32)
        expected = label / label.sum() if row_weight else np.zeros_like(label)
        torch.testing.assert_close(batch["policy_target"][row, :len(label)], torch.from_numpy(expected))
        assert batch["policy_target"][row, len(label):].count_nonzero() == 0


def test_learner_trains_on_fast_only_replay_when_enabled(tmp_path):
    replay = tmp_path / "sp"
    _selfplay_shard(replay / "worker-000" / "shard-000000.npz", (10,), target_version=2, fast_only=True)
    config = ModelConfig.small()
    init = tmp_path / "init.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config)), init)
    for name, flags, expected_weight in [("baseline", [], 0.0), ("fast", ["--fast-policy-weight", "0.5"], 0.5)]:
        out = tmp_path / name
        learner.main(["--selfplay", str(replay), "--jqe-fraction", "0", "--out", str(out), "--init", str(init),
                      "--steps", "1", "--batch", "4", "--min-positions", "1", "--loader-workers", "0",
                      "--log-every", "1", *flags])
        events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        assert next(event["fast_policy_weight"] for event in events if event["event"] == "start") == expected_weight
        policy = next(event["policy"] for event in events if event["event"] == "train")
        assert np.isfinite(policy) and ((policy > 0) if expected_weight else (policy == 0))


def test_merged_batches_pad_to_one_width(tmp_path):
    arrays = _selfplay_shard(tmp_path / "a" / "worker-000" / "shard-000000.npz", (5,))
    one = learner.selfplay_batch(arrays, np.arange(4), 0.75)
    two = learner.selfplay_batch(arrays, np.arange(4, 6), 0.75)
    two["legal_actions"] = torch.nn.functional.pad(two["legal_actions"], (0, 16), value=ACTIONS)
    two["policy_target"] = torch.nn.functional.pad(two["policy_target"], (0, 16))
    merged = learner.merge(one, two)
    assert merged["legal_actions"].shape == (6, two["legal_actions"].shape[1])
    assert set(merged) == set(one) and bool((merged["legal_actions"][:4, one["legal_actions"].shape[1]:] == ACTIONS).all())


@pytest.mark.parametrize("teacher_policy_weight", [1.0, 0.375, 0.0])
def test_jqe_policy_weight_only_changes_the_policy_term(teacher_policy_weight):
    legal = torch.tensor([[1, 2]])
    wdl = torch.tensor([[0.6, 0.1, 0.3]])
    sp = dict(legal_actions=legal, target=torch.tensor([0]), wdl=wdl,
              policy_target=torch.tensor([[1.0, 0.0]]), policy_weight=torch.ones(1), value_weight=torch.ones(1))
    jqe = learner.add_jqe_weights(dict(legal_actions=legal, target=torch.tensor([1]), wdl=wdl),
                                 policy_weight=teacher_policy_weight)
    batch = learner.merge(sp, jqe)
    logits = torch.log(torch.tensor([[0.8, 0.2], [0.8, 0.2]]))
    value_logits = torch.zeros(2, 3)
    policy, outcome, shaped, extra = learner.losses(
        (logits, value_logits, value_logits), batch, "cpu", smoothing=0)
    expected = (-np.log(0.8) - teacher_policy_weight * np.log(0.2)) / (1 + teacher_policy_weight)
    assert policy.item() == pytest.approx(expected)
    assert extra["accuracy"].item() == pytest.approx(1 / (1 + teacher_policy_weight))
    assert outcome.item() == pytest.approx(np.log(3))
    assert shaped.item() == pytest.approx(np.log(3))
    assert batch["value_weight"].tolist() == [1.0, 1.0]


def test_fast_only_batch_normalizes_fractional_policy_weight():
    batch = dict(legal_actions=torch.tensor([[1, 2]]), policy_target=torch.tensor([[0.75, 0.25]]),
                 policy_weight=torch.tensor([0.5]), value_weight=torch.ones(1), wdl=torch.tensor([[1., 0., 0.]]))
    logits = torch.zeros(1, 2, requires_grad=True)
    values = torch.zeros(1, 3)
    policy, _, _, metrics = learner.losses((logits, values, values), batch, "cpu", smoothing=0)
    assert policy.item() == pytest.approx(np.log(2))
    assert metrics["accuracy"].item() == 1
    policy.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.25, 0.25]]))


@pytest.mark.parametrize("flag", ["--jqe-policy-weight", "--fast-policy-weight"])
@pytest.mark.parametrize("value", ["-0.1", "nan", "inf"])
def test_invalid_policy_weight_is_rejected(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        learner.parse_args(["--selfplay", "sp", "--jqe", "jqe", "--out", str(tmp_path), "--init", "init.pt",
                            flag, value])


def test_surprise_weights_follow_the_kl_and_keep_a_mean_of_one():
    legal = torch.tensor([[1, 2, 3], [1, 2, ACTIONS], [4, 5, 6], [7, 8, 9]])
    target = torch.tensor([[0.2, 0.3, 0.5], [0.9, 0.1, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.0, 0.0, 0.0]])
    prior = torch.log(torch.tensor([[0.6, 0.2, 0.2], [0.5, 0.5, 1.0], [1 / 3, 1 / 3, 1 / 3], [0.2, 0.3, 0.5]]))
    prior[1, 2] = -torch.inf  # a padded slot, as the packed policy returns it
    active = torch.tensor([1.0, 1.0, 1.0, 0.0])
    unchanged, _ = learner.surprise_weights(target, prior, legal, active, 0.0)
    assert unchanged.tolist() == pytest.approx(active.tolist())
    weights, mean = learner.surprise_weights(target, prior, legal, active, 0.5)
    p = target[:3].numpy().astype(np.float64)
    q = np.array([[0.6, 0.2, 0.2], [5 / 9, 5 / 9, 1.0], [1 / 3, 1 / 3, 1 / 3]])
    q[1, :2] = [0.5, 0.5]
    kl = np.array([sum(a * np.log(a / b) for a, b in zip(row_p, row_q) if a > 0) for row_p, row_q in zip(p, q)])
    assert mean.item() == pytest.approx(kl.mean(), rel=1e-5)
    assert weights[:3].numpy() == pytest.approx(0.5 + 0.5 * kl / kl.mean(), rel=1e-5)
    assert weights[3].item() == 0 and weights[:3].mean().item() == pytest.approx(1.0)
    assert weights[2].item() == pytest.approx(0.5)  # no surprise keeps only the uniform share


def test_surprise_weights_preserve_mixed_fast_and_full_policy_mass():
    legal = torch.tensor([[1, 2], [1, 2]])
    target = torch.tensor([[1., 0.], [0.5, 0.5]])
    base = torch.tensor([0.5, 1.0])
    weights, mean = learner.surprise_weights(target, torch.zeros(2, 2), legal, base, 0.5)
    assert mean.item() == pytest.approx(np.log(2) / 3)
    torch.testing.assert_close(weights, torch.tensor([1.0, 0.5]))


@pytest.mark.parametrize("value", ["-0.1", "1.5", "nan"])
def test_invalid_policy_surprise_weight_is_rejected(tmp_path, value):
    with pytest.raises(SystemExit):
        learner.parse_args(["--selfplay", "sp", "--jqe", "jqe", "--out", str(tmp_path), "--init", "init.pt",
                            "--policy-surprise-weight", value])


def test_learner_trains_with_policy_surprise_weighting(tmp_path, monkeypatch):
    monkeypatch.setattr(learner, "DataLoader", lambda dataset, *, batch_size, pin_memory, **kwargs:
                        torch.utils.data.DataLoader(dataset, batch_size=batch_size, pin_memory=pin_memory))
    selfplay, jqe, out = tmp_path / "sp", tmp_path / "jqe", tmp_path / "learner"
    for shard in range(3):
        _selfplay_shard(selfplay / "worker-000" / f"shard-{shard:06d}.npz", (20 + 2 * shard, 21 + 2 * shard))
        _jqe_shard(jqe / "worker-000" / f"shard-{shard:06d}.npz", (40 + shard,))
    torch.manual_seed(0)
    config = ModelConfig.small()
    init = tmp_path / "init.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config)), init)
    learner.main(["--selfplay", str(selfplay), "--jqe", str(jqe), "--out", str(out), "--batch", "16",
                  "--loader-workers", "0", "--shards-per-group", "2", "--log-every", "2", "--publish-every", "2",
                  "--snapshot-every", "4", "--min-positions", "10", "--reuse", "1000", "--warmup-steps", "2",
                  "--val-positions", "64", "--init", str(init), "--steps", "4", "--policy-surprise-weight", "0.5"])
    events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [event["policy_surprise_weight"] for event in events if event["event"] == "start"] == [0.5]
    surprise = [event["policy_surprise_kl"] for event in events if event["event"] == "train"]
    assert len(surprise) == 2 and all(np.isfinite(surprise)) and all(value >= 0 for value in surprise)


def test_learner_grafts_an_attention_bias_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(learner, "DataLoader", lambda dataset, *, batch_size, pin_memory, **kwargs:
                        torch.utils.data.DataLoader(dataset, batch_size=batch_size, pin_memory=pin_memory))
    selfplay, jqe, out = tmp_path / "sp", tmp_path / "jqe", tmp_path / "learner"
    for shard in range(3):
        _selfplay_shard(selfplay / "worker-000" / f"shard-{shard:06d}.npz", (20 + 2 * shard, 21 + 2 * shard))
        _jqe_shard(jqe / "worker-000" / f"shard-{shard:06d}.npz", (40 + shard,))
    torch.manual_seed(0)
    config = ModelConfig.small()
    init = tmp_path / "init.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config)), init)
    common = ["--selfplay", str(selfplay), "--jqe", str(jqe), "--out", str(out), "--batch", "16",
              "--loader-workers", "0", "--shards-per-group", "2", "--log-every", "2", "--publish-every", "2",
              "--snapshot-every", "4", "--min-positions", "10", "--reuse", "1000", "--warmup-steps", "2",
              "--val-positions", "64", "--attention-bias", "8", "--attention-bias-lr-scale", "10"]
    learner.main([*common, "--init", str(init), "--steps", "4"])
    published = torch.load(out / "step-0000004.pt", weights_only=True)
    assert published["model_config"]["attention_bias"] == 8
    assert any(key.startswith("attention_bias.") for key in published["model"])
    groups = torch.load(out / "learner.pt", weights_only=True)["optimizer"]["param_groups"]
    scaled = [group for group in groups if group.get("lr_scale") == 10]
    assert len(scaled) == 2 and all(group["lr"] == pytest.approx(10 * groups[0]["lr"]) for group in scaled)
    learner.main([*common, "--steps", "6"])
    assert torch.load(out / "learner.pt", weights_only=True)["step"] == 6
    events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [event["config"]["attention_bias"] for event in events if event["event"] == "start"] == [8, 8]


def test_auxiliary_targets_follow_the_game_record():
    arrays = dict(ply=np.array([0, 1, 2, 0, 1]), game=np.array([0, 0, 0, 1, 1]),
                  game_action_offsets=np.array([0, 3, 5]), game_actions=np.array([10, 11, 12, 20, 21], np.int16),
                  capped=np.array([False, False, False, True, True]))
    targets = learner.auxiliary_targets(arrays)
    assert targets["opponent_action"].tolist() == [11, 12, -1, 21, -1]
    assert targets["plies_left"].tolist() == [3, 2, 1, -1, -1]
    missing = learner.auxiliary_targets({key: value for key, value in arrays.items() if not key.startswith("game_a")})
    assert set(missing["opponent_action"].tolist()) == set(missing["plies_left"].tolist()) == {-1}


def test_selfplay_rows_carry_the_opponent_reply_and_plies_left(tmp_path):
    arrays = _selfplay_shard(tmp_path / "sp" / "worker-000" / "shard-000000.npz", (7, 8))
    batch = learner.selfplay_batch(arrays, np.arange(len(arrays["ply"])), 0.75)
    reply, left = batch["opponent_action"].numpy(), batch["plies_left"].numpy()
    same_game = arrays["game"][1:] == arrays["game"][:-1]
    assert (reply[:-1][same_game] == arrays["selected"][1:][same_game]).all()
    assert (reply[:-1][~same_game] == -1).all() and reply[-1] == -1
    assert bool(arrays["capped"].all()) and (left == -1).all()  # the fixture games stop at the ply cap
    uncapped = dict(arrays, capped=np.zeros_like(arrays["capped"]))
    uncapped.update(learner.auxiliary_targets(uncapped))
    left = learner.selfplay_batch(uncapped, np.arange(len(arrays["ply"])), 0.75)["plies_left"].numpy()
    lengths = np.diff(arrays["game_action_offsets"])[arrays["game"]]
    assert (left == lengths - arrays["ply"]).all() and (left[:-1][same_game] == left[1:][same_game] + 1).all()
    jqe = learner.add_jqe_weights(dict(legal_actions=batch["legal_actions"][:2], target=torch.tensor([0, 0]),
                                       wdl=batch["wdl"][:2]))
    assert jqe["opponent_action"].tolist() == [-1, -1] and jqe["plies_left"].tolist() == [-1, -1]


def test_auxiliary_losses_skip_rows_without_targets():
    logits = torch.zeros(3, ACTIONS)
    logits[0, 5] = 10.0
    batch = dict(opponent_action=torch.tensor([5, -1, 7]), plies_left=torch.tensor([50.0, -1.0, 100.0]))
    opponent, moves_left = learner.auxiliary_losses(logits, torch.tensor([0.5, 9.0, 0.0]), batch, torch.device("cpu"))
    expected = (torch.nn.functional.cross_entropy(logits[[0, 2]], torch.tensor([5, 7]), reduction="sum") / 2)
    torch.testing.assert_close(opponent, expected)
    torch.testing.assert_close(moves_left, torch.tensor(0.25))  # (0 + Huber(1.0)=0.5) / 2; the -1 row is ignored
    empty = dict(opponent_action=torch.tensor([-1]), plies_left=torch.tensor([-1.0]))
    assert [float(loss) for loss in learner.auxiliary_losses(logits[:1], torch.ones(1), empty, torch.device("cpu"))] == [0, 0]


def test_learner_trains_auxiliary_heads_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(learner, "DataLoader", lambda dataset, *, batch_size, pin_memory, **kwargs:
                        torch.utils.data.DataLoader(dataset, batch_size=batch_size, pin_memory=pin_memory))
    selfplay, jqe, out = tmp_path / "sp", tmp_path / "jqe", tmp_path / "learner"
    for shard in range(3):
        _selfplay_shard(selfplay / "worker-000" / f"shard-{shard:06d}.npz", (20 + 2 * shard, 21 + 2 * shard))
        _jqe_shard(jqe / "worker-000" / f"shard-{shard:06d}.npz", (40 + shard,))
    torch.manual_seed(0)
    config = ModelConfig.small()
    init = tmp_path / "init.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config)), init)
    common = ["--selfplay", str(selfplay), "--jqe", str(jqe), "--out", str(out), "--batch", "16",
              "--loader-workers", "0", "--shards-per-group", "2", "--log-every", "2", "--publish-every", "2",
              "--snapshot-every", "4", "--min-positions", "10", "--reuse", "1000", "--warmup-steps", "2",
              "--val-positions", "64", "--opponent-policy-weight", "0.15", "--moves-left-weight", "0.1",
              "--auxiliary-lr-scale", "10", "--attention-bias", "8", "--attention-bias-lr-scale", "10"]
    learner.main([*common, "--init", str(init), "--steps", "4"])
    published = torch.load(out / "step-0000004.pt", weights_only=True)
    assert published["model_config"]["auxiliary"] and published["model_config"]["attention_bias"] == 8
    learner.main([*common, "--steps", "6"])
    events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    train = [event for event in events if event["event"] == "train"]
    # The fixture games all stop at the ply cap, so only the opponent-reply head has targets here.
    assert len(train) == 3 and all(event["opponent_policy"] > 0 and event["moves_left"] == 0 for event in train)
    starts = [event for event in events if event["event"] == "start"]
    assert [(event["opponent_policy_weight"], event["moves_left_weight"]) for event in starts] == [(0.15, 0.1)] * 2


def test_learner_trains_publishes_and_resumes(tmp_path, monkeypatch):
    def inline_loader(dataset, *, batch_size, num_workers, pin_memory, **kwargs):
        # Check the legacy loader topology while running inline in restricted Windows environments.
        assert num_workers == (1 if isinstance(dataset, learner.JqeStream) else 0)
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, pin_memory=pin_memory)

    monkeypatch.setattr(learner, "DataLoader", inline_loader)
    writes = []
    atomic_save = learner.distill.atomic_save

    def record_save(state, path):
        writes.append((state["step"], path.name))
        atomic_save(state, path)

    monkeypatch.setattr(learner.distill, "atomic_save", record_save)
    selfplay, jqe, out = tmp_path / "sp", tmp_path / "jqe", tmp_path / "learner"
    for shard in range(3):
        _selfplay_shard(selfplay / "worker-000" / f"shard-{shard:06d}.npz", (20 + 2 * shard, 21 + 2 * shard))
        _jqe_shard(jqe / "worker-000" / f"shard-{shard:06d}.npz", (40 + shard,))
    torch.manual_seed(0)
    config = ModelConfig.small()
    init = tmp_path / "init.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config)), init)
    common = ["--selfplay", str(selfplay), "--jqe", str(jqe), "--out", str(out), "--batch", "16",
              "--loader-workers", "0", "--shards-per-group", "2", "--log-every", "2", "--publish-every", "2",
              "--snapshot-every", "4", "--min-positions", "10", "--reuse", "1000", "--warmup-steps", "2",
              "--val-positions", "64"]
    learner.main([*common, "--init", str(init), "--steps", "4"])
    state = torch.load(out / "learner.pt", weights_only=True)
    assert state["step"] == 4 and state["selfplay_consumed"] == 4 * 8
    published = torch.load(out / "last.pt", weights_only=True)
    assert published["model_config"] == asdict(config) and (out / "step-0000004.pt").is_file()
    learner.main([*common, "--steps", "6"])
    assert torch.load(out / "learner.pt", weights_only=True)["step"] == 6
    # Finishing on a snapshot, on a regular publication, and between publications all
    # commit one training state, one actor update and one snapshot for the final step.
    learner.main([*common, "--steps", "7"])
    for step in (0, 4, 6, 7):
        assert [name for i, name in writes if i == step] == ["learner.pt", "last.pt", f"step-{step:07}.pt"]
    assert [name for i, name in writes if i == 2] == ["learner.pt", "last.pt"]
    assert torch.load(out / "learner.pt", weights_only=True)["selfplay_consumed"] == 7 * 8
    events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [event["step"] for event in events if event["event"] == "train"] == [2, 4, 6]
    writes.clear()
    learner.main([*common, "--out", str(tmp_path / "zero"), "--init", str(init), "--steps", "0"])
    assert writes == [(0, "learner.pt"), (0, "last.pt"), (0, "step-0000000.pt")]


def test_zero_value_weight_rows_teach_the_policy_only(tmp_path):
    arrays = _selfplay_shard(tmp_path / "worker-000" / "shard-000000.npz", (12, 13))
    jqe = _jqe_shard(tmp_path / "jqe" / "worker-000" / "shard-000000.npz", (14,))
    from jieqi_rl import distill
    jqe_batch = distill.build_batch(jqe, np.arange(6), 0.7)
    jqe_batch = learner.add_jqe_weights(jqe_batch)
    torch.manual_seed(0)
    model = PolicyValueNet(ModelConfig.small()).eval()
    torch.nn.init.normal_(model.outcome[-1].weight)  # the outcome head starts at uniform WDL

    def outcome_loss(selfplay):
        batch = learner.merge(selfplay, jqe_batch)
        with torch.no_grad():
            heads = model(distill.model_input(batch, torch.device("cpu")), packed_policy=True, include_outcome=True)
        policy, outcome, shaped, _ = learner.losses(heads, batch, torch.device("cpu"), 0.0)
        return policy, outcome, shaped

    selfplay = learner.selfplay_batch(arrays, np.arange(6), 0.75, value_weight=0.0)
    flipped = dict(selfplay, wdl=selfplay["wdl"].flip(1))  # any self-play value target
    first, second = outcome_loss(selfplay), outcome_loss(flipped)
    assert torch.equal(first[1], second[1]) and torch.equal(first[2], second[2])
    assert torch.equal(first[0], second[0])
    counted = learner.selfplay_batch(arrays, np.arange(6), 0.75, value_weight=1.0)
    assert not torch.equal(outcome_loss(counted)[1], outcome_loss(dict(counted, wdl=counted["wdl"].flip(1)))[1])


def test_stopped_workers_leave_the_replay_window(tmp_path):
    import os
    for worker in range(3):
        for shard in range(6):
            path = tmp_path / f"worker-{worker:03d}" / f"shard-{shard:06d}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    old = os.stat(tmp_path / "worker-000" / "shard-000000.npz").st_mtime - 3600
    for path in (tmp_path / "worker-001").iterdir():
        os.utime(path, (old, old))
    window = learner.newest_shards([tmp_path], 4, stale_seconds=900)
    assert {path.parent.name for path in window} == {"worker-000", "worker-002"}
    assert [path.name for path in window if path.parent.name == "worker-000"] == ["shard-000004.npz", "shard-000005.npz"]


def test_selfplay_validation_holds_out_workers_and_keeps_the_same_sample_on_resume(tmp_path, monkeypatch):
    selfplay, archive, out = tmp_path / "sp", tmp_path / "archive", tmp_path / "learner"
    training = selfplay / "worker-001" / "shard-000000.npz"
    holdout = archive / "worker-001" / "shard-000000.npz"
    train_rows = len(_selfplay_shard(training, (35,))["result"])
    _selfplay_shard(holdout, (36, 37))
    with np.load(holdout, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["game_capped"][:] = (False, True)
    arrays["result"] = np.where(arrays["game"] == 0, 1 - 2 * arrays["black_to_move"], 0).astype(np.int8)
    np.savez_compressed(holdout, **arrays)
    other_path = holdout.with_name("shard-000001.npz")
    _selfplay_shard(other_path, (38,))
    manifest = tmp_path / "holdout.json"
    manifest.write_text(json.dumps([holdout.relative_to(tmp_path).as_posix()]), encoding="utf-8")
    excluded = frozenset({holdout.parent.resolve()})
    roots = [selfplay, selfplay / ".." / archive.name]
    assert learner.newest_shards(roots, 1, excluded_workers=excluded) == [training]
    assert learner.shard_count(roots, excluded_workers=excluded) == 1
    loaded = Counter()
    load_selfplay = learner.load_selfplay

    def track_shard(path, *args, **kwargs):
        loaded[path] += 1
        return load_selfplay(path, *args, **kwargs)

    monkeypatch.setattr(learner, "load_selfplay", track_shard)

    config = ModelConfig.small()
    init = tmp_path / "init.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config)), init)
    draws = tmp_path / "draw.json"
    draws.write_text("[[0.05, 0.15, 0.6], [0.06, 0.16, 0.7]]", encoding="utf-8")
    flags = ["--selfplay", str(selfplay), str(archive), "--out", str(out), "--jqe-fraction", "0", "--batch", "4",
             "--loader-workers", "0", "--log-every", "1", "--publish-every", "1", "--snapshot-every", "1",
             "--min-positions", "4", "--warmup-steps", "1", "--selfplay-value-target", "lambda",
             "--result-weight", "0.25", "--root-draw-fractions", str(draws),
             "--value-reference", str(init), "--value-reference-weight", "0.5"]
    learner.main([*flags, "--init", str(init), "--steps", "1", "--selfplay-val-manifest", str(manifest),
                  "--selfplay-val-positions", "9"])
    plan = out / "selfplay-validation.json"
    assert json.loads(plan.read_text(encoding="utf-8")) == {"shards": [str(holdout.resolve())], "positions": 9}
    learner.main([*flags, "--steps", "1"])
    learner.main([*flags, "--steps", "2"])
    events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    val = [event for event in events if event["event"] == "validation"]
    expected = min(9, int((arrays["game"] == 0).sum()))
    assert [event["step"] for event in val] == [0, 1, 1, 2]
    same_checkpoint = [event for event in val if event["step"] == 1]
    # Explicitly rerunning at the same limit still validates the restored checkpoint once.
    assert same_checkpoint[0] == same_checkpoint[1]
    assert {event["val_selfplay_positions"] for event in val} == {expected}
    assert {event["val_selfplay_positions_early"] for event in val} == {expected}
    assert val[0]["val_selfplay_outcome_log_loss"] == pytest.approx(np.log(3), abs=1e-5)
    assert val[0]["val_selfplay_outcome_brier"] == pytest.approx(2 / 3, abs=1e-5)
    assert val[0]["val_selfplay_value_mse"] == 1.0
    assert all(event["selfplay_generated"] == train_rows for event in events if event["event"] == "train")
    assert all(event["value_reference_kl"] >= 0 for event in events if event["event"] == "train")
    assert loaded == {training: 2, holdout: 3}
    with pytest.raises(ValueError, match="must match the saved validation plan"):
        learner.main([*flags, "--steps", "3", "--selfplay-val-positions", "10"])


def _native_gumbel_target(log_prior, visited, q, baseline, scale):
    """The native search target: prior logits plus (q - baseline) * scale on the visited moves."""
    logits = log_prior + torch.where(visited, (q - baseline) * scale, torch.zeros_like(q))
    return logits.softmax(-1)


def test_vmix_targets_recomplete_unvisited_moves_with_the_visited_mean():
    torch.manual_seed(3)
    rows, width, simulations, scale = 5, 40, 96, 17.55
    legal_actions = torch.arange(width).repeat(rows, 1)
    legal_actions[4, 30:] = ACTIONS  # a narrower row with padding
    legal = legal_actions < ACTIONS
    logits = (torch.randn(rows, width) * 1.5).masked_fill(~legal, -torch.inf)
    log_prior = logits.log_softmax(-1)
    order = (-log_prior).argsort(dim=1)
    visited = torch.zeros(rows, width, dtype=torch.bool)
    visited.scatter_(1, order[:, :6], True)
    v_hat = torch.full((rows,), 0.1)
    q = v_hat[:, None] - 0.02 - torch.rand(rows, width) * 0.15  # every visited q below the raw value
    q[2] = v_hat[2] - 0.3 - torch.rand(width) * 0.3  # an extreme row: visited targets in the float16 subnormals
    stored = _native_gumbel_target(log_prior, visited, q, v_hat[:, None], scale).half().float()  # shard dtype
    prior = log_prior.exp()
    weighted = (prior * q * visited).sum(1) / (prior * visited).sum(1)
    v_mix = (v_hat + simulations * weighted) / (1 + simulations)
    expected = _native_gumbel_target(log_prior, visited, q, v_mix[:, None], scale)
    weight = torch.ones(rows)
    weight[3] = 0  # a fast row without policy supervision keeps its target
    targets, share = learner.vmix_targets(stored, logits, legal_actions, weight, simulations)
    active = weight > 0
    assert torch.allclose(targets[active], expected[active], atol=2e-3)
    assert torch.equal(targets[3], stored[3])
    assert share == 1
    # The stored target leaks mass to unvisited moves; the completed one gives it back to the searched moves.
    assert ((stored * visited).sum(1)[active] < (prior * visited).sum(1)[active]).all()
    assert ((targets * visited).sum(1)[active] > (stored * visited).sum(1)[active]).all()
    assert torch.allclose(targets[legal.logical_not()], torch.zeros(()))


def test_vmix_targets_keep_rows_without_resolvable_unvisited_moves():
    legal_actions = torch.arange(8).repeat(2, 1)
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, -9.0, -9.5, -10.0, -10.5]] * 2)
    stored = logits.softmax(-1)
    targets, share = learner.vmix_targets(stored, logits, legal_actions, torch.ones(2), 96)
    assert torch.equal(targets, stored) and share == 0


def test_learning_rate_is_constant_by_default_and_cosine_with_a_final_fraction():
    args = learner.parse_args(["--selfplay", "sp", "--out", "out", "--init", "x.pt", "--jqe-fraction", "0",
                               "--lr", "1e-3", "--warmup-steps", "10", "--steps", "110"])
    assert learner.learning_rate(4, args) == pytest.approx(5e-4)
    assert learner.learning_rate(100, args) == pytest.approx(1e-3)
    args.final_lr_fraction = 0.02
    assert learner.learning_rate(9, args) == pytest.approx(1e-3)
    assert learner.learning_rate(60, args) == pytest.approx(0.02e-3 + 0.98e-3 * 0.5)
    assert learner.learning_rate(110, args) == pytest.approx(0.02e-3)


def test_infinite_stale_seconds_keep_stopped_workers_in_the_window(tmp_path):
    import os
    for worker in range(2):
        for shard in range(3):
            path = tmp_path / f"worker-{worker:03d}" / f"shard-{shard:06d}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    old = os.stat(tmp_path / "worker-000" / "shard-000000.npz").st_mtime - 86400
    for path in (tmp_path / "worker-001").iterdir():
        os.utime(path, (old, old))
    assert len(learner.newest_shards([tmp_path], 100, stale_seconds=900)) == 3
    assert len(learner.newest_shards([tmp_path], 100, stale_seconds=float("inf"))) == 6


def test_learner_recompletes_targets_with_vmix_and_decays_the_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(learner, "DataLoader", lambda dataset, *, batch_size, pin_memory, **kwargs:
                        torch.utils.data.DataLoader(dataset, batch_size=batch_size, pin_memory=pin_memory))
    selfplay, jqe, out = tmp_path / "sp", tmp_path / "jqe", tmp_path / "learner"
    for shard in range(3):
        _selfplay_shard(selfplay / "worker-000" / f"shard-{shard:06d}.npz", (20 + 2 * shard, 21 + 2 * shard))
        _jqe_shard(jqe / "worker-000" / f"shard-{shard:06d}.npz", (40 + shard,))
    torch.manual_seed(0)
    config = ModelConfig.small()
    init = tmp_path / "init.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config)), init)
    calls = []
    original = learner.vmix_targets
    monkeypatch.setattr(learner, "vmix_targets", lambda *args, **kwargs: calls.append(args[4]) or original(*args, **kwargs))
    learner.main(["--selfplay", str(selfplay), "--jqe", str(jqe), "--out", str(out), "--batch", "16",
                  "--loader-workers", "0", "--shards-per-group", "2", "--log-every", "2", "--publish-every", "2",
                  "--snapshot-every", "4", "--min-positions", "10", "--reuse", "1000", "--warmup-steps", "2",
                  "--val-positions", "64", "--init", str(init), "--steps", "4", "--policy-vmix-reference", str(init),
                  "--policy-vmix-simulations", "128", "--final-lr-fraction", "0.1", "--stale-seconds", "inf",
                  "--window-refresh-seconds", "600"])
    assert calls == [128] * 4
    events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    start = next(event for event in events if event["event"] == "start")
    assert start["policy_vmix_reference"] == str(init) and start["final_lr_fraction"] == 0.1
    train = [event for event in events if event["event"] == "train"]
    assert len(train) == 2 and all(0 <= event["policy_vmix_share"] <= 1 for event in train)


def test_actor_reference_reloads_a_replaced_actor_file(tmp_path):
    import os
    config = ModelConfig.small()
    actor = tmp_path / "last.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config), step=5), actor)
    reference = learner.ActorReference(actor, torch.device("cpu"))
    assert reference.step == 5 and not reference.refresh()
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config), step=7), actor)
    stamp = os.stat(actor).st_mtime_ns + 10_000_000
    os.utime(actor, ns=(stamp, stamp))
    assert reference.refresh() and reference.step == 7
    assert list(reference.models) == [5, 7] and reference.models[7] is reference.model  # the replaced actor stays


def test_learner_recompletes_only_the_reference_actors_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(learner, "DataLoader", lambda dataset, *, batch_size, pin_memory, **kwargs:
                        torch.utils.data.DataLoader(dataset, batch_size=batch_size, pin_memory=pin_memory))
    selfplay, out = tmp_path / "sp", tmp_path / "learner"
    for shard in range(2):
        path = selfplay / "worker-000" / f"shard-{shard:06d}.npz"
        _selfplay_shard(path, (20 + 2 * shard, 21 + 2 * shard))
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        arrays["checkpoint_step"] = np.where(np.arange(len(arrays["result"])) % 3 == 0, 5, 3).astype(np.int32)
        np.savez_compressed(path, **arrays)
    torch.manual_seed(0)
    config = ModelConfig.small()
    actor = tmp_path / "actor.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config), step=5), actor)
    older = tmp_path / "older.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config), step=3), older)
    seen = []
    original = learner.vmix_targets
    monkeypatch.setattr(learner, "vmix_targets", lambda *args, **kwargs: seen.append(args[3].clone()) or original(*args, **kwargs))
    learner.main(["--selfplay", str(selfplay), "--out", str(out), "--batch", "16", "--jqe-fraction", "0",
                  "--loader-workers", "0", "--shards-per-group", "2", "--log-every", "2", "--publish-every", "2",
                  "--snapshot-every", "2", "--min-positions", "10", "--reuse", "1000", "--warmup-steps", "2",
                  "--init", str(actor), "--steps", "2", "--policy-vmix-reference", str(actor), "--policy-vmix-match-step",
                  "--policy-vmix-extra-reference", str(older)])
    # Each step re-completes the step-3 rows with the older actor and the step-5 rows with the live one.
    assert len(seen) == 4 and all(bool((weights[weights > 0] == 1).all()) for weights in seen)
    events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    start = next(event for event in events if event["event"] == "start")
    assert start["vmix_actor_step"] == 5 and start["vmix_actor_steps"] == [3, 5] and start["policy_vmix_match_step"]
    train = [event for event in events if event["event"] == "train"]
    assert train and all(event["policy_vmix_matched"] == 1 for event in train)


def test_recent_reuse_bounds_consumption_by_positions_written_since_start():
    args = learner.parse_args(["--selfplay", "sp", "--out", "out", "--init", "x.pt", "--jqe-fraction", "0",
                               "--reuse", "4", "--recent-reuse", "1.5", "--recent-reuse-allowance", "1000"])
    base = (900_000, 50_000)  # a long history on disk: --reuse 4 alone never binds
    assert not learner.reuse_exceeded(51_000, 900_000, args, base)  # the allowance covers the window
    assert learner.reuse_exceeded(51_001, 900_000, args, base)
    assert not learner.reuse_exceeded(51_000 + 1_500, 901_000, args, base)  # 1.5 rows per new position
    assert learner.reuse_exceeded(51_000 + 1_501, 901_000, args, base)
    assert learner.recent_reuse(53_000, 902_000, base) == pytest.approx(1.5)
    assert learner.reuse_exceeded(10, 2, args, None)  # the all-history bound still applies
    args.recent_reuse = None
    assert not learner.reuse_exceeded(10**6, 900_000, args, base)
    with pytest.raises(SystemExit):
        learner.parse_args(["--selfplay", "sp", "--out", "out", "--init", "x.pt", "--recent-reuse", "0"])


def test_learner_accounts_for_next_batch_and_resumes_on_new_replay(tmp_path, monkeypatch):
    sp, out = tmp_path / "sp", tmp_path / "learner"
    rows = len(_versioned_shard(sp / "worker-000/shard-000000.npz", (31, 33), 2)["result"])
    batch = (rows // 2) + 1  # the existing window funds one full batch; the second exceeds 1:1
    config = ModelConfig.small()
    actor = tmp_path / "init.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config), step=10), actor)
    heldout = tmp_path / "holdout/worker-999/shard-000000.npz"
    _versioned_shard(heldout, (117, 119), 2)
    with np.load(heldout, allow_pickle=False) as data:
        validation_rows = dict(data)
    validation_rows["game_capped"][0] = False
    np.savez_compressed(heldout, **validation_rows)
    manifest = tmp_path / "holdout.json"
    manifest.write_text(json.dumps([str(heldout)]))
    args = ["--selfplay", str(sp), "--out", str(out), "--init", str(actor), "--init-step",
            "--jqe-fraction", "0", "--batch", str(batch), "--min-positions", "1", "--min-target-version", "2",
            "--reuse", "1", "--log-every", "1", "--publish-every", "1", "--snapshot-every", "2",
            "--steps", "12", "--loader-workers", "0", "--selfplay-val-manifest", str(manifest),
            "--selfplay-val-positions", "16"]
    monkeypatch.setattr(learner.time, "sleep", lambda _: pytest.fail("waiting for another training batch"))
    with pytest.raises(pytest.fail.Exception, match="waiting for another training batch"):
        learner.main(args)
    state = torch.load(out / "learner.pt", weights_only=True)
    assert (state["step"], state["start_step"], state["selfplay_consumed"]) == (11, 10, batch)
    assert state["selfplay_replay"]["rows"] == rows
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert any(r["event"] == "wait" and r["reason"] == "reuse" for r in log)
    assert [r["step"] for r in log if r.get("initial_actor")] == [10]
    assert not (out / "step-0000010.pt").exists()
    added = len(_versioned_shard(sp / "worker-000/shard-000001.npz", (35, 37), 2)["result"])
    learner.main(args)
    final = torch.load(out / "learner.pt", weights_only=True)
    assert (final["step"], final["selfplay_consumed"], final["selfplay_replay"]["rows"]) == (12, 2*batch, rows+added)
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log if r.get("initial_actor")] == [10]


def _versioned_shard(path, seeds, version, step=-1):
    """A self-play fixture shard tagged with a policy target version and an actor step."""
    arrays = _selfplay_shard(path, seeds)
    with np.load(path, allow_pickle=False) as data:
        stored = dict(data)
    stored["checkpoint_step"] = np.full(len(stored["result"]), step, np.int32)
    if version > 1:
        stored["policy_target_version"] = np.array(version, np.int8)
    np.savez_compressed(path, **stored)
    return arrays


def test_vmix_targets_count_the_played_winner_as_visited():
    # The halving winner's q equals the raw value, so its log ratio matches the unvisited moves exactly.
    width, simulations, scale, v_hat = 44, 96, 17.55, 0.1
    legal_actions = torch.arange(width)[None]
    prior = torch.full((1, width), 0.65 / (width - 1))
    prior[0, 0] = 0.35
    log_prior = prior.log()
    visited = torch.zeros(1, width, dtype=torch.bool)
    visited[0, :8] = True
    q = torch.full((1, width), -0.1)
    q[0, 0] = v_hat
    stored = _native_gumbel_target(log_prior, visited, q, v_hat, scale).half().float()
    mean = (prior * q * visited).sum() / (prior * visited).sum()
    expected = _native_gumbel_target(log_prior, visited, q, (v_hat + simulations * mean) / (1 + simulations), scale)
    guessed, _ = learner.vmix_targets(stored, log_prior, legal_actions, torch.ones(1), simulations)
    assert guessed[0, 0] < stored[0, 0] < expected[0, 0] - 0.1  # without the hint the best move loses mass
    hinted, share = learner.vmix_targets(stored, log_prior, legal_actions, torch.ones(1), simulations,
                                         searched_action=torch.tensor([0]))
    assert share == 1 and torch.allclose(hinted, expected, atol=2e-3)
    unknown, _ = learner.vmix_targets(stored, log_prior, legal_actions, torch.ones(1), simulations,
                                      searched_action=torch.tensor([-1]))
    assert torch.equal(unknown, guessed)


def test_load_selfplay_marks_target_versions_and_post_opening_winners(tmp_path):
    path = tmp_path / "worker-000" / "shard-000000.npz"
    _versioned_shard(path, (12,), 2)
    with np.load(path, allow_pickle=False) as data:
        stored = dict(data)
    stored["meta"] = np.array(json.dumps({"format": learner.SELFPLAY_FORMAT, "opening_plies": 3, "temperature": 1}))
    np.savez_compressed(path, **stored)
    arrays = learner.load_selfplay(path)
    assert (arrays["target_version"] == 2).all()
    assert np.array_equal(arrays["searched"], np.where(arrays["ply"] >= 3, arrays["selected"], -1))
    assert np.array_equal(arrays["seed"], stored["game_seed"][stored["game"]])
    batch = learner.selfplay_batch(arrays, np.arange(4), 0.75)
    assert batch["target_version"].tolist() == [2] * 4
    assert batch["searched_action"].tolist() == arrays["searched"][:4].tolist() and -1 in arrays["searched"]
    legacy_path = tmp_path / "worker-001" / "shard-000000.npz"
    _selfplay_shard(legacy_path, (13,))
    legacy = learner.load_selfplay(legacy_path)
    assert (legacy["target_version"] == 1).all() and (legacy["searched"] == -1).all()


def test_selfplay_stream_keeps_native_targets_and_drops_held_out_games_under_any_name(tmp_path):
    import os
    selfplay, archive = tmp_path / "sp", tmp_path / "archive"
    _versioned_shard(selfplay / "worker-000" / "shard-000000.npz", (20,), 1, step=3)
    valid = _versioned_shard(selfplay / "worker-001" / "shard-000000.npz", (21,), 2, step=7)
    held_out = archive / "worker-002" / "shard-000000.npz"
    _versioned_shard(held_out, (22,), 2, step=9)
    linked = selfplay / "worker-002" / "shard-000000.npz"
    linked.parent.mkdir(parents=True)
    os.link(held_out, linked)  # how the sealed holdout shares files with the live replay
    excluded = frozenset({held_out.parent.resolve()})
    count = learner.ReplayCount([selfplay], min_target_version=2, excluded_workers=excluded,
                                excluded_seeds=np.array([22], dtype=np.uint64))
    assert count() == len(valid["result"])
    assert linked in learner.newest_shards([selfplay], 10, excluded_workers=excluded)  # paths alone miss the link
    stream = learner.SelfplayStream(
        [selfplay], 4, window_shards=10, shards_per_group=1, result_weight=0.25, seed=5, rank=0, world_size=1,
        excluded_workers=excluded, min_target_version=2, excluded_seeds=learner.validation_seeds([held_out]))
    batches = [batch for batch, _ in zip(stream, range(12))]
    assert {step for batch in batches for step in batch["checkpoint_step"].tolist()} == {7}


def test_replay_count_reads_each_shard_once_and_resumes_from_its_marks(tmp_path, monkeypatch):
    rows = [len(_selfplay_shard(tmp_path / "worker-000" / f"shard-{shard:06d}.npz", (30 + shard,))["result"])
            for shard in range(2)]
    rows.append(len(_selfplay_shard(tmp_path / "worker-001" / "shard-000000.npz", (32,))["result"]))
    _selfplay_shard(tmp_path / "worker-002" / "shard-000000.npz", (33,))
    excluded = frozenset({(tmp_path / "worker-002").resolve()})
    count = learner.ReplayCount([tmp_path], refresh_seconds=0, excluded_workers=excluded)
    assert count() == sum(rows)
    rows.append(len(_selfplay_shard(tmp_path / "worker-001" / "shard-000001.npz", (34,))["result"]))
    assert count() == sum(rows)
    monkeypatch.setattr(learner, "_shard_rows", lambda path: pytest.fail(f"recounted {path}"))
    resumed = learner.ReplayCount([tmp_path], refresh_seconds=0, state=count.state(), excluded_workers=excluded)
    assert resumed() == sum(rows)


def test_learner_trains_native_targets_without_relabel_and_resumes_its_replay_count(tmp_path, monkeypatch):
    monkeypatch.setattr(learner, "DataLoader", lambda dataset, *, batch_size, pin_memory, **kwargs:
                        torch.utils.data.DataLoader(dataset, batch_size=batch_size, pin_memory=pin_memory))
    selfplay, out = tmp_path / "sp", tmp_path / "learner"
    first = sum(len(_versioned_shard(selfplay / "worker-000" / f"shard-{shard:06d}.npz",
                                     (20 + 2 * shard, 21 + 2 * shard), 2, step=5)["result"]) for shard in range(2))
    config = ModelConfig.small()
    actor = tmp_path / "actor.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config), step=5), actor)
    common = ["--selfplay", str(selfplay), "--out", str(out), "--batch", "16", "--jqe-fraction", "0",
              "--loader-workers", "0", "--shards-per-group", "2", "--log-every", "2", "--publish-every", "2",
              "--snapshot-every", "2", "--min-positions", "10", "--reuse", "1000", "--warmup-steps", "2",
              "--policy-vmix-reference", str(actor), "--min-target-version", "2",
              "--recent-reuse", "100", "--recent-reuse-allowance", "64"]
    learner.main([*common, "--init", str(actor), "--steps", "2"])
    state = torch.load(out / "learner.pt", weights_only=True)
    assert state["selfplay_replay"]["rows"] == first and tuple(state["selfplay_reuse_base"]) == (first, 0)
    later = len(_versioned_shard(selfplay / "worker-000" / "shard-000002.npz", (30, 31), 2, step=5)["result"])
    learner.main([*common, "--steps", "4"])
    events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    starts = [event for event in events if event["event"] == "start"]
    assert [event["min_target_version"] for event in starts] == [2, 2]
    assert [event["recent_reuse_base"] for event in starts] == [None, [first, 0]]  # the run keeps its base
    train = [event for event in events if event["event"] == "train"]
    assert [event["step"] for event in train] == [2, 4] and all(event["policy_vmix_share"] == 0 for event in train)
    assert train[-1]["selfplay_generated"] == first + later
    with pytest.raises(SystemExit):
        learner.parse_args(["--selfplay", "sp", "--out", "out", "--init", "x.pt", "--min-target-version", "3"])


def test_learner_continues_the_init_step_count_with_new_value_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(learner, "DataLoader", lambda dataset, *, batch_size, pin_memory, **kwargs:
                        torch.utils.data.DataLoader(dataset, batch_size=batch_size, pin_memory=pin_memory))
    selfplay, jqe, out = tmp_path / "sp", tmp_path / "jqe", tmp_path / "learner"
    for shard in range(3):
        _selfplay_shard(selfplay / "worker-000" / f"shard-{shard:06d}.npz", (20 + 2 * shard, 21 + 2 * shard))
        _jqe_shard(jqe / "worker-000" / f"shard-{shard:06d}.npz", (40 + shard,))
    torch.manual_seed(0)
    config = ModelConfig.small()
    init = tmp_path / "init.pt"
    torch.save(dict(model=PolicyValueNet(config).state_dict(), model_config=asdict(config), step=90000), init)
    common = ["--selfplay", str(selfplay), "--jqe", str(jqe), "--out", str(out), "--batch", "16",
              "--loader-workers", "0", "--shards-per-group", "2", "--log-every", "1", "--publish-every", "2",
              "--snapshot-every", "4", "--min-positions", "10", "--reuse", "1000", "--warmup-steps", "4",
              "--val-positions", "64", "--opponent-policy-weight", "0.15", "--moves-left-weight", "0.1",
              "--selfplay-value-target", "lambda", "--value-root", "improved", "--value-luck-correction"]
    learner.main([*common, "--init", str(init), "--init-step", "--steps", "90004"])
    assert torch.load(out / "step-0090004.pt", weights_only=True)["step"] == 90004
    learner.main([*common, "--steps", "90006"])
    train = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    train = [event for event in train if event["event"] == "train"]
    assert [event["step"] for event in train] == list(range(90001, 90007))
    # Warmup counts from the init step, which the learner state keeps across the resume.
    assert torch.load(out / "learner.pt", weights_only=True)["start_step"] == 90000
    args = SimpleNamespace(lr=1.0, warmup_steps=4, final_lr_fraction=None)
    assert [learner.learning_rate(step - 90000, args) for step in (90000, 90003, 90005)] == [.25, 1, 1]
