import json
import random
from collections import Counter
from dataclasses import asdict

import numpy as np
import pytest
import torch

from jieqi_rl import jqe_data, learner
from jieqi_rl.model import ACTIONS, ModelConfig, PolicyValueNet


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


def _selfplay_shard(path, seeds):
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


def test_merged_batches_pad_to_one_width(tmp_path):
    arrays = _selfplay_shard(tmp_path / "a" / "worker-000" / "shard-000000.npz", (5,))
    one = learner.selfplay_batch(arrays, np.arange(4), 0.75)
    two = learner.selfplay_batch(arrays, np.arange(4, 6), 0.75)
    two["legal_actions"] = torch.nn.functional.pad(two["legal_actions"], (0, 16), value=ACTIONS)
    two["policy_target"] = torch.nn.functional.pad(two["policy_target"], (0, 16))
    merged = learner.merge(one, two)
    assert merged["legal_actions"].shape == (6, two["legal_actions"].shape[1])
    assert set(merged) == set(one) and bool((merged["legal_actions"][:4, one["legal_actions"].shape[1]:] == ACTIONS).all())


def test_learner_trains_publishes_and_resumes(tmp_path, monkeypatch):
    def inline_loader(dataset, *, batch_size, num_workers, pin_memory, **kwargs):
        # Check the legacy loader topology while running inline in restricted Windows environments.
        assert num_workers == (1 if isinstance(dataset, learner.JqeStream) else 0)
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, pin_memory=pin_memory)

    monkeypatch.setattr(learner, "DataLoader", inline_loader)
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
    events = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [event["step"] for event in events if event["event"] == "train"] == [2, 4, 6]


def test_zero_value_weight_rows_teach_the_policy_only(tmp_path):
    arrays = _selfplay_shard(tmp_path / "worker-000" / "shard-000000.npz", (12, 13))
    jqe = _jqe_shard(tmp_path / "jqe" / "worker-000" / "shard-000000.npz", (14,))
    from jieqi_rl import distill
    jqe_batch = distill.build_batch(jqe, np.arange(6), 0.7)
    one_hot = torch.zeros(jqe_batch["legal_actions"].shape)
    one_hot.scatter_(1, jqe_batch["target"][:, None], 1.0)
    jqe_batch.update(policy_target=one_hot, policy_weight=torch.ones(6), value_weight=torch.ones(6))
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
    assert {event["step"] for event in val} == {0, 1, 2}
    same_checkpoint = [event for event in val if event["step"] == 1]
    assert len(same_checkpoint) == 3 and all(event == same_checkpoint[0] for event in same_checkpoint)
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
