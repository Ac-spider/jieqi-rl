import json
import random
from dataclasses import asdict

import numpy as np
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


def test_learner_trains_publishes_and_resumes(tmp_path):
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
