import random

import numpy as np
import pytest
import torch

from jieqi_rl import distill, jqe_data
from jieqi_rl.model import ACTIONS, collate


class _RandomEngine:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def new_game(self):
        pass

    def search(self, observation, nodes):
        # Alternate exact scores with searches that returned no score.
        bound = jqe_data.NO_SCORE if len(observation.history) % 5 == 0 else 0
        return jqe_data.SearchLabel(self.rng.choice(observation.legal_actions), 7 * len(observation.history), bound, 3)

    def close(self):
        pass


def _shard(path, seeds, plies=40):
    engines = [_RandomEngine(seeds[0]), _RandomEngine(seeds[0] + 1)]
    games = [jqe_data.play_game(seed, engines, nodes=1, opening=2, max_plies=plies) for seed in seeds]
    path.parent.mkdir(parents=True, exist_ok=True)
    jqe_data.write_shard(path, games, {"nodes": 1})
    return jqe_data.load_shard(path)[0]


def test_batches_match_the_search_collate(tmp_path):
    arrays = _shard(tmp_path / "worker-000" / "shard-000000.npz", (5, 6, 7))
    rows = np.array([0, 3, len(arrays["move"]) - 1, 1, 17])
    batch = distill.build_batch(arrays, rows, score_weight=0.7)
    reference = collate([jqe_data.observation_at(arrays, int(row)) for row in rows])
    assert torch.equal(batch["board"].long(), reference.board)
    assert torch.equal(batch["global_features"], reference.global_features)
    assert torch.equal(batch["history"].long(), reference.history)
    assert torch.equal(batch["history_valid"], reference.history_valid)
    assert torch.equal(batch["black_to_move"], reference.black_to_move)
    width = reference.legal_actions.shape[1]
    legal = batch["legal_actions"].long()
    assert legal.shape[1] % distill.LEGAL_BUCKET == 0 and legal.shape[1] >= width
    assert torch.equal(legal[:, :width], reference.legal_actions)
    assert bool((legal[:, width:] == ACTIONS).all())
    chosen = legal.gather(1, batch["target"][:, None]).squeeze(1)
    assert chosen.tolist() == arrays["move"][rows].tolist()


def test_concatenated_shards_keep_each_position(tmp_path):
    one = _shard(tmp_path / "worker-000" / "shard-000000.npz", (1, 2))
    two = _shard(tmp_path / "worker-000" / "shard-000001.npz", (3,))
    joined = distill.concat_shards([one, two])
    rows = np.arange(len(two["move"]))
    alone = distill.build_batch(two, rows, 0.7)
    shifted = distill.build_batch(joined, rows + len(one["move"]), 0.7)
    for key in alone:
        assert torch.equal(alone[key], shifted[key]), key


def test_value_targets_mix_score_and_result():
    targets = distill.value_targets(np.array([0, 0, 32000, 500]), np.array([0, jqe_data.NO_SCORE, 1, -1]),
                                    np.array([-1, 1, 0, 1]), 0.7)
    assert np.allclose(targets[0], [0.35, 0.0, 0.65])
    assert np.allclose(targets[1], [1.0, 0.0, 0.0])  # no score: the result alone
    assert np.allclose(targets[2], [0.7, 0.3, 0.0])  # a mate score is a certain win
    win = 1 / (1 + np.exp(-500 / 430))
    assert np.allclose(targets[3], [0.7 * win + 0.3, 0.0, 0.7 * (1 - win)])
    assert np.allclose(targets.sum(axis=1), 1)


def test_validation_shards_never_train(tmp_path):
    for worker in range(3):
        for shard in range(400):
            path = tmp_path / f"worker-{worker:03d}" / f"shard-{shard:06d}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    train, held = (distill.list_shards([tmp_path], validation=flag) for flag in (False, True))
    assert held and not set(train) & set(held) and len(train) + len(held) == 1200


def test_training_runs_and_resumes(tmp_path):
    data = tmp_path / "data"
    for shard in range(3):
        _shard(data / "worker-000" / f"shard-{shard:06d}.npz", (10 * shard + 1, 10 * shard + 2))
    out = tmp_path / "run"
    small = ["--width", "32", "--layers", "2", "--heads", "4", "--ffn-width", "64", "--history-width", "16",
             "--history-heads", "2", "--action-width", "16", "--batch", "16", "--loader-workers", "0",
             "--shards-per-group", "2", "--log-every", "2", "--val-every", "4", "--save-every", "2",
             "--snapshot-every", "4", "--warmup-steps", "2"]
    distill.main(["--data", str(data), "--out", str(out), "--steps", "4", *small])
    first = torch.load(out / "last.pt", weights_only=True)
    assert first["step"] == 4 and first["positions"] == 64 and (out / "step-0000004.pt").is_file()
    distill.main(["--data", str(data), "--out", str(out), "--steps", "6", *small])
    second = torch.load(out / "last.pt", weights_only=True)
    assert second["step"] == 6 and second["model_config"] == first["model_config"]
    events = [line for line in (out / "log.jsonl").read_text().splitlines() if '"event": "train"' in line]
    assert len(events) == 3


@pytest.mark.parametrize("bad", [ACTIONS - 1, ACTIONS])  # ACTIONS is also the legal-move padding
def test_targets_reject_a_move_outside_the_legal_list(tmp_path, bad):
    arrays = _shard(tmp_path / "worker-000" / "shard-000000.npz", (4,))
    arrays["move"] = arrays["move"].copy()
    arrays["move"][0] = bad
    with pytest.raises(ValueError, match="legal moves"):
        distill.build_batch(arrays, np.array([0]), 0.7)
