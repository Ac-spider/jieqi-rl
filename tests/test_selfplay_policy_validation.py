import json
import math

import numpy as np
import pytest
import torch

from jieqi_rl.learner import SelfplayValidation
from jieqi_rl.model import ACTIONS


def shard(path, policies, full, capped, version=None):
    rows = len(policies)
    arrays = dict(
        meta=np.array(json.dumps({"format": "selfplay-1"})),
        board=np.zeros((rows, 90), np.uint8), global_features=np.zeros((rows, 1), np.float32),
        history=np.empty((0, 6), np.uint8), history_offsets=np.zeros(rows + 1, np.int64),
        black_to_move=np.zeros(rows, bool), result=np.ones(rows, np.int8), ply=np.zeros(rows, np.int16),
        game=np.arange(rows), game_capped=np.array(capped), selected=np.ones(rows, np.int16),
        legal=np.tile([1, 2], rows), legal_offsets=np.arange(0, 2 * rows + 1, 2),
        root_value=np.zeros(rows), policy=np.array(policies).flatten(), full=np.array(full),
    )
    if version is not None:
        arrays["policy_target_version"] = np.array(version)
    np.savez(path, **arrays)
    return path


class FixedPolicy(torch.nn.Module):
    def forward(self, batch, *, include_outcome=False, packed_policy=False, value_only=False):
        assert include_outcome and not self.training
        outcome = torch.zeros((len(batch.board), 3))
        if value_only:
            return outcome
        assert packed_policy
        logits = torch.where(batch.legal_actions == 1, math.log(3), 0.0)
        return logits.masked_fill(batch.legal_actions == ACTIONS, -torch.inf), outcome, outcome


def test_policy_kl_uses_frozen_full_and_native_fast_targets(tmp_path):
    current = shard(tmp_path / "current.npz", [[3, 1], [0, 1], [1, 0], [0, 0], [0, 1]],
                    [True, False, True, False, True], [False, False, False, False, True], 2)
    legacy = shard(tmp_path / "legacy.npz", [[1, 1], [0, 1]], [True, False], [False, False])
    model = FixedPolicy()
    validation = SelfplayValidation([current, legacy], positions=100, batch_size=2)
    metrics = validation(model, torch.device("cpu"))
    assert model.training
    assert metrics["val_selfplay_positions"] == 6
    assert metrics["val_selfplay_value_mse"] == 1
    assert metrics["val_selfplay_policy_positions_full"] == 3
    assert metrics["val_selfplay_policy_positions_fast"] == 1
    # The model predicts (3/4, 1/4). The three full targets are that prediction, (1, 0) and (1/2, 1/2).
    expected_full = (math.log(4 / 3) + 0.5 * math.log(4 / 3)) / 3
    assert metrics["val_selfplay_policy_kl_full"] == pytest.approx(expected_full)
    assert metrics["val_selfplay_policy_kl_fast"] == pytest.approx(math.log(4))


def test_validation_without_eligible_fast_rows_keeps_count_and_omits_kl(tmp_path):
    legacy = shard(tmp_path / "old.npz", [[0, 1]], [False], [False])
    metrics = SelfplayValidation([legacy], positions=1, batch_size=1)(FixedPolicy(), torch.device("cpu"))
    assert metrics["val_selfplay_positions"] == 1
    for group in ("full", "fast"):
        assert metrics[f"val_selfplay_policy_positions_{group}"] == 0
        assert f"val_selfplay_policy_kl_{group}" not in metrics
