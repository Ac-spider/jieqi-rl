import numpy as np
import pytest
import torch

from jieqi_rl.model import ACTIONS, EVENT_BYTES, GLOBAL_FEATURES, HISTORY_LENGTH, SQUARES
from jieqi_rl.model import EncodedObservation, ModelConfig, PolicyValueNet, collate
from jieqi_rl.ppo import Decision, Sample
from jieqi_rl.rollout_batch import RolloutBatch


def make_sample(piece, recent_events, legal, result, target):
    history = np.zeros((recent_events, EVENT_BYTES), dtype=np.uint8)
    history[:, 0] = piece
    history[:, 1] = piece + 1
    encoded = EncodedObservation(
        board=np.full(SQUARES, piece, dtype=np.uint8),
        global_features=np.full(GLOBAL_FEATURES, piece / 8, dtype=np.float32),
        history=history,
        black_to_move=bool(piece % 2),
        legal_actions=np.array(legal, dtype=np.int16),
    )
    return Sample(Decision(encoded, legal[-1], -piece / 4, 0.0), piece / 2, target, result)


def test_rollout_minibatch_matches_legacy_collation_and_keeps_soft_and_hard_targets():
    samples = [
        make_sample(1, 0, [12], 0, (0.5, 0.5, 0.0)),
        make_sample(2, 5, [1, 14, 26, 56], 1, (1.0, 0.0, 0.0)),
        make_sample(3, HISTORY_LENGTH, [93, ACTIONS - 1], -1, (0.0, 0.0, 1.0)),
    ]
    rollout = RolloutBatch.from_samples(samples, "cpu")
    # Exclude the widest legal mask, reorder the samples, and repeat the padding row.
    indices = torch.tensor([2, 0, 2])
    minibatch = rollout.index_select(indices)
    legacy = collate([samples[index].decision.encoded for index in indices])
    for field in ("board", "global_features", "history", "history_valid", "black_to_move"):
        torch.testing.assert_close(getattr(minibatch.inputs, field), getattr(legacy, field))
    assert minibatch.inputs.legal_actions.tolist() == [
        [93, 8099, 8100, 8100],
        [12, 8100, 8100, 8100],
        [93, 8099, 8100, 8100],
    ]
    assert minibatch.actions.tolist() == [8099, 12, 8099]
    assert minibatch.log_probs.tolist() == [-0.75, -0.25, -0.75]
    assert minibatch.targets.tolist() == [[0.0, 0.0, 1.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]
    assert minibatch.outcome_classes.tolist() == [2, 1, 2]
    assert minibatch.advantages.tolist() == [1.5, 0.5, 1.5]

    model = PolicyValueNet(ModelConfig.small()).eval()
    with torch.inference_mode():
        legacy_logits, legacy_value = model(legacy)
        packed_logits, packed_value = model(minibatch.inputs)
    torch.testing.assert_close(packed_logits, legacy_logits, atol=0, rtol=0)
    torch.testing.assert_close(packed_value, legacy_value, atol=0, rtol=0)
    assert packed_logits.isfinite().sum(dim=1).tolist() == [2, 1, 2]


def test_rollout_requires_samples():
    with pytest.raises(ValueError, match="At least one PPO sample"):
        RolloutBatch.from_samples([], "cpu")
