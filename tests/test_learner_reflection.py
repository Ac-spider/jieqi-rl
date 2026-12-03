from dataclasses import fields
from random import Random

import numpy as np
import pytest
import torch

from jieqi_rl import learner
from jieqi_rl.fast_search import FastGame
from jieqi_rl.game import Setup, UNKNOWN_CAPTURE
from jieqi_rl.model import ACTIONS, SQUARES, collate
from jieqi.setup import mirror_square


def mirror_action(action):
    origin, destination = divmod(action, SQUARES)
    return mirror_square(origin) * SQUARES + mirror_square(destination)


@pytest.fixture(scope="module")
def paired_game():
    setup = Setup.from_seed(689)
    rng = Random(159)
    original, mirrored, moves = [], [], []
    with FastGame(setup) as game, FastGame(setup.mirror_files()) as other:
        while game.outcome is None:
            before, after = game.encode(), other.encode()
            assert {mirror_action(int(a)) for a in before.legal_actions} == set(after.legal_actions)
            original.append(before)
            mirrored.append(after)
            action = rng.choice(game.legal_actions)
            moves.append(action)
            game.step(action)
            other.step(mirror_action(action))
            assert game.outcome == other.outcome
    assert {position.black_to_move for position in original} == {False, True}
    assert any(UNKNOWN_CAPTURE in position.history[:, 4] for position in original)
    batch = collate(original)
    tensors = {field.name: getattr(batch, field.name) for field in fields(batch)}
    n = len(moves)
    policy = torch.zeros_like(batch.legal_actions, dtype=torch.float32)
    slots = []
    for i, (position, move) in enumerate(zip(original, moves)):
        slot = int(np.flatnonzero(position.legal_actions == move)[0])
        slots.append(slot)
        count = len(position.legal_actions)
        policy[i, :count] = 0.3 / count
        policy[i, slot] += 0.7
    tensors.update(policy_target=policy, target=torch.tensor(slots), opponent_action=torch.tensor(moves[1:] + [-1]),
                   searched_action=torch.tensor([-1] + moves[1:]), plies_left=torch.arange(n, 0, -1),
                   policy_weight=torch.arange(n) % 2, wdl=torch.rand((n, 3), generator=torch.Generator().manual_seed(3)))
    return tensors, collate(mirrored), moves


def test_full_reflection_matches_independently_played_native_deal(paired_game):
    source, oracle, moves = paired_game
    batch = {k: v.clone() for k, v in source.items()}
    learner.reflect_selfplay_batch(batch, 1, seed=1, rank=0, step=8)
    for name in ("board", "global_features", "history", "history_valid", "black_to_move"):
        assert torch.equal(batch[name], getattr(oracle, name)), name
    # The referee may enumerate the mirrored moves in a different order. Training keeps the original slots.
    assert torch.equal(batch["legal_actions"].sort(dim=1).values, oracle.legal_actions.sort(dim=1).values)
    assert torch.equal(batch["legal_actions"] == ACTIONS, source["legal_actions"] == ACTIONS)
    for row, move in enumerate(moves):
        assert batch["legal_actions"][row, batch["target"][row]] == mirror_action(move)
        assert batch["legal_actions"][row, batch["policy_target"][row].argmax()] == mirror_action(move)
    assert batch["opponent_action"].tolist() == [mirror_action(a) for a in moves[1:]] + [-1]
    assert batch["searched_action"].tolist() == [-1] + [mirror_action(a) for a in moves[1:]]
    for name in ("target", "policy_target", "policy_weight", "wdl", "plies_left"):
        assert torch.equal(batch[name], source[name])
    learner.reflect_selfplay_batch(batch, 1, seed=1, rank=0, step=8)
    assert all(torch.equal(batch[k], v) for k, v in source.items())


def test_rank_and_step_masks_are_reproducible_and_leave_replay_rng_alone(paired_game, monkeypatch):
    source, _, _ = paired_game
    def mask(rank, step):
        batch = {k: v.clone() for k, v in source.items()}
        learner.reflect_selfplay_batch(batch, 0.5, seed=37, rank=rank, step=step)
        return (batch["legal_actions"] != source["legal_actions"]).any(dim=1)
    selected = mask(1, 404)
    assert selected.any() and not selected.all()
    assert torch.equal(selected, mask(1, 404))
    assert not torch.equal(selected, mask(0, 404))
    assert not torch.equal(selected, mask(1, 405))
    monkeypatch.setattr(np.random, "default_rng", lambda *args: pytest.fail("disabled augmentation drew randomness"))
    batch = {k: v.clone() for k, v in source.items()}
    learner.reflect_selfplay_batch(batch, 0, seed=37, rank=1, step=404)
    assert all(torch.equal(batch[k], v) for k, v in source.items())
