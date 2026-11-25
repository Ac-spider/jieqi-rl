"""Model tests for viewpoint, masking, history, and inference contracts."""

from dataclasses import replace
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jieqi_rl.game import Game, dark_role
from jieqi_rl.model import (
    ACTIONS,
    FLIPPED_SQUARES,
    HISTORY_LENGTH,
    PIECE_IDS,
    ModelConfig,
    PolicyValueNet,
    collate,
    encode_batch,
    encode_observation,
    evaluate_model,
    expected_outcome,
    load_policy_state,
)


def position(turn=0, history=()):
    # A board with two legal actions of our chosen IDs. Legality is tested in the
    # native referee tests. Here we test that the exact provided mask is obeyed.
    board = list("." * 90)
    board[0], board[19], board[76], board[89] = "R", "P", "k", "n"
    legal_actions = (1, 19 * 90 + 28)
    pools = (
        SimpleNamespace(candidates=(1, 2, 2, 2, 2, 5), live_hidden_count=13, unknown_captured_count=1),
        SimpleNamespace(candidates=(2, 1, 2, 2, 2, 5), live_hidden_count=14, unknown_captured_count=0),
    )
    if turn:
        board = [board[square].swapcase() for square in FLIPPED_SQUARES]
        legal_actions = tuple(
            FLIPPED_SQUARES[action // 90] * 90 + FLIPPED_SQUARES[action % 90] for action in legal_actions
        )
        pools = pools[::-1]
    return SimpleNamespace(
        board="".join(board), turn=turn, legal_actions=legal_actions, history=history,
        pools=pools, no_capture_plies=2, in_check=False, position_occurrences=1, viewer=turn,
    )


def test_model_rejects_other_players_observation_even_if_actions_are_legal():
    with Game(42) as game, pytest.raises(ValueError, match="side-to-move"):
        encode_batch([game.observe(viewer=1)])


def reference_encoding(observation):
    """The encoder written out square by square and move by move, as an independent oracle."""
    order = FLIPPED_SQUARES if observation.turn else tuple(range(90))
    board = []
    for square in order:
        piece = observation.board[square]
        opposing = piece.islower() != bool(observation.turn)
        if piece == ".":
            board.append(0)
        elif piece.upper() == "X":
            board.append(15 + 6 * opposing + PIECE_IDS[dark_role(square)] - 1)
        else:
            board.append(7 * opposing + PIECE_IDS[piece.upper()])
    events = []
    for move in observation.history[-HISTORY_LENGTH:]:
        identity = PIECE_IDS.get(move.captured_identity, 0)
        if move.captured and not identity:
            identity = 8
        events.append([
            order[move.origin], order[move.destination], int((move.actor == "black") != bool(observation.turn)),
            PIECE_IDS.get(move.revealed_mover, 0), identity, int(move.captured_was_hidden),
        ])
    padding = HISTORY_LENGTH - len(events)
    return board, [[0] * 6] * padding + events, [False] * padding + [True] * len(events)


def test_encoder_matches_reference_on_real_games_and_survives_recollation():
    rng = Random(5)
    observations = []
    with Game(9) as game:
        while game.outcome is None and len(game.observe(0).history) < 150:
            observations.append(game.observe())
            game.step(rng.choice(observations[-1].legal_actions))
    assert any(event.captured_identity is None and event.captured for o in observations for event in o.history)
    batch = encode_batch(observations)
    for index, observation in enumerate(observations):
        board, history, valid = reference_encoding(observation)
        assert batch.board[index].tolist() == board
        assert batch.history[index].tolist() == history
        assert batch.history_valid[index].tolist() == valid
        assert batch.black_to_move[index].item() == bool(observation.turn)
        legal = batch.legal_actions[index]
        assert legal[legal < ACTIONS].tolist() == list(observation.legal_actions)
    # Rows encoded once can be regrouped freely, which is what PPO epochs do.
    rows = [encode_observation(observation) for observation in observations]
    picked = [140, 3, 77]
    regrouped = collate([rows[index] for index in picked])
    for name in ("board", "global_features", "history", "history_valid", "black_to_move"):
        torch.testing.assert_close(getattr(regrouped, name), getattr(batch, name)[picked])


def test_full_model_parameter_budget():
    with torch.device("meta"):
        net = PolicyValueNet()
    assert 100_000_000 <= sum(parameter.numel() for parameter in net.parameters()) <= 103_000_000


def test_reference_model_parameter_budget():
    with torch.device("meta"):
        net = PolicyValueNet(ModelConfig.reference())
    assert 25_000_000 <= sum(parameter.numel() for parameter in net.parameters()) <= 28_000_000


def test_black_view_logits_map_back_to_physical_moves():
    red_move = SimpleNamespace(
        origin=4, destination=13, actor="red", revealed_mover=None,
        captured=False, captured_was_hidden=False, captured_identity=None,
    )
    black_move = SimpleNamespace(
        **(vars(red_move) | {"origin": 85, "destination": 76, "actor": "black"})
    )
    red, black = position(history=(red_move,)), position(turn=1, history=(black_move,))
    batch = encode_batch([red, black])
    torch.testing.assert_close(batch.board[0], batch.board[1])
    torch.testing.assert_close(batch.global_features[0], batch.global_features[1])
    torch.testing.assert_close(batch.history[0], batch.history[1])
    net = PolicyValueNet(ModelConfig.small()).eval()
    with torch.inference_mode():
        policy, wdl = net(batch)
    assert policy.shape == (2, ACTIONS)
    assert wdl.shape == (2, 3)
    assert torch.where(policy[0].isfinite())[0].tolist() == list(red.legal_actions)
    assert set(torch.where(policy[1].isfinite())[0].tolist()) == set(black.legal_actions)
    torch.testing.assert_close(policy[0, list(red.legal_actions)], policy[1, list(black.legal_actions)])
    torch.testing.assert_close(wdl[0], wdl[1])


def test_padding_does_not_affect_visible_history_and_masks_survive_amp():
    move = SimpleNamespace(
        origin=0, destination=9, actor="black", revealed_mover="P",
        captured=True, captured_was_hidden=True, captured_identity=None,
    )
    obs = position(history=(move,))
    batch = encode_batch([obs])
    assert batch.history[0, -1].tolist() == [0, 9, 1, 6, 8, 1]
    assert batch.history_valid[0].sum() == 1
    assert batch.history.shape[1] == HISTORY_LENGTH
    perturbed = batch.history.clone()
    perturbed[0, 0, 0] = 42  # Same event contents, different padded site.
    net = PolicyValueNet(ModelConfig.small())
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        policy, wdl = net(batch)
        alternate, alternate_wdl = net(replace(batch, history=perturbed))
        distribution = torch.distributions.Categorical(logits=policy, validate_args=False)
        loss = -distribution.log_prob(torch.tensor([obs.legal_actions[0]])).mean()
        loss += -wdl.log_softmax(dim=-1)[0, 0] - distribution.entropy().mean() * 0.01
    assert policy.dtype == wdl.dtype == torch.float32
    assert torch.isfinite(loss)
    torch.testing.assert_close(policy, alternate)
    torch.testing.assert_close(wdl, alternate_wdl)
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in net.parameters() if parameter.grad is not None)


def test_legal_padding_and_eval_value_conversion():
    first = position()
    second = position()
    second.legal_actions = (1729,)
    net = PolicyValueNet(ModelConfig.small()).eval()
    observations = [first, second]
    batch = encode_batch(observations)
    subset = batch.index_select(torch.tensor([1])).to("cpu")
    assert subset.legal_actions[0].tolist() == [1729, ACTIONS]
    with torch.inference_mode():
        expected_logits, wdl = net(batch)
    logits, values = evaluate_model(net, observations, "cpu")
    assert np.flatnonzero(np.isfinite(logits[1])).tolist() == [1729]
    assert np.isfinite(values).all()
    np.testing.assert_allclose(logits, expected_logits.numpy())
    np.testing.assert_allclose(values, expected_outcome(wdl).numpy())


@pytest.mark.parametrize("mixed_precision", [False, True])
def test_packed_policy_matches_dense_probabilities_and_gradients(mixed_precision):
    red, black = position(), position(turn=1)
    red.legal_actions = (1729, *reversed(red.legal_actions))
    batch = encode_batch([red, black])
    net = PolicyValueNet(ModelConfig.small())
    padding = batch.legal_actions == ACTIONS
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed_precision):
        dense, dense_shaped, dense_outcome = net(batch, include_outcome=True)
        packed, packed_shaped, packed_outcome = net(batch, packed_policy=True, include_outcome=True)
    assert packed.shape == batch.legal_actions.shape == (2, 3)
    assert packed.dtype == torch.float32
    assert torch.isneginf(packed[padding]).all()
    safe_actions = batch.legal_actions.masked_fill(padding, 0)
    for scores, compact in ((dense, packed), (dense.log_softmax(-1), packed.log_softmax(-1))):
        expected = scores.gather(1, safe_actions).masked_fill(padding, -torch.inf)
        torch.testing.assert_close(compact, expected)
    torch.testing.assert_close(packed_shaped, dense_shaped)
    torch.testing.assert_close(packed_outcome, dense_outcome)

    parameters = (net.origins.weight, net.destinations.weight, net.piece_embedding.weight)
    dense_loss = -dense.log_softmax(-1).gather(1, batch.legal_actions[:, :1]).mean()
    packed_loss = -packed.log_softmax(-1)[:, 0].mean()
    for actual, expected in zip(torch.autograd.grad(packed_loss, parameters),
                                torch.autograd.grad(dense_loss, parameters), strict=True):
        torch.testing.assert_close(actual, expected)


def test_draw_utility_weights_the_draw_probability():
    wdl = torch.tensor([[0.2, 0.5, 0.3]]).log()
    assert expected_outcome(wdl).item() == pytest.approx(-0.1)
    assert expected_outcome(wdl, draw=-0.4).item() == pytest.approx(-0.3)


def test_training_and_collection_modes_output_match():
    net = PolicyValueNet(ModelConfig.small())
    batch = encode_batch([position()])
    with torch.no_grad():
        train_policy, train_value = net(batch)
        eval_policy, eval_value = net.eval()(batch)
    torch.testing.assert_close(train_policy, eval_policy)
    torch.testing.assert_close(train_value, eval_value)


def test_rules_outcome_does_not_change_the_existing_policy_and_value_api():
    net = PolicyValueNet(ModelConfig.small()).eval()
    observation = position()
    batch = encode_batch([observation])
    with torch.inference_mode():
        net.value[-1].weight.zero_()
        net.value[-1].bias.copy_(torch.tensor([2.0, 0.0, -2.0]))
        policy, shaped = net(batch)
        full_policy, full_shaped, outcome = net(batch, include_outcome=True)
    torch.testing.assert_close(full_policy, policy)
    torch.testing.assert_close(full_shaped, shaped)
    torch.testing.assert_close(outcome, torch.zeros_like(outcome))
    assert evaluate_model(net, [observation], "cpu")[1][0] > 0
    assert evaluate_model(net, [observation], "cpu", true_outcome=True)[1][0] == pytest.approx(0)


def test_value_only_uses_selected_head_without_scoring_moves(monkeypatch):
    net = PolicyValueNet(ModelConfig.small()).eval()
    batch = encode_batch([position(), position(turn=1)])
    with torch.inference_mode():
        _, shaped, outcome = net(batch, include_outcome=True)

        def unexpected_policy_call(*args):
            raise AssertionError("value-only path computed policy logits")

        monkeypatch.setattr(net, "_packed_policy", unexpected_policy_call)
        monkeypatch.setattr(net, "_policy", unexpected_policy_call)
        torch.testing.assert_close(net(batch, value_only=True), shaped)
        torch.testing.assert_close(net(batch, value_only=True, include_outcome=True), outcome)


def test_policy_checkpoint_loader_accepts_only_complete_legacy_or_current_states():
    source = PolicyValueNet(ModelConfig.small())
    with torch.no_grad():
        source.outcome[-1].bias.copy_(torch.tensor([1.0, 2.0, 3.0]))
    model = PolicyValueNet(ModelConfig.small())
    state = source.state_dict()
    assert load_policy_state(model, state)
    torch.testing.assert_close(model.outcome[-1].bias, source.outcome[-1].bias)

    legacy = {key: tensor for key, tensor in state.items() if not key.startswith("outcome.")}
    assert not load_policy_state(model, legacy)
    torch.testing.assert_close(model.value[-1].bias, source.value[-1].bias)
    torch.testing.assert_close(model.outcome[-1].bias, torch.zeros(3))
    with pytest.raises(RuntimeError, match="outcome"):
        load_policy_state(model, legacy | {"outcome.2.bias": state["outcome.2.bias"]})
    with pytest.raises(RuntimeError, match="value.2.bias"):
        load_policy_state(model, {key: tensor for key, tensor in legacy.items() if key != "value.2.bias"})
    with pytest.raises(RuntimeError, match="unexpected_head"):
        load_policy_state(model, legacy | {"unexpected_head": torch.zeros(3)})
