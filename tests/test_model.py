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


def test_optional_action_q_is_mover_relative_and_matches_packed_policy_slots():
    net = PolicyValueNet(replace(ModelConfig.small(), action_q_width=8))
    red, black = position(), position(turn=1)
    red.legal_actions = (1729, *red.legal_actions)
    batch = encode_batch([red, black])
    with torch.no_grad():
        net.action_q.readout.weight.fill_(0.3)
    packed_policy, shaped, wdl, packed = net(batch, include_action_q=True, include_outcome=True, packed_policy=True)
    policy, dense_shaped, dense = net(batch, include_action_q=True)
    assert packed.shape == packed_policy.shape == batch.legal_actions.shape
    assert packed.dtype == torch.float32
    assert wdl.shape == (2, 3)
    assert packed.abs().max().item() <= 1.0
    assert packed.count_nonzero() > 0
    padding = batch.legal_actions == ACTIONS
    assert (packed[padding] == 0).all()
    assert (dense[~policy.isfinite()] == 0).all()
    torch.testing.assert_close(dense_shaped, shaped)
    torch.testing.assert_close(packed[0, 1:], packed[1, :-1])
    torch.testing.assert_close(dense.gather(1, batch.legal_actions.masked_fill(padding, 0)), packed)
    packed.sum().backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in net.action_q.parameters())
    assert net.action_q.readout.weight.grad.abs().sum() > 0


def test_action_q_is_opt_in_and_legacy_checkpoints_start_with_neutral_values():
    config = ModelConfig.small()
    legacy = PolicyValueNet(config)
    state = legacy.state_dict()
    assert legacy.action_q is None
    assert not any(key.startswith("action_q.") for key in state)
    batch = encode_batch([position()])
    with pytest.raises(ValueError, match="Action Q"):
        legacy(batch, include_action_q=True)

    upgraded = PolicyValueNet(replace(config, action_q_width=8))
    assert load_policy_state(upgraded, state)
    with torch.inference_mode():
        policy, value, q = upgraded(batch, include_action_q=True)
        old_policy, old_value = legacy(batch)
    torch.testing.assert_close(policy, old_policy)
    torch.testing.assert_close(value, old_value)
    assert q.count_nonzero() == 0

    upgraded_state = upgraded.state_dict()
    q_key = "action_q.readout.bias"
    upgraded_state[q_key] = torch.full_like(upgraded_state[q_key], -0.4)
    assert load_policy_state(upgraded, upgraded_state)
    with torch.inference_mode():
        _, _, q = upgraded(batch, include_action_q=True, packed_policy=True)
    torch.testing.assert_close(q, torch.full_like(q, torch.tanh(torch.tensor(-0.4)).item()))
    with pytest.raises(RuntimeError, match="action_q"):
        load_policy_state(upgraded, state | {q_key: upgraded_state[q_key]})
    with pytest.raises(RuntimeError, match="action_q"):
        load_policy_state(legacy, upgraded_state)
    assert not load_policy_state(upgraded, {key: val for key, val in state.items() if not key.startswith("outcome.")})
    assert upgraded.action_q.readout.bias.count_nonzero() == 0


def test_critic_aux_outputs_follow_requested_heads_and_root_mover_view(monkeypatch):
    config = replace(ModelConfig.small(), action_q_width=8, critic_aux=True)
    net = PolicyValueNet(config)
    batch = encode_batch([position(), position(turn=1)])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        policy, shaped, outcome, action_q, tactical, material = net(
            batch, packed_policy=True, include_outcome=True, include_action_q=True, include_critic_aux=True,
        )
    assert policy.shape == action_q.shape == batch.legal_actions.shape
    assert shaped.shape == outcome.shape == tactical.shape == (2, 3)
    assert material.shape == (2, 2)
    assert tactical.dtype == material.dtype == torch.float32
    torch.testing.assert_close(tactical, torch.zeros_like(tactical))
    torch.testing.assert_close(material, torch.zeros_like(material))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(tactical, torch.zeros_like(tactical))
    loss = loss + torch.nn.functional.smooth_l1_loss(material, torch.ones_like(material))
    loss.backward()
    assert net.critic_aux.tactical.weight.grad.abs().sum().item() > 0
    assert net.critic_aux.material.weight.grad.abs().sum().item() > 0

    with torch.no_grad():
        net.critic_aux.tactical.weight.fill_(0.1)
        net.critic_aux.material.weight.fill_(-0.2)
        net.critic_aux.material.bias.copy_(torch.tensor([0.5, -0.25]))

    def unexpected_policy(*args):
        raise AssertionError("value-only forward computed policy")

    monkeypatch.setattr(net, "_packed_policy", unexpected_policy)
    monkeypatch.setattr(net, "_policy", unexpected_policy)
    with torch.inference_mode():
        old_outcome = net(batch, value_only=True, include_outcome=True)
        outcome, tactical, material = net(batch, value_only=True, include_outcome=True, include_critic_aux=True)
    torch.testing.assert_close(old_outcome, outcome)
    torch.testing.assert_close(tactical[0], tactical[1])
    torch.testing.assert_close(material[0], material[1])
    assert material.abs().max().item() <= 1.0


def test_load_policy_state_can_add_critic_aux_without_changing_saved_heads():
    config = replace(ModelConfig.small(), action_q_width=8)
    old = PolicyValueNet(config)
    old_state = old.state_dict()
    assert old.critic_aux is None
    assert not any(name.startswith("critic_aux.") for name in old_state)
    batch = encode_batch([position()])
    with pytest.raises(ValueError, match="Critic auxiliary"):
        old(batch, include_critic_aux=True)

    upgraded = PolicyValueNet(replace(config, critic_aux=True))
    with torch.no_grad():
        upgraded.critic_aux.tactical.bias.fill_(2)
        upgraded.critic_aux.material.bias.fill_(-2)
    assert load_policy_state(upgraded, old_state)
    with torch.inference_mode():
        baseline = old(batch, include_outcome=True, include_action_q=True)
        full = upgraded(batch, include_outcome=True, include_action_q=True, include_critic_aux=True)
    for actual, expected in zip(full[:-2], baseline, strict=True):
        torch.testing.assert_close(actual, expected)
    assert full[-2].count_nonzero().item() == full[-1].count_nonzero().item() == 0

    full_state = upgraded.state_dict()
    key = "critic_aux.tactical.bias"
    full_state[key] = torch.tensor([1.0, 2.0, 3.0])
    assert load_policy_state(upgraded, full_state)
    torch.testing.assert_close(upgraded.critic_aux.tactical.bias, full_state[key])
    with pytest.raises(RuntimeError, match="critic_aux"):
        load_policy_state(upgraded, old_state | {key: full_state[key]})
    with pytest.raises(RuntimeError, match="critic_aux"):
        load_policy_state(old, full_state)


def test_attention_bias_graft_preserves_the_checkpoint_then_learns():
    base = PolicyValueNet(ModelConfig.small())
    grafted = PolicyValueNet(replace(ModelConfig.small(), attention_bias=8))
    assert load_policy_state(grafted, base.state_dict())
    batch = encode_batch([position(), position(turn=1)])
    with torch.no_grad():
        expected = base(batch, include_outcome=True)
        actual = grafted(batch, include_outcome=True)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference)
    bias = grafted.attention_bias
    tokens = torch.randn(2, 99, ModelConfig.small().width)
    block = bias(tokens, 0)
    assert block.shape == (2, ModelConfig.small().heads, 99, 99) and block.count_nonzero() == 0
    logits, shaped, outcome = grafted(batch, include_outcome=True)
    (logits.masked_fill(~torch.isfinite(logits), 0).sum() + shaped.sum() + outcome.sum()).backward()
    assert bias.static.grad.abs().sum() > 0 and bias.generator.weight.grad.abs().sum() > 0
    with torch.no_grad():
        bias.static.normal_()
        bias.generator.weight.normal_()
        block = bias(tokens, 1)
        changed = grafted(batch, include_outcome=True)
    assert block[:, :, 90:].count_nonzero() == 0 and block[:, :, :, 90:].count_nonzero() == 0
    # The static part depends only on the rank and file offset between two squares.
    static = bias.static[1][:, bias.offsets]
    torch.testing.assert_close(static[:, 0, 10], static[:, 20, 30])  # both one rank and one file apart
    finite = torch.isfinite(expected[0])
    assert not torch.allclose(changed[0][finite], expected[0][finite])


def test_attention_bias_width_must_be_a_nonnegative_integer():
    with pytest.raises(ValueError, match="Attention bias"):
        replace(ModelConfig.small(), attention_bias=-1)


def test_auxiliary_heads_score_absolute_moves_without_changing_core_outputs():
    base = PolicyValueNet(ModelConfig.small())
    grafted = PolicyValueNet(replace(ModelConfig.small(), auxiliary=True))
    assert load_policy_state(grafted, base.state_dict())
    batch = encode_batch([position(), position(turn=1)])
    with torch.no_grad():
        grafted.auxiliary.origins.load_state_dict(grafted.origins.state_dict())
        grafted.auxiliary.destinations.load_state_dict(grafted.destinations.state_dict())
        expected = base(batch, include_outcome=True)
        logits, shaped, outcome, opponent, moves_left = grafted(batch, include_outcome=True, include_auxiliary=True)
    for value, reference in zip((logits, shaped, outcome), expected, strict=True):
        torch.testing.assert_close(value, reference)
    assert opponent.shape == (2, ACTIONS) and moves_left.shape == (2,) and bool((moves_left > 0).all())
    # With the policy projections copied, the opponent head scores every absolute move as the policy head does.
    legal = torch.isfinite(logits)
    torch.testing.assert_close(opponent[legal], logits[legal])
    with pytest.raises(ValueError, match="Auxiliary"):
        base(batch, include_auxiliary=True)
