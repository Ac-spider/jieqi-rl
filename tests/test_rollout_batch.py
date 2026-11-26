from dataclasses import replace
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jieqi_rl.critic_labels import CriticAuxTarget
from jieqi_rl.game import Game, Observation
from jieqi_rl.model import ACTIONS, EVENT_BYTES, GLOBAL_FEATURES, HISTORY_LENGTH, SQUARES
from jieqi_rl.model import EncodedObservation, ModelConfig, PolicyValueNet, collate
from jieqi_rl.ppo import ActionQTarget, Decision, Sample, SearchTarget
from jieqi_rl.rollout_batch import AlphaZeroRollout, RolloutBatch, action_q_target_from_search, alphazero_episode_samples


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
    assert rollout.search_targets is None
    # Exclude the widest legal mask, reorder the samples, and repeat the padding row.
    indices = torch.tensor([2, 0, 2])
    minibatch = rollout.index_select(indices)
    assert minibatch.search_targets is None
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


def test_critic_batch_masks_missing_and_historical_labels_and_follows_reordered_rows():
    source = [
        make_sample(1, 0, [12], 1, (1, 0, 0)),
        make_sample(2, 0, [13], -1, (0, 0, 1)),
        make_sample(3, 0, [14], 0, (0, 1, 0)),
    ]
    source[0].decision.search_target = SearchTarget((0,), (1,), 1)
    labels = CriticAuxTarget((1, None, 0), (-0.5, None))
    source[0], = alphazero_episode_samples([source[0].decision], 1, critic_aux=[labels])
    source[2] = replace(source[2], policy_only=True, critic_aux=CriticAuxTarget((0, 1, 0), (0, 1)))
    untouched = RolloutBatch.from_samples(source[1:], "cpu")
    assert untouched.tactical_targets is untouched.tactical_mask is None
    assert untouched.material_targets is untouched.material_mask is None
    minibatch = RolloutBatch.from_samples(source, "cpu").index_select(torch.tensor([2, 0, 1, 0]))
    assert minibatch.tactical_mask.tolist() == [[False] * 3, [True, False, True], [False] * 3, [True, False, True]]
    assert minibatch.tactical_targets.tolist() == [[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]]
    assert minibatch.material_mask.tolist() == [[False, False], [True, False], [False, False], [True, False]]
    assert minibatch.material_targets.tolist() == [[0, 0], [-0.5, 0], [0, 0], [-0.5, 0]]


def test_rollout_search_targets_follow_candidates_and_reordered_minibatch_rows():
    samples = [
        make_sample(1, 2, [14, 24, 34], 0, (0, 1, 0)),
        make_sample(2, 3, [41], 1, (1, 0, 0)),
        make_sample(3, 4, [52, 62, 72, 82], -1, (0, 0, 1)),
    ]
    samples[0].decision.search_target = SearchTarget((2, 0), (0.25, 0.75), 0.5)
    samples[2].decision.search_target = SearchTarget((1,), (1,), 0.8)
    rollout = RolloutBatch.from_samples(samples, "cpu")
    assert rollout.search_targets is not None
    minibatch = rollout.index_select(torch.tensor([2, 1, 0, 0]))
    target = minibatch.search_targets
    assert target is not None
    assert target.slots.tolist() == [[1, -1], [-1, -1], [2, 0], [2, 0]]
    assert target.slots.dtype == torch.long
    assert target.probabilities.dtype == target.confidence.dtype == torch.float32
    torch.testing.assert_close(target.probabilities, torch.tensor([[1, 0], [0, 0], [0.25, 0.75], [0.25, 0.75]]))
    torch.testing.assert_close(target.confidence, torch.tensor([0.8, 0, 0.5, 0.5]))
    legal = minibatch.inputs.legal_actions.gather(1, target.slots.clamp_min(0))
    assert legal[target.slots >= 0].tolist() == [62, 34, 14, 34, 14]


def test_rollout_rejects_candidates_from_a_padded_legal_column():
    samples = [
        make_sample(1, 2, [14], 0, (0, 1, 0)),
        make_sample(2, 3, [41, 51], 1, (1, 0, 0)),
    ]
    samples[0].decision.search_target = SearchTarget((1,), (1,), 0.5)
    with pytest.raises(ValueError, match="outside.*legal"):
        RolloutBatch.from_samples(samples, "cpu")


class FixedVisitSearch:
    def evaluate(self, observations):
        roots = []
        for view in observations:
            assert isinstance(view, Observation)
            assert view.viewer == view.turn
            visits = [6] + [0] * (len(view.legal_actions) - 1)
            if len(visits) > 1:
                visits[-1] = 2
            roots.append(SimpleNamespace(actions=view.legal_actions, visits=tuple(visits), value=0.125,
                                         policy=None, selected_action=None, action_q=None))
        return roots


class OpeningChoice(Random):
    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        assert k == 1 and cum_weights is None
        assert weights == pytest.approx([1, *([0] * (len(population) - 2)), 1 / 9])
        return [population[-1]]


def test_alphazero_opening_temperature_changes_play_without_changing_visit_targets():
    rollout = AlphaZeroRollout(FixedVisitSearch(), opening_plies=1, temperature=0.5, rng=OpeningChoice())
    assert rollout.sample([]) == []
    with Game(55) as game:
        initial = game.observe()
        first, = rollout.sample([initial])
        assert first.action == initial.legal_actions[-1]
        assert first.value == 0.125
        assert first.search_target == SearchTarget((0, len(initial.legal_actions) - 1), (0.75, 0.25), 1.0)
        game.step(first.action)
        reply = game.observe()
        second, = rollout.sample([reply])
        assert second.action == reply.legal_actions[0]
        assert second.search_target == SearchTarget((0, len(reply.legal_actions) - 1), (0.75, 0.25), 1.0)


@pytest.mark.parametrize("learner_color", [None, 1])
def test_alphazero_completed_rollout_packs_only_learner_decisions_with_exact_wdl(learner_color):
    rollout = AlphaZeroRollout(FixedVisitSearch(), opening_plies=0, temperature=0, rng=Random(16))
    recorded = ([], [])
    with Game(6) as game:
        while game.outcome is None:
            view = game.observe()
            if learner_color is None or learner_color == view.turn:
                decision, = rollout.sample([view])
                recorded[view.turn].append(decision)
                action = decision.action
            else:
                action = view.legal_actions[-1]
            game.step(action)
        rules_result = game.outcome
    if learner_color is not None:
        assert not recorded[0]
    else:
        assert recorded[0]
    assert recorded[1]
    red = alphazero_episode_samples(recorded[0], rules_result)
    black = alphazero_episode_samples(recorded[1], -rules_result)
    batch = RolloutBatch.from_samples(red + black, "cpu")
    red_target = [float(rules_result == label) for label in (1, 0, -1)]
    black_target = list(reversed(red_target))
    assert batch.targets.tolist() == [red_target] * len(red) + [black_target] * len(black)
    assert batch.outcome_classes.tolist() == [1 - rules_result] * len(red) + [1 + rules_result] * len(black)
    assert batch.advantages.count_nonzero().item() == 0
    assert batch.search_targets is not None
    torch.testing.assert_close(batch.search_targets.probabilities.sum(dim=1), torch.ones(len(red) + len(black)))


def test_alphazero_rejects_a_root_result_in_a_different_legal_order():
    class MisorderedSearch:
        def evaluate(self, observations):
            actions = tuple(reversed(observations[0].legal_actions))
            return [SimpleNamespace(actions=actions, visits=(1,) * len(actions), value=0.0)]

    rollout = AlphaZeroRollout(MisorderedSearch(), opening_plies=0, temperature=0, rng=Random(16))
    with Game(9) as game, pytest.raises(ValueError, match="align.*legal actions"):
        rollout.sample([game.observe()])


def test_alphazero_checks_observer_perspective_before_calling_search():
    rollout = AlphaZeroRollout(FixedVisitSearch(), opening_plies=0, temperature=0, rng=Random(16))
    with Game(9) as game, pytest.raises(ValueError, match="side-to-move observation"):
        rollout.sample([game.observe(1)])


def test_gumbel_uses_selection_and_complete_policy_separately_from_visits():
    class GumbelSearch:
        def __init__(self, choose_last):
            self.choose_last = choose_last

        def evaluate(self, observations):
            roots = []
            for view in observations:
                legal = view.legal_actions
                visits, policy = ((6, 0, 2), (0.50, 0.25, 0.25)) if len(legal) == 3 else ((8,), (1.0,))
                action = legal[-1] if self.choose_last else legal[0]
                action_q = (0.50, None, -0.25) if len(legal) == 3 else (0.125,)
                roots.append(SimpleNamespace(actions=legal, visits=visits, value=0.125,
                                             policy=policy, selected_action=action, action_q=action_q))
            return roots

    # The chosen move can change with noisy halving even when these clean labels coincide.
    # An unvisited legal action can receive weight in the completed-Q distribution.
    with Game(8) as game:
        root = game.observe()
        views = [replace(root, legal_actions=root.legal_actions[:width]) for width in (3, 1)]
    rollout = AlphaZeroRollout(GumbelSearch(True), opening_plies=20, temperature=0.5, rng=OpeningChoice())
    alternate = AlphaZeroRollout(GumbelSearch(False), opening_plies=20, temperature=0.5, rng=OpeningChoice())
    decisions, visits = rollout.sample_with_visits(views)
    other_decisions, _ = alternate.sample_with_visits(views)
    assert decisions[0].action == views[0].legal_actions[-1] != other_decisions[0].action
    assert decisions[1].action == views[1].legal_actions[0]
    assert [row.search_target for row in decisions] == [row.search_target for row in other_decisions]
    assert visits == [(6, 0, 2), (8,)]
    batch = RolloutBatch.from_samples(alphazero_episode_samples(decisions, 0), "cpu")
    targets = batch.search_targets
    assert targets is not None
    assert targets.slots.tolist() == [[0, 1, 2], [0, -1, -1]]
    torch.testing.assert_close(targets.probabilities, torch.tensor([[0.50, 0.25, 0.25], [1.0, 0.0, 0.0]]))
    q = batch.action_q_targets
    assert q is not None
    assert q.slots.tolist() == [[0, 2], [0, -1]]
    assert q.visits.tolist() == [[6, 2], [8, 0]]
    torch.testing.assert_close(q.values, torch.tensor([[0.5, -0.25], [0.125, 0.0]]))


@pytest.mark.parametrize("case", ["missing-selection", "illegal-selection", "missing-policy", "wrong-width", "bad-mass"])
def test_gumbel_rejects_incomplete_or_invalid_search_results(case):
    class InvalidSearch:
        def evaluate(self, observations):
            legal = observations[0].legal_actions
            policy = (1 / len(legal),) * len(legal)
            policies = {"missing-policy": None, "wrong-width": (1.0,), "bad-mass": (0.0,) * len(legal)}
            selections = {"missing-selection": None, "illegal-selection": ACTIONS}
            return [SimpleNamespace(actions=legal, visits=(1,) * len(legal), value=0.0,
                                    policy=policies.get(case, policy), selected_action=selections.get(case, legal[0]))]

    rollout = AlphaZeroRollout(InvalidSearch(), opening_plies=10, temperature=1, rng=Random(3))
    with Game(9) as game, pytest.raises(ValueError, match="full legal policy|probabilities must sum"):
        rollout.sample([game.observe()])


def test_rollout_preserves_policy_only_rows_and_sparse_q_after_shuffling():
    current = make_sample(3, 1, [12, 15, 57], 0, (0, 1, 0))
    historical = replace(make_sample(4, 1, [37, 40], 0, (0, 1, 0)), policy_only=True)
    historical.decision.action_q_target = ActionQTarget((1,), (0.5,), (11,))
    packed = RolloutBatch.from_samples([current, historical], "cpu").index_select(torch.tensor([1, 0, 1]))
    assert packed.policy_only is not None and packed.policy_only.tolist() == [True, False, True]
    assert packed.action_q_targets is not None
    assert packed.action_q_targets.slots.tolist() == [[1], [-1], [1]]
    assert packed.action_q_targets.visits.tolist() == [[11], [0], [11]]


def test_explicit_tactical_policy_can_have_no_search_samples_or_q_labels():
    class ProvenSearch:
        def evaluate(self, observations, *, tactical_factories):
            assert tactical_factories == [tactical_probe]
            legal = observations[0].legal_actions
            return [SimpleNamespace(actions=legal, visits=(0,) * len(legal), value=1.0,
                                    policy=(1.0,) + (0.0,) * (len(legal) - 1), selected_action=legal[0],
                                    action_q=(None,) * len(legal))]

    def tactical_probe():
        return (1,)

    rollout = AlphaZeroRollout(ProvenSearch(), opening_plies=0, temperature=0, rng=Random(21))
    with Game(55) as game:
        decisions, visits = rollout.sample_with_visits([game.observe()], tactical_factories=[tactical_probe])
    assert sum(visits[0]) == 0
    assert decisions[0].action_q_target is None
    with pytest.raises(ValueError, match="match visited"):
        action_q_target_from_search((1, 0), (0.5, 0.5))
