from math import log
from random import Random

import pytest
import torch

from jieqi_rl.ppo import Decision, SearchTarget, alphazero_terms, episode_samples, ppo_terms, search_policy_loss
from jieqi_rl.reward import RewardConfig

WIN, DRAW, LOSS = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


def test_terminal_advantages_follow_each_players_own_timeline():
    decisions = [Decision(None, 0, 0, 0.2), Decision(None, 1, 0, -0.1)]
    win = episode_samples(decisions, WIN, 0.5, result=1)
    loss = episode_samples(decisions, LOSS, 0.5, result=-1)
    assert [sample.advantage for sample in win] == pytest.approx([0.25, 1.1])
    assert [sample.advantage for sample in loss] == pytest.approx([-0.75, -0.9])
    assert [sample.target for sample in win] == [WIN, WIN]
    assert [sample.target for sample in loss] == [LOSS, LOSS]
    assert [sample.result for sample in win + loss] == [1, 1, -1, -1]


def test_draw_utility_is_the_terminal_baseline_but_not_the_value_target():
    decisions = [Decision(None, 0, 0, 0.3)]
    (sample,) = episode_samples(decisions, DRAW, 0.9, RewardConfig(draw=-0.2), result=0)
    assert sample.advantage == pytest.approx(-0.5)
    assert sample.target == DRAW


def test_graded_draw_reaches_both_the_advantage_and_the_value_target():
    reward = RewardConfig(draw_margin=1.0)
    target = reward.target(0, lead=4.0)  # Drawn, four soldiers ahead.
    (sample,) = episode_samples([Decision(None, 0, 0, 0.1)], target, 0.9, reward, result=0)
    assert sample.target == pytest.approx((0.4, 0.6, 0.0))
    assert sample.result == 0
    assert sample.advantage == pytest.approx(0.4 - 0.1)


def test_shaped_baseline_equals_gae_over_potential_based_rewards():
    rng = Random(4)
    decisions = [Decision(None, 0, 0, rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(9)]
    reward, gae_lambda = RewardConfig(draw=0.1, shaping=0.7, draw_margin=0.5), 0.8
    target = reward.target(0, lead=-6.0)
    utility = reward.utility(target)

    # Textbook form: shaped rewards with a critic that sees no potential.
    count = len(decisions)
    values = [decision.value for decision in decisions] + [0.0]
    potentials = [decision.potential for decision in decisions] + [0.0]
    rewards = [reward.shaping * (potentials[step + 1] - potentials[step]) for step in range(count)]
    rewards[-1] += utility
    deltas = [rewards[step] + values[step + 1] - values[step] for step in range(count)]
    expected = [
        sum(gae_lambda ** ahead * delta for ahead, delta in enumerate(deltas[step:])) for step in range(count)
    ]
    samples = episode_samples(decisions, target, gae_lambda, reward, result=0)
    assert [sample.advantage for sample in samples] == pytest.approx(expected)

    # The shaped rewards of a whole game sum to the outcome minus the first potential,
    # so with lambda one every advantage ignores the potentials that came afterwards.
    assert sum(rewards) == pytest.approx(utility - reward.shaping * potentials[0])
    exact = episode_samples(decisions, target, 1.0, reward, result=0)
    assert [sample.advantage for sample in exact] == pytest.approx([
        utility - decision.value - reward.shaping * decision.potential for decision in decisions
    ])


def test_ppo_one_legal_move_has_finite_gradient_and_correct_wdl_labels():
    logits = torch.tensor([[0.0, -torch.inf]] * 3, requires_grad=True)
    wdl = torch.tensor([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0]], requires_grad=True)
    policy, value, entropy, kl, clipped = ppo_terms(
        logits, wdl, torch.zeros(3, dtype=torch.long), torch.zeros(3),
        torch.tensor([1.0, 0.0, -1.0]), torch.tensor([WIN, DRAW, LOSS]), 0.2,
    )
    assert policy.tolist() == [-1, 0, 1]
    assert value.tolist() == pytest.approx([0.2395448] * 3)
    assert entropy.tolist() == [0, 0, 0]
    assert kl.tolist() == [0, 0, 0]
    assert clipped.tolist() == [0, 0, 0]
    (policy + value - entropy).sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.isfinite(wdl.grad).all()


def test_value_loss_is_minimised_at_a_graded_target():
    target = torch.tensor([[0.4, 0.6, 0.0]])

    def loss(probabilities):
        wdl = torch.tensor([probabilities]).log()
        return ppo_terms(torch.zeros(1, 2), wdl, torch.zeros(1, dtype=torch.long), torch.zeros(1),
                         torch.zeros(1), target, 0.2)[1].item()

    assert loss([0.4, 0.6, 1e-9]) < min(loss([0.3, 0.7, 1e-9]), loss([0.5, 0.5, 1e-9]), loss([0.4, 0.5, 0.1]))


def test_clip_fraction_counts_ratios_outside_the_trust_region():
    logits = torch.zeros(3, 2)
    old = torch.tensor([0.5, 0.5 * 1.1, 0.5 * 2]).log()  # Ratios 1, 1/1.1 and 1/2.
    *_, clipped = ppo_terms(
        logits, torch.zeros(3, 3), torch.zeros(3, dtype=torch.long), old,
        torch.ones(3), torch.tensor([DRAW] * 3), 0.2,
    )
    assert clipped.tolist() == [0, 0, 1]


def test_search_policy_loss_is_confidence_weighted_only_on_evaluated_moves():
    logits = torch.tensor([
        [0, 20, log(3), -torch.inf],
        [-torch.inf, 30, -torch.inf, -torch.inf],
        [10, -2, 4, -torch.inf],
        [-torch.inf, 30, -torch.inf, -torch.inf],
    ], requires_grad=True)
    slots = torch.tensor([[2, 0, -1], [-1, -1, -1], [1, -1, -1], [0, -1, -1]])
    probabilities = torch.tensor([[0.4, 0.6, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0]])
    loss = search_policy_loss(logits, slots, probabilities, torch.tensor([0.5, 0, 1, 0]))
    expected = -0.5 * (0.4 * log(0.75) + 0.6 * log(0.25))
    assert loss.tolist() == pytest.approx([expected, 0, 0, 0])
    loss.sum().backward()
    torch.testing.assert_close(logits.grad, torch.tensor([
        [-0.175, 0, 0.175, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
    ]))


def test_search_policy_loss_accepts_a_batch_with_no_candidate_columns():
    logits = torch.tensor([[0.0, -torch.inf], [2.0, 1.0]], requires_grad=True)
    loss = search_policy_loss(logits, torch.empty(2, 0, dtype=torch.long), torch.empty(2, 0), torch.zeros(2))
    assert loss.tolist() == [0, 0]
    loss.sum().backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize("slots,probabilities,confidence", [
    ((0, 0), (0.5, 0.5), 1),
    ((-1,), (1,), 1),
    ((1,), (0.5,), 1),
    ((1, 2), (float("inf"), 0), 1),
    ((1, 2), (-1, 2), 1),
    ((1,), (1,), float("nan")),
])
def test_search_target_requires_valid_candidate_probabilities(slots, probabilities, confidence):
    with pytest.raises(ValueError, match="[Ss]earch"):
        SearchTarget(slots, probabilities, confidence)


def test_alphazero_imitates_visits_over_every_legal_action_and_learns_rules_wdl():
    logits = torch.tensor([
        [0, log(2), log(3), -torch.inf],
        [0, -torch.inf, -torch.inf, -torch.inf],
    ], requires_grad=True)
    wdl = torch.tensor([[-log(2), 0, log(2)], [log(4), 0, 0]], requires_grad=True)
    slots = torch.tensor([[2, 0, -1], [0, -1, -1]])
    target = torch.tensor([[0.75, 0.25, 0], [1, 0, 0]])
    policy, outcome = alphazero_terms(logits, wdl, slots, target, torch.tensor([1, 2]))
    assert policy.tolist() == pytest.approx([-0.75 * log(1 / 2) - 0.25 * log(1 / 6), 0])
    assert outcome.tolist() == pytest.approx([log(3.5), log(6)])
    (policy + outcome).sum().backward()
    # The unvisited but legal middle move is discouraged via normalization.
    assert logits.grad[0].tolist() == pytest.approx([1 / 6 - 0.25, 1 / 3, 1 / 2 - 0.75, 0])
    assert logits.grad[1].tolist() == [0, 0, 0, 0]
    assert wdl.grad[0].tolist() == pytest.approx([1 / 7, 2 / 7 - 1, 4 / 7])
    assert wdl.grad[1].tolist() == pytest.approx([2 / 3, 1 / 6, 1 / 6 - 1])


def test_alphazero_global_mean_is_independent_of_rank_padding():
    logits = torch.tensor([0.5, -0.1, 0.3], requires_grad=True)
    wdl = torch.tensor([0.0, 1.0, -1.0], requires_grad=True)
    slots = torch.tensor([[0, -1], [1, 0], [2, -1]])
    target = torch.tensor([[1, 0], [0.25, 0.75], [1, 0]])
    outcome_classes = torch.tensor([0, 1, 2])

    def loss(rows):
        policy, outcome = alphazero_terms(
            logits.expand(len(rows), -1), wdl.expand(len(rows), -1),
            slots[rows], target[rows], outcome_classes[rows],
        )
        return policy + 0.6 * outcome

    model_params = (logits, wdl)
    full = torch.autograd.grad(loss([0, 1, 2]).mean(), model_params)
    for shards in (([0, 1], [2]), ([0, 1, 2], [])):
        local_gradients = []
        for real_rows in shards:
            padded_rows = [*real_rows, 0]
            local_loss = loss(padded_rows)[:len(real_rows)].sum() * (len(shards) / 3)
            local_gradients.append(torch.autograd.grad(local_loss, model_params))
        for expected, shards_grad in zip(full, zip(*local_gradients, strict=True), strict=True):
            torch.testing.assert_close(torch.stack(shards_grad).mean(dim=0), expected)


def test_exact_alphazero_target_kl_excludes_entropy_but_not_unvisited_legal_mass():
    logits = torch.tensor([[0., log(3), -torch.inf, -torch.inf], [0., log(2), 0., -torch.inf]], requires_grad=True)
    slots = torch.tensor([[0, 1, -1], [0, 2, -1]])
    target = torch.tensor([[.25, .75, 0.], [.5, .5, 0.]])
    ce, _, kl = alphazero_terms(logits, torch.zeros(2, 3), slots, target, torch.ones(2, dtype=torch.long),
                                include_target_kl=True)
    assert ce[0] > 0
    assert kl.tolist() == pytest.approx([0., log(2)], abs=1e-7)
    assert not kl.requires_grad
