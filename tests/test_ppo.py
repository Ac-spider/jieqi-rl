import pytest
import torch

from jieqi_rl.ppo import Decision, ppo_terms, terminal_samples


def test_terminal_advantages_follow_each_players_own_timeline():
    decisions = [Decision(None, 0, 0, 0.2), Decision(None, 1, 0, -0.1)]
    win = terminal_samples(decisions, 1, 0.5)
    loss = terminal_samples(decisions, -1, 0.5)
    assert [sample.advantage for sample in win] == pytest.approx([0.25, 1.1])
    assert [sample.advantage for sample in loss] == pytest.approx([-0.75, -0.9])
    assert [sample.result for sample in win] == [1, 1]
    assert [sample.result for sample in loss] == [-1, -1]


def test_ppo_one_legal_move_has_finite_gradient_and_correct_wdl_labels():
    logits = torch.tensor([[0.0, -torch.inf]] * 3, requires_grad=True)
    wdl = torch.tensor([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0]], requires_grad=True)
    policy, value, entropy, kl = ppo_terms(
        logits, wdl, torch.zeros(3, dtype=torch.long), torch.zeros(3),
        torch.tensor([1.0, 0.0, -1.0]), torch.tensor([1, 0, -1]), 0.2,
    )
    assert policy.tolist() == [-1, 0, 1]
    assert value.tolist() == pytest.approx([0.2395448] * 3)
    assert entropy.tolist() == [0, 0, 0]
    assert kl.tolist() == [0, 0, 0]
    (policy + value - entropy).sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.isfinite(wdl.grad).all()
