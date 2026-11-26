import torch

from jieqi_rl.ppo import action_q_loss


def test_q_loss_uses_only_observed_edges_and_raw_visit_weights():
    predictions = torch.tensor([[0.5, -0.25, 1.0, float("nan")], [0.2, 0.3, 0.4, 0.0]], requires_grad=True)
    slots = torch.tensor([[0, 1, 2, -1], [-1, -1, -1, -1]])
    values = torch.tensor([[0.0, 0.75, -1.0, float("nan")], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    counts = torch.tensor([[2, 6, 1, 0], [0, 0, 0, 0]])
    loss = action_q_loss(predictions, slots, values, counts, min_visits=2)
    torch.testing.assert_close(loss, torch.tensor([0.8125, 0.0]))
    loss.sum().backward()
    torch.testing.assert_close(predictions.grad, torch.tensor([[0.25, -1.5, 0, 0], [0, 0, 0, 0]]))
    assert values.grad is None


def test_empty_action_q_columns_leave_a_zero_gradient_connected():
    predictions = torch.ones((2, 3), requires_grad=True)
    empty_slots = torch.empty((2, 0), dtype=torch.long)
    loss = action_q_loss(predictions, empty_slots, empty_slots.float(), empty_slots)
    loss.sum().backward()
    torch.testing.assert_close(loss, torch.zeros(2))
    torch.testing.assert_close(predictions.grad, torch.zeros_like(predictions))
