"""Terminal-reward targets and the masked PPO objective."""

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from .game import Observation


@dataclass
class Decision:
    observation: Observation
    action: int
    log_prob: float
    value: float


@dataclass
class Sample:
    decision: Decision
    advantage: float
    result: int


def terminal_samples(decisions: Sequence[Decision], result: int, gae_lambda: float) -> list[Sample]:
    """One player's moves in chronological order. Gamma is one; result is in that player's view."""
    next_value = float(result)
    advantage = 0.0
    samples = []
    for decision in reversed(decisions):
        advantage = next_value - decision.value + gae_lambda * advantage
        samples.append(Sample(decision, advantage, result))
        next_value = decision.value
    samples.reverse()
    return samples


def ppo_terms(logits, wdl, actions, old_log_probs, advantages, results, clip):
    """Per-example losses, so distributed padding can be assigned zero weight."""
    distribution = torch.distributions.Categorical(logits=logits, validate_args=False)
    log_ratio = distribution.log_prob(actions) - old_log_probs
    ratio = log_ratio.exp()
    policy = -torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
    value = F.cross_entropy(wdl, 1 - results, reduction="none")
    approximate_kl = (ratio - 1) - log_ratio
    return policy, value, distribution.entropy(), approximate_kl
