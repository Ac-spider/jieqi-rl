"""Advantage estimation for one player's decisions and the masked PPO objective."""

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from .model import EncodedObservation
from .reward import RewardConfig, Target


@dataclass(slots=True)
class Decision:
    encoded: EncodedObservation
    action: int
    log_prob: float
    value: float  # Expected utility of the game under the network that acted.
    potential: float = 0.0  # Material potential of the observation that was acted on.
    outcome_log_probs: tuple[float, float, float] | None = None


@dataclass(slots=True)
class Sample:
    decision: Decision
    advantage: float
    target: Target  # Win, draw and loss shares for the utility head.
    result: int  # Rules outcome from this player's view, independent of shaping.


def episode_samples(
    decisions: Sequence[Decision], target: Target, gae_lambda: float, reward: RewardConfig = RewardConfig(),
    *, result: int,
) -> list[Sample]:
    """GAE over one player's moves in chronological order, with a discount of one.

    ``target`` is that player's value target for the finished game. The advantage
    bootstraps from the value plus the shaping potential. A finished game has no
    potential left, so its baseline is the plain utility of the target.
    """
    next_baseline = reward.utility(target)
    advantage = 0.0
    samples = []
    for decision in reversed(decisions):
        baseline = decision.value + reward.shaping * decision.potential
        advantage = next_baseline - baseline + gae_lambda * advantage
        samples.append(Sample(decision, advantage, target, result))
        next_baseline = baseline
    samples.reverse()
    return samples


def ppo_terms(logits, wdl, actions, old_log_probs, advantages, targets, clip):
    """Per-example losses and diagnostics, so distributed padding can be assigned zero weight."""
    distribution = torch.distributions.Categorical(logits=logits, validate_args=False)
    log_ratio = distribution.log_prob(actions) - old_log_probs
    ratio = log_ratio.exp()
    policy = -torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
    value = F.cross_entropy(wdl, targets, reduction="none")
    approximate_kl = (ratio - 1) - log_ratio
    clipped = ((ratio - 1).abs() > clip).to(ratio.dtype)
    return policy, value, distribution.entropy(), approximate_kl, clipped
