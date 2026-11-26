"""PPO and AlphaZero objectives for player-relative masked training data."""

from dataclasses import dataclass
from math import fsum, isclose, isfinite
from typing import Sequence

import torch
import torch.nn.functional as F

from .critic_labels import CriticAuxTarget
from .model import EncodedObservation
from .reward import RewardConfig, Target


@dataclass(frozen=True, slots=True)
class SearchTarget:
    """A search distribution over selected slots in one decision's legal actions."""

    slots: tuple[int, ...]
    probabilities: tuple[float, ...]
    confidence: float

    def __post_init__(self) -> None:
        if not self.slots or len(self.slots) != len(self.probabilities):
            raise ValueError("Search target must give one probability per candidate")
        if min(self.slots) < 0 or len(set(self.slots)) != len(self.slots):
            raise ValueError("Search candidate slots must be distinct and nonnegative")
        if (any(not isfinite(p) or p < 0 for p in self.probabilities)
                or not isclose(fsum(self.probabilities), 1.0, rel_tol=1e-6)):
            raise ValueError("Search target probabilities must sum to one")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Search target confidence must lie in [0, 1]")


@dataclass(frozen=True, slots=True)
class ActionQTarget:
    """Observed root action values and visit counts in one decision's legal slots."""

    slots: tuple[int, ...]
    values: tuple[float, ...]
    visits: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.slots or not len(self.slots) == len(self.values) == len(self.visits):
            raise ValueError("Action Q targets require aligned slots, values, and visits")
        if min(self.slots) < 0 or len(set(self.slots)) != len(self.slots):
            raise ValueError("Action Q slots must be distinct and nonnegative")
        if any(not -1 <= value <= 1 for value in self.values):
            raise ValueError("Action Q values must lie in [-1, 1]")
        if any(type(count) is not int or count < 1 for count in self.visits):
            raise ValueError("Action Q targets require positive integer visits")


@dataclass(slots=True)
class Decision:
    encoded: EncodedObservation
    action: int
    log_prob: float
    value: float  # Expected utility of the game under the network that acted.
    potential: float = 0.0  # Material potential of the observation that was acted on.
    outcome_log_probs: tuple[float, float, float] | None = None
    search_target: SearchTarget | None = None
    action_q_target: ActionQTarget | None = None
    # Playout cap randomization: a fast search still chooses the move, but only a full
    # search budget produces a policy and action Q label.
    full_search: bool = True


@dataclass(slots=True)
class Sample:
    decision: Decision
    advantage: float
    target: Target  # Win, draw and loss shares for the utility head.
    result: int  # Rules outcome from this player's view, independent of shaping.
    policy_only: bool = False  # Historical reanalysis has no current-trajectory outcome label.
    critic_aux: CriticAuxTarget | None = None
    # Only self-play outcomes describe play against the current policy, which search assumes.
    value_label: bool = True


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


def search_policy_loss(
    logits: torch.Tensor, slots: torch.Tensor, probabilities: torch.Tensor, confidence: torch.Tensor,
) -> torch.Tensor:
    """Confidence-weighted cross entropy conditional on the evaluated legal slots."""
    if slots.shape[1] == 0:
        return logits[:, :0].float().sum(dim=1)
    valid = (slots >= 0) & (confidence[:, None] > 0)
    candidate_logits = logits.gather(1, slots.masked_fill(~valid, 0)).float()
    candidate_logits = candidate_logits.masked_fill(~valid, -torch.inf)
    # Log softmax needs at least one finite value even for an unlabeled row.
    candidate_logits = candidate_logits.masked_fill(~valid.any(dim=1, keepdim=True), 0.0)
    log_probs = F.log_softmax(candidate_logits, dim=1)
    log_probs = log_probs.masked_fill(~valid | (probabilities == 0), 0.0)
    return -(probabilities * log_probs).sum(dim=1) * confidence


def alphazero_terms(
    logits: torch.Tensor, wdl: torch.Tensor, slots: torch.Tensor, probabilities: torch.Tensor,
    outcome_classes: torch.Tensor, *, include_target_kl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-position search-policy and rules-WDL cross entropies.

    The logits cover every legal move even when the sparse target only records
    visited actions. Unvisited legal moves still contribute to the normalizer.
    """
    log_policy = F.log_softmax(logits.float(), dim=1)
    valid = (slots >= 0) & (probabilities > 0)
    log_visits = log_policy.gather(1, slots.masked_fill(~valid, 0)).masked_fill(~valid, 0.0)
    policy = -(probabilities * log_visits).sum(dim=1)
    outcome = F.cross_entropy(wdl.float(), outcome_classes, reduction="none")
    if include_target_kl:
        target_log_probs = probabilities.detach().masked_fill(~valid, 1.0).log()
        negative_target_entropy = (probabilities.detach() * target_log_probs).sum(dim=1)
        target_kl = (policy.detach() + negative_target_entropy).clamp_min(0.0)
        return policy, outcome, target_kl
    return policy, outcome


def action_q_loss(
    predictions: torch.Tensor, slots: torch.Tensor, values: torch.Tensor, visits: torch.Tensor, *,
    min_visits: int = 1,
) -> torch.Tensor:
    """Per-root visit-weighted squared error over observed actions with enough visits."""
    valid = (slots >= 0) & (visits >= min_visits)
    selected = predictions.gather(1, slots.masked_fill(~valid, 0)).float().masked_fill(~valid, 0.0)
    expected = values.float().detach().masked_fill(~valid, 0.0)
    weights = visits.float().masked_fill(~valid, 0.0)
    return ((selected - expected).square() * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
