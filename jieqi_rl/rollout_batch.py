"""Build search decisions and pack a rank's samples for repeated minibatch selection."""

from dataclasses import dataclass
from math import exp, isfinite, log
from random import Random
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np
import torch
from torch import Tensor

from .critic_labels import MATERIAL_HORIZONS, TACTICAL_WIDTH, CriticAuxTarget
from .game import Observation
from .model import ModelInput, collate, encode_observation
from .ppo import ActionQTarget, Decision, Sample, SearchTarget
from .reward import RewardConfig

if TYPE_CHECKING:
    from .az_search import PUCTSearch, RootBudget, TacticalFactory
    from .game import Game


class AlphaZeroRollout:
    """Play MCTS moves and store the corresponding search policy targets."""

    def __init__(
        self, search: "PUCTSearch", *, opening_plies: int, temperature: float, rng: Random, track_action_q: bool = True,
        full_fraction: float = 1.0, fast_budget: "RootBudget | None" = None,
    ) -> None:
        if opening_plies < 0 or not isfinite(temperature) or temperature < 0:
            raise ValueError("AlphaZero opening plies and temperature must be nonnegative")
        if not (isfinite(full_fraction) and 0 < full_fraction <= 1) or (full_fraction < 1 and fast_budget is None):
            raise ValueError("Playout cap randomization needs a full fraction in (0, 1] and a fast budget")
        self.full_fraction = full_fraction
        self.fast_budget = fast_budget
        self.search = search
        self.opening_plies = opening_plies
        self.temperature = temperature
        self.rng = rng
        self.track_action_q = track_action_q

    def sample(self, observations: list[Observation], *,
               world_factories: Sequence[Callable[[Random], "Game"]] | None = None,
               tactical_factories: Sequence["TacticalFactory"] | None = None) -> list[Decision]:
        decisions, _ = self.sample_with_visits(
            observations, world_factories=world_factories, tactical_factories=tactical_factories,
        )
        return decisions

    def sample_with_visits(
        self, observations: list[Observation], *,
        world_factories: Sequence[Callable[[Random], "Game"]] | None = None,
        tactical_factories: Sequence["TacticalFactory"] | None = None,
    ) -> tuple[list[Decision], list[tuple[int, ...]]]:
        """Return played decisions and their actual root visits in legal move order."""
        if not observations:
            return [], []
        encoded = [encode_observation(observation) for observation in observations]
        decisions = []
        visits_by_root = []
        factories = {}
        if world_factories is not None:
            factories["world_factories"] = world_factories
        if tactical_factories is not None:
            factories["tactical_factories"] = tactical_factories
        full = [True] * len(observations)
        if self.full_fraction < 1:
            # KataGo-style playout cap randomization: most moves use a cheap search and
            # contribute only their game outcome; the rest carry full search policy labels.
            full = [self.rng.random() < self.full_fraction for _ in observations]
            factories["budgets"] = [None if is_full else self.fast_budget for is_full in full]
        roots = self.search.evaluate(observations, **factories)
        for observation, row, root, is_full in zip(observations, encoded, roots, full, strict=True):
            legal = observation.legal_actions
            if root.actions != legal or len(root.visits) != len(legal):
                raise ValueError("AlphaZero root visits must align with the observation's legal actions")
            total = sum(root.visits)
            if any(visits < 0 for visits in root.visits):
                raise ValueError("AlphaZero root visits must be nonnegative")
            if root.policy is not None or root.selected_action is not None:
                if root.policy is None or len(root.policy) != len(legal) or root.selected_action not in legal:
                    raise ValueError("Gumbel search requires a full legal policy and a legal selected action")
                action = root.selected_action
                target = SearchTarget(tuple(range(len(legal))), root.policy, 1.0)
            else:
                if total <= 0:
                    raise ValueError("AlphaZero requires positive visits when no search policy is supplied")
                most_visits = max(root.visits)
                if self.temperature > 0 and len(observation.history) < self.opening_plies:
                    weights = [exp(log(visits / most_visits) / self.temperature) if visits else 0.0
                               for visits in root.visits]
                    action = self.rng.choices(legal, weights=weights, k=1)[0]
                else:
                    action = legal[root.visits.index(most_visits)]
                visited_slots = tuple(slot for slot, visits in enumerate(root.visits) if visits)
                target = SearchTarget(visited_slots, tuple(root.visits[slot] / total for slot in visited_slots), 1.0)
            q_target = action_q_target_from_search(root.visits, root.action_q) if self.track_action_q else None
            # A forced or proved root needs no search, so its exact target is always a label.
            decisions.append(Decision(row, action, 0.0, root.value, search_target=target, action_q_target=q_target,
                                      full_search=is_full or total == 0))
            visits_by_root.append(root.visits)
        return decisions, visits_by_root


def action_q_target_from_search(
    visits: Sequence[int], action_q: Sequence[float | None] | None,
) -> ActionQTarget | None:
    """Keep only raw observed action values. A tactical proof need not have sampled visits."""
    if action_q is None:
        return None
    observed = []
    for slot, (count, value) in enumerate(zip(visits, action_q, strict=True)):
        if (value is None) != (count == 0):
            raise ValueError("Search action Q values must exactly match visited moves")
        if value is not None:
            observed.append((slot, value, count))
    if not observed:
        return None
    slots, values, counts = zip(*observed, strict=True)
    return ActionQTarget(slots, values, counts)


def alphazero_episode_samples(
    decisions: Sequence[Decision], result: int, *, critic_aux: Sequence[CriticAuxTarget | None] | None = None,
    value_label: bool = True,
) -> list[Sample]:
    """Use the exact rules WDL label for the recorded player's complete trajectory."""
    if result not in (-1, 0, 1):
        raise ValueError("AlphaZero requires a finished episode with a rules outcome")
    if any(decision.search_target is None for decision in decisions):
        raise ValueError("AlphaZero learner decisions must all have root search targets")
    target = RewardConfig().target(result)
    labels = (None,) * len(decisions) if critic_aux is None else critic_aux
    return [Sample(decision, 0.0, target, result, critic_aux=label, value_label=value_label)
            for decision, label in zip(decisions, labels, strict=True)]


@dataclass(frozen=True, slots=True)
class PackedSearchTargets:
    slots: Tensor
    probabilities: Tensor
    confidence: Tensor

    @classmethod
    def from_decisions(
        cls, decisions: Sequence[Decision], device: torch.device | str,
    ) -> "PackedSearchTargets | None":
        annotated = [
            (index, decision, target) for index, decision in enumerate(decisions)
            if (target := decision.search_target) is not None
        ]
        if not annotated:
            return None
        width = max(len(target.slots) for _, _, target in annotated)
        slots = np.full((len(decisions), width), -1, dtype=np.int64)
        probabilities = np.zeros((len(decisions), width), dtype=np.float32)
        confidence = np.zeros(len(decisions), dtype=np.float32)
        for index, decision, target in annotated:
            if max(target.slots) >= len(decision.encoded.legal_actions):
                raise ValueError("Search target points outside its decision's legal action slots")
            length = len(target.slots)
            slots[index, :length] = target.slots
            probabilities[index, :length] = target.probabilities
            confidence[index] = target.confidence
        return cls(
            torch.from_numpy(slots).to(device),
            torch.from_numpy(probabilities).to(device),
            torch.from_numpy(confidence).to(device),
        )

    def index_select(self, indices: Tensor) -> "PackedSearchTargets":
        return PackedSearchTargets(
            self.slots.index_select(0, indices),
            self.probabilities.index_select(0, indices),
            self.confidence.index_select(0, indices),
        )


@dataclass(frozen=True, slots=True)
class PackedActionQTargets:
    slots: Tensor
    values: Tensor
    visits: Tensor

    @classmethod
    def from_decisions(
        cls, decisions: Sequence[Decision], device: torch.device | str,
    ) -> "PackedActionQTargets | None":
        annotated = [
            (index, decision, target) for index, decision in enumerate(decisions)
            if (target := decision.action_q_target) is not None
        ]
        if not annotated:
            return None
        width = max(len(target.slots) for _, _, target in annotated)
        slots = np.full((len(decisions), width), -1, dtype=np.int64)
        values = np.zeros((len(decisions), width), dtype=np.float32)
        visits = np.zeros((len(decisions), width), dtype=np.int64)
        for index, decision, target in annotated:
            if max(target.slots) >= len(decision.encoded.legal_actions):
                raise ValueError("Action Q target points outside its decision's legal action slots")
            length = len(target.slots)
            slots[index, :length] = target.slots
            values[index, :length] = target.values
            visits[index, :length] = target.visits
        return cls(torch.from_numpy(slots).to(device), torch.from_numpy(values).to(device),
                   torch.from_numpy(visits).to(device))

    def index_select(self, indices: Tensor) -> "PackedActionQTargets":
        return PackedActionQTargets(self.slots.index_select(0, indices), self.values.index_select(0, indices),
                                    self.visits.index_select(0, indices))


def _pack_critic_labels(
    samples: Sequence[Sample], attribute: str, width: int, device: torch.device | str,
) -> tuple[Tensor | None, Tensor | None]:
    missing = (None,) * width
    values = np.asarray([
        getattr(sample.critic_aux, attribute) if sample.critic_aux is not None and not sample.policy_only else missing
        for sample in samples
    ], dtype=np.float32)
    mask = np.isfinite(values)
    if not mask.any():
        return None, None
    values[~mask] = 0.0
    return torch.from_numpy(values).to(device), torch.from_numpy(mask).to(device)


def _optional_rows(tensor: Tensor | None, indices: Tensor) -> Tensor | None:
    return None if tensor is None else tensor.index_select(0, indices)


@dataclass(frozen=True, slots=True)
class RolloutBatch:
    inputs: ModelInput
    actions: Tensor
    log_probs: Tensor
    targets: Tensor
    outcome_classes: Tensor
    advantages: Tensor
    search_targets: PackedSearchTargets | None = None
    action_q_targets: PackedActionQTargets | None = None
    policy_only: Tensor | None = None
    tactical_targets: Tensor | None = None
    tactical_mask: Tensor | None = None
    material_targets: Tensor | None = None
    material_mask: Tensor | None = None
    no_policy: Tensor | None = None  # Fast-search rows: train value heads only.
    no_value: Tensor | None = None  # Rows against frozen opponents: train policy heads only.

    @classmethod
    def from_samples(cls, samples: Sequence[Sample], device: torch.device | str) -> "RolloutBatch":
        """Collate on the host and move each contiguous tensor to the training device."""
        if not samples:
            raise ValueError("At least one PPO sample is required")
        decisions = [row.decision for row in samples]
        policy_only = [row.policy_only for row in samples]
        no_policy = [not decision.full_search for decision in decisions]
        no_value = [not row.value_label for row in samples]
        tactical_targets = tactical_mask = material_targets = material_mask = None
        if any(row.critic_aux is not None for row in samples):
            tactical_targets, tactical_mask = _pack_critic_labels(samples, "tactical", TACTICAL_WIDTH, device)
            material_targets, material_mask = _pack_critic_labels(samples, "material", len(MATERIAL_HORIZONS), device)
        return cls(
            inputs=collate([decision.encoded for decision in decisions]).to(device),
            actions=torch.tensor([decision.action for decision in decisions], dtype=torch.long).to(device),
            log_probs=torch.tensor([decision.log_prob for decision in decisions], dtype=torch.float32).to(device),
            targets=torch.tensor([row.target for row in samples], dtype=torch.float32).to(device),
            outcome_classes=torch.tensor([1 - row.result for row in samples], dtype=torch.long).to(device),
            advantages=torch.tensor([row.advantage for row in samples], dtype=torch.float32).to(device),
            search_targets=PackedSearchTargets.from_decisions(decisions, device),
            action_q_targets=PackedActionQTargets.from_decisions(decisions, device),
            policy_only=torch.tensor(policy_only, dtype=torch.bool).to(device) if any(policy_only) else None,
            tactical_targets=tactical_targets, tactical_mask=tactical_mask,
            material_targets=material_targets, material_mask=material_mask,
            no_policy=torch.tensor(no_policy, dtype=torch.bool).to(device) if any(no_policy) else None,
            no_value=torch.tensor(no_value, dtype=torch.bool).to(device) if any(no_value) else None,
        )

    def index_select(self, indices: Tensor) -> "RolloutBatch":
        """Select minibatch rows by their original index on the training device."""
        return RolloutBatch(
            inputs=self.inputs.index_select(indices),
            actions=self.actions.index_select(0, indices),
            log_probs=self.log_probs.index_select(0, indices),
            targets=self.targets.index_select(0, indices),
            outcome_classes=self.outcome_classes.index_select(0, indices),
            advantages=self.advantages.index_select(0, indices),
            search_targets=None if self.search_targets is None else self.search_targets.index_select(indices),
            action_q_targets=None if self.action_q_targets is None else self.action_q_targets.index_select(indices),
            policy_only=_optional_rows(self.policy_only, indices),
            tactical_targets=_optional_rows(self.tactical_targets, indices),
            tactical_mask=_optional_rows(self.tactical_mask, indices),
            material_targets=_optional_rows(self.material_targets, indices),
            material_mask=_optional_rows(self.material_mask, indices),
            no_policy=_optional_rows(self.no_policy, indices),
            no_value=_optional_rows(self.no_value, indices),
        )
