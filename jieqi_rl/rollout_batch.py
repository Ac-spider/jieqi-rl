"""Pack a rank's PPO samples once for repeated minibatch selection."""

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from .model import ModelInput, collate
from .ppo import Sample


@dataclass(frozen=True, slots=True)
class RolloutBatch:
    inputs: ModelInput
    actions: Tensor
    log_probs: Tensor
    targets: Tensor
    outcome_classes: Tensor
    advantages: Tensor

    @classmethod
    def from_samples(cls, samples: Sequence[Sample], device: torch.device | str) -> "RolloutBatch":
        """Collate on the host and move each contiguous tensor to the training device."""
        if not samples:
            raise ValueError("At least one PPO sample is required")
        decisions = [row.decision for row in samples]
        return cls(
            inputs=collate([decision.encoded for decision in decisions]).to(device),
            actions=torch.tensor([decision.action for decision in decisions], dtype=torch.long).to(device),
            log_probs=torch.tensor([decision.log_prob for decision in decisions], dtype=torch.float32).to(device),
            targets=torch.tensor([row.target for row in samples], dtype=torch.float32).to(device),
            outcome_classes=torch.tensor([1 - row.result for row in samples], dtype=torch.long).to(device),
            advantages=torch.tensor([row.advantage for row in samples], dtype=torch.float32).to(device),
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
        )
