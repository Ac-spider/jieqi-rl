"""Snapshot selection and results for the self-play league."""

import random
from dataclasses import dataclass

# Results fade by this factor every iteration, so priorities follow the learner's
# current strength rather than games it played many updates ago.
RESULT_DECAY = 0.9


@dataclass
class Snapshot:
    iteration: int
    wins: float = 0.0
    draws: float = 0.0
    losses: float = 0.0

    @property
    def filename(self) -> str:
        return f"snapshot-{self.iteration:06d}.pt"

    @property
    def priority(self) -> float:
        # Bayesian smoothing before upweighting opponents the learner struggles against.
        score = (self.wins + 0.5 * self.draws + 2) / (self.wins + self.draws + self.losses + 4)
        return max(0.05, 1.0 - score)

    def record(self, wins: float, draws: float, losses: float) -> None:
        """Fold in the learner's results from one more iteration against this snapshot."""
        self.wins = self.wins * RESULT_DECAY + wins
        self.draws = self.draws * RESULT_DECAY + draws
        self.losses = self.losses * RESULT_DECAY + losses


def choose_snapshots(pool: list[Snapshot], rng: random.Random, prioritized: bool) -> tuple[Snapshot, Snapshot]:
    """Pick at most two models to load this round, one recent and one older."""
    recent = pool[-3:]
    older = pool[:-3] or recent
    recent_weights = [item.priority for item in recent] if prioritized else None
    older_weights = [item.priority for item in older] if prioritized else None
    return rng.choices(recent, weights=recent_weights)[0], rng.choices(older, weights=older_weights)[0]
