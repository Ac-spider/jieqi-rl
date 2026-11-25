"""Batched shallow lookahead using only observations and sampled hidden deals."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .game import Game, Observation

Evaluator = Callable[
    [list[Observation]], tuple[NDArray[np.floating], NDArray[np.floating]]
]
CandidateScores = list[tuple[tuple[int, float], ...]]


@dataclass(frozen=True)
class _Rollout:
    root: int
    action: int
    game: Game


class Search:
    """Rank plausible root moves by their expected outcome under a frozen policy.

    Each root uses the same hypothetical deals for all its candidates. After the
    tested move, both sides play the evaluator's policy under their own simulated
    observations. Depth counts half-moves after the tested move, so zero still
    evaluates the immediate reveal and capture outcomes.
    """

    def __init__(
        self,
        evaluator: Evaluator,
        *,
        candidates: int = 8,
        worlds: int = 16,
        depth: int = 1,
        batch_size: int = 128,
        rng: random.Random | None = None,
        deterministic: bool = True,
    ) -> None:
        if min(candidates, worlds, batch_size) < 1 or depth < 0:
            raise ValueError("candidates, worlds, and batch_size must be positive and depth nonnegative")
        self.evaluator = evaluator
        self.candidates = candidates
        self.worlds = worlds
        self.depth = depth
        self.batch_size = batch_size
        self.rng = rng if rng is not None else random.Random(0 if deterministic else None)
        self.deterministic = deterministic

    def _predictions(
        self, observations: Sequence[Observation]
    ) -> Iterator[tuple[Observation, list[int], NDArray[np.floating], float]]:
        """Evaluate each exact player view once, retaining only one batch of outputs."""
        groups: dict[Observation, list[int]] = {}
        for index, observation in enumerate(observations):
            groups.setdefault(observation, []).append(index)
        unique = list(groups.items())
        for start in range(0, len(unique), self.batch_size):
            chunk = unique[start : start + self.batch_size]
            batch = [observation for observation, _ in chunk]
            logits, values = self.evaluator(batch)
            if logits.shape != (len(batch), 8100) or values.shape != (len(batch),):
                raise ValueError("expected evaluator outputs of shape (batch, 8100) and (batch,)")
            for (observation, indices), row, value in zip(chunk, logits, values, strict=True):
                yield observation, indices, row, float(value)

    @staticmethod
    def _candidate_actions(
        observation: Observation, logits: NDArray[np.floating], limit: int
    ) -> list[int]:
        return sorted(
            observation.legal_actions, key=lambda action: (-float(logits[action]), action)
        )[:limit]

    def _play_continuation(
        self, observation: Observation, logits: NDArray[np.floating]
    ) -> int:
        if self.deterministic:
            return min(observation.legal_actions, key=lambda action: (-float(logits[action]), action))
        actions = observation.legal_actions
        legal_logits = [float(logits[action]) for action in actions]
        maximum = max(legal_logits)
        weights = [math.exp(logit - maximum) for logit in legal_logits]
        return self.rng.choices(actions, weights=weights, k=1)[0]

    def evaluate(self, observations: Sequence[Observation]) -> CandidateScores:
        """Return each root's candidates in prior-policy order and its mean scores."""
        if any(view.viewer is not None and view.viewer != view.turn for view in observations):
            raise ValueError("search requires the side-to-move observation")
        if any(not observation.legal_actions for observation in observations):
            raise ValueError("search requires a nonterminal root observation")
        totals: list[dict[int, float]] = [{} for _ in observations]
        for observation, roots, logits, _ in self._predictions(observations):
            actions = self._candidate_actions(observation, logits, self.candidates)
            for root in roots:
                totals[root] = dict.fromkeys(actions, 0.0)

        with ExitStack() as stack:
            rollouts: list[_Rollout] = []
            for root, (observation, actions) in enumerate(zip(observations, totals, strict=True)):
                with ExitStack() as worlds:
                    # Replay the public game once, then only redeal what the mover cannot know.
                    sampled = worlds.enter_context(Game.from_observation(observation, self.rng))
                    for world in range(self.worlds):
                        if world:
                            sampled = worlds.enter_context(sampled.redeal(self.rng))
                        for action in actions:
                            game = stack.enter_context(sampled.fork())
                            game.step(action)
                            rollouts.append(_Rollout(root, action, game))

            for _ in range(self.depth):
                pending = [rollout for rollout in rollouts if rollout.game.outcome is None]
                if not pending:
                    break
                current = [rollout.game.observe() for rollout in pending]
                for observation, indices, logits, _ in self._predictions(current):
                    for index in indices:
                        pending[index].game.step(self._play_continuation(observation, logits))

            pending = []
            for rollout in rollouts:
                outcome = rollout.game.outcome
                if outcome is None:
                    pending.append(rollout)
                else:
                    root_turn = observations[rollout.root].turn
                    totals[rollout.root][rollout.action] += outcome if root_turn == 0 else -outcome

            leaves = [rollout.game.observe() for rollout in pending]
            for leaf, indices, _, value in self._predictions(leaves):
                for index in indices:
                    rollout = pending[index]
                    root_turn = observations[rollout.root].turn
                    totals[rollout.root][rollout.action] += value if leaf.turn == root_turn else -value

        return [
            tuple((action, total / self.worlds) for action, total in scores.items())
            for scores in totals
        ]

    def select(self, observations: Sequence[Observation]) -> list[int]:
        """Choose one action per root, breaking ties by the root policy prior."""
        return [
            max(scores, key=lambda candidate: candidate[1])[0]
            for scores in self.evaluate(observations)
        ]
