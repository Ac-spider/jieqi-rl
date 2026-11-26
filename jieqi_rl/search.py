"""Batched shallow lookahead using only observations and sampled hidden deals."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from itertools import repeat
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .game import Game, Observation

Evaluator = Callable[
    [list[Observation]], tuple[NDArray[np.floating], NDArray[np.floating]]
]
CandidateScores = list[tuple[tuple[int, float], ...]]


class CompactEvaluator(Protocol):
    """Return logits in each view's legal-action order, with optional tail padding."""

    def __call__(
        self, observations: list[Observation], *, policy: bool
    ) -> tuple[NDArray[np.floating] | None, NDArray[np.floating]]: ...


@dataclass(frozen=True, slots=True)
class _ViewKey:
    observation: Observation

    def __hash__(self) -> int:
        # Equality still checks the complete observation and its full history.
        view = self.observation
        return hash((view.board, view.turn, view.viewer, view.pools, len(view.history), view.history[-1:]))


@dataclass(slots=True)
class _RootScores:
    turn: int
    totals: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Rollout:
    root: _RootScores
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
        evaluator: Evaluator | None = None,
        *,
        compact_evaluator: CompactEvaluator | None = None,
        candidates: int = 8,
        worlds: int = 16,
        depth: int = 1,
        batch_size: int = 128,
        rng: random.Random | None = None,
        deterministic: bool = True,
    ) -> None:
        if min(candidates, worlds, batch_size) < 1 or depth < 0:
            raise ValueError("candidates, worlds, and batch_size must be positive and depth nonnegative")
        if (evaluator is None) == (compact_evaluator is None):
            raise ValueError("provide exactly one dense or compact evaluator")
        self.evaluator = evaluator
        self.compact_evaluator = compact_evaluator
        self.candidates = candidates
        self.worlds = worlds
        self.depth = depth
        self.batch_size = batch_size
        self.rng = rng if rng is not None else random.Random(0 if deterministic else None)
        self.deterministic = deterministic

    def _predictions(
        self, observations: Sequence[Observation], *, policy: bool
    ) -> Iterator[tuple[Observation, list[int], NDArray[np.floating] | None, float]]:
        """Evaluate each exact player view once, retaining only one batch of outputs."""
        groups: dict[_ViewKey, list[int]] = {}
        for index, observation in enumerate(observations):
            groups.setdefault(_ViewKey(observation), []).append(index)
        unique = list(groups.items())
        for start in range(0, len(unique), self.batch_size):
            chunk = unique[start : start + self.batch_size]
            batch = [key.observation for key, _ in chunk]
            if self.compact_evaluator is None:
                assert self.evaluator is not None
                logits, values = self.evaluator(batch)
                if logits.shape != (len(batch), 8100):
                    raise ValueError("expected dense evaluator logits of shape (batch, 8100)")
            else:
                logits, values = self.compact_evaluator(batch, policy=policy)
                if policy and (
                    logits is None or logits.ndim != 2 or logits.shape[0] != len(batch)
                    or logits.shape[1] < max(len(view.legal_actions) for view in batch)
                ):
                    raise ValueError("expected compact evaluator logits for every legal action")
            if values.shape != (len(batch),):
                raise ValueError("expected evaluator values of shape (batch,)")
            for index, ((key, indices), value) in enumerate(zip(chunk, values, strict=True)):
                observation = key.observation
                row = None
                if policy:
                    assert logits is not None
                    if self.compact_evaluator is None:
                        row = logits[index, list(observation.legal_actions)]
                    else:
                        row = logits[index, :len(observation.legal_actions)]
                yield observation, indices, row, float(value)

    @staticmethod
    def _candidate_actions(
        observation: Observation, logits: NDArray[np.floating], limit: int
    ) -> list[int]:
        ranked = sorted(zip(logits, observation.legal_actions, strict=True),
                        key=lambda item: (-float(item[0]), item[1]))
        return [action for _, action in ranked[:limit]]

    def _continuations(
        self, observation: Observation, logits: NDArray[np.floating], count: int
    ) -> Iterator[int] | list[int]:
        actions = observation.legal_actions
        if self.deterministic:
            _, best = min(zip(logits, actions, strict=True), key=lambda item: (-float(item[0]), item[1]))
            return repeat(best, count)
        maximum = float(logits.max())
        weights = [math.exp(float(logit) - maximum) for logit in logits]
        return self.rng.choices(actions, weights=weights, k=count)

    def evaluate(self, observations: Sequence[Observation]) -> CandidateScores:
        """Return each root's candidates in prior-policy order and its mean scores."""
        return self._evaluate(observations, (self.worlds,))[0]

    def evaluate_split(self, observations: Sequence[Observation]) -> tuple[CandidateScores, CandidateScores]:
        """Score the first ``worlds // 2`` sampled layouts and the rest separately."""
        first = self.worlds // 2
        if not first:
            raise ValueError("split search requires at least two worlds")
        left, right = self._evaluate(observations, (first, self.worlds - first))
        return left, right

    def _evaluate(
        self, observations: Sequence[Observation], world_counts: tuple[int, ...]
    ) -> tuple[CandidateScores, ...]:
        if any(view.viewer is not None and view.viewer != view.turn for view in observations):
            raise ValueError("search requires the side-to-move observation")
        if any(not observation.legal_actions for observation in observations):
            raise ValueError("search requires a nonterminal root observation")
        groups = [[_RootScores(view.turn) for view in observations] for _ in world_counts]
        for observation, roots, logits, _ in self._predictions(observations, policy=True):
            assert logits is not None
            actions = self._candidate_actions(observation, logits, self.candidates)
            for group in groups:
                for index in roots:
                    group[index].totals = dict.fromkeys(actions, 0.0)

        with ExitStack() as stack:
            rollouts: list[_Rollout] = []
            for index, observation in enumerate(observations):
                # Replay once and close each temporary deal as soon as its branches exist.
                with Game.from_observation(observation, self.rng) as base:
                    first_world = True
                    for group, world_count in zip(groups, world_counts, strict=True):
                        root = group[index]
                        for _ in range(world_count):
                            with (nullcontext(base) if first_world else base.redeal(self.rng)) as sampled:
                                for action in root.totals:
                                    game = stack.enter_context(sampled.fork())
                                    game.step(action)
                                    rollouts.append(_Rollout(root, action, game))
                            first_world = False

            for _ in range(self.depth):
                pending = [rollout for rollout in rollouts if rollout.game.outcome is None]
                if not pending:
                    break
                current = [rollout.game.observe() for rollout in pending]
                for observation, indices, logits, _ in self._predictions(current, policy=True):
                    assert logits is not None
                    actions = self._continuations(observation, logits, len(indices))
                    for index, action in zip(indices, actions, strict=True):
                        pending[index].game.step(action)

            pending = []
            for rollout in rollouts:
                outcome = rollout.game.outcome
                if outcome is None:
                    pending.append(rollout)
                else:
                    root = rollout.root
                    root.totals[rollout.action] += outcome if root.turn == 0 else -outcome

            leaves = [rollout.game.observe() for rollout in pending]
            for leaf, indices, _, value in self._predictions(leaves, policy=False):
                for index in indices:
                    rollout = pending[index]
                    root = rollout.root
                    root.totals[rollout.action] += value if leaf.turn == root.turn else -value

        return tuple(
            [tuple((action, total / world_count) for action, total in root.totals.items()) for root in group]
            for group, world_count in zip(groups, world_counts, strict=True)
        )

    def select(self, observations: Sequence[Observation]) -> list[int]:
        """Choose one action per root, breaking ties by the root policy prior."""
        return [
            max(scores, key=lambda candidate: candidate[1])[0]
            for scores in self.evaluate(observations)
        ]
