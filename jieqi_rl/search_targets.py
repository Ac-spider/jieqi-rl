"""Collect a bounded sample of learner positions and label them using lookahead."""

import math
import random

from .game import Observation
from .ppo import Decision, SearchTarget
from .search import Search


def make_search_target(decision, first_half, second_half, worlds, temperature) -> tuple[SearchTarget, float] | None:
    """Return a soft preference only when both groups prefer the same candidate."""
    actions, first = zip(*first_half, strict=True)
    other_actions, second = zip(*second_half, strict=True)
    if actions != other_actions:
        raise ValueError("Search groups returned different candidates")
    if not all(math.isfinite(score) for score in (*first, *second)):
        raise FloatingPointError("Search policy target contains a non-finite value")
    if len(actions) < 2:
        return None
    first_size = worlds // 2
    means = [(a * first_size + b * (worlds - first_size)) / worlds
             for a, b in zip(first, second, strict=True)]
    best = max(range(len(actions)), key=means.__getitem__)
    alternatives = [index for index in range(len(actions)) if index != best]
    margin = min(scores[best] - max(scores[index] for index in alternatives) for scores in (first, second))
    if margin <= 0:
        return None
    weights = [math.exp((score - means[best]) / temperature) for score in means]
    total = sum(weights)
    legal_slots = {action: slot for slot, action in enumerate(decision.encoded.legal_actions)}
    target = SearchTarget(tuple(legal_slots[action] for action in actions),
                          tuple(weight / total for weight in weights), min(1., margin / temperature))
    return target, margin


class SearchTargetSampler:
    """Uniformly sample a fixed number of eligible decisions without retaining their games."""

    def __init__(self, args, iteration: int, rank: int):
        self.limit = args.search_targets_per_rank
        self.temperature = args.search_target_temperature
        self.seen = 0
        self.roots: list[tuple[Observation, Decision]] = []
        self.rng = random.Random(f"search-targets/{args.seed}/{iteration}/{rank}")
        self.world_rng = random.Random(f"search-target-worlds/{args.seed}/{iteration}/{rank}")

    def consider(self, observation: Observation, decision: Decision) -> None:
        if len(observation.legal_actions) < 2:
            return
        self.seen += 1
        if len(self.roots) < self.limit:
            self.roots.append((observation, decision))
        else:
            slot = self.rng.randrange(self.seen)
            if slot < self.limit:
                self.roots[slot] = (observation, decision)

    def annotate(self, evaluator, args) -> tuple[int, int, float, float]:
        """Attach targets in place and return root count, accepted count and confidence totals."""
        teacher = Search(compact_evaluator=evaluator, candidates=args.search_candidates,
                         worlds=args.search_worlds, depth=args.search_depth, batch_size=args.inference_batch,
                         rng=self.world_rng)
        roots_per_batch = max(1, args.inference_batch // (args.search_candidates * args.search_worlds))
        accepted = 0
        confidence_sum = 0.
        margin_sum = 0.
        for start in range(0, len(self.roots), roots_per_batch):
            roots = self.roots[start : start + roots_per_batch]
            first, second = teacher.evaluate_split([observation for observation, _ in roots])
            for (_, decision), a, b in zip(roots, first, second, strict=True):
                label = make_search_target(decision, a, b, args.search_worlds, self.temperature)
                if label is not None:
                    decision.search_target, margin = label
                    accepted += 1
                    confidence_sum += decision.search_target.confidence
                    margin_sum += margin
        return len(self.roots), accepted, confidence_sum, margin_sum
