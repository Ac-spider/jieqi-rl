"""Batched information-set PUCT for policy improvement from sampled Jieqi deals."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from random import Random

import numpy as np
from numpy.typing import NDArray

from .game import Game, Observation
from .search import CompactEvaluator, _ViewKey


@dataclass(frozen=True, slots=True)
class GumbelQuality:
    """Observed comparisons on shared deals, after ranking the sampled actions."""

    candidates: int
    legal_actions: int
    initial_worlds: int
    finalist_worlds: int
    finalist_delta: float | None
    finalist_delta_std: float | None
    finalist_world_wins: int
    finalist_world_losses: int
    cutoff_split_checks: int
    cutoff_split_reversals: int


@dataclass(frozen=True, slots=True)
class RootBudget:
    """Gumbel simulations, initial candidates and adaptive simulation cap for one root."""

    simulations: int
    candidates: int
    max_simulations: int


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Root legal actions, aligned visit counts, and backed-up root-side mean outcome."""

    actions: tuple[int, ...]
    visits: tuple[int, ...]
    value: float
    policy: tuple[float, ...] | None = None
    selected_action: int | None = None
    action_q: tuple[float | None, ...] | None = None
    proven_outcome: int | None = None
    quality: GumbelQuality | None = None

    @property
    def simulations(self) -> int:
        return sum(self.visits)


@dataclass(slots=True)
class _Node:
    turn: int
    actions: tuple[int, ...]
    priors: list[float]
    visits: list[int] = field(init=False)
    value_sums: list[float] = field(init=False)
    total_visits: int = 0

    def __post_init__(self) -> None:
        self.visits = [0] * len(self.actions)
        self.value_sums = [0.0] * len(self.actions)

    def select(self, c_puct: float) -> int:
        scale = c_puct * math.sqrt(max(1, self.total_visits))

        def key(index: int) -> tuple[float, float, int]:
            visits = self.visits[index]
            mean = self.value_sums[index] / visits if visits else 0.0
            prior = self.priors[index]
            return mean + scale * prior / (1 + visits), prior, -self.actions[index]

        return max(range(len(self.actions)), key=key)

    def action_values(self) -> tuple[float | None, ...]:
        return tuple(total / visits if visits else None
                     for total, visits in zip(self.value_sums, self.visits, strict=True))

    def mean_value(self) -> float:
        return sum(self.value_sums) / self.total_visits


_Path = list[tuple[_Node, int]]
_Tree = dict[_ViewKey, _Node]
_Leaf = tuple[_Tree, _Path, _ViewKey]
WorldFactory = Callable[[Random], Game]
TacticalFactory = Callable[[], tuple[int | None, ...]]
_Prediction = tuple[list[float], float, NDArray[np.float64]]


def _matching_observations(expected: Observation, actual: Observation) -> bool:
    view = expected if expected.viewer is not None else replace(expected, viewer=expected.turn)
    return actual == view and (view.packed_history is None or actual.packed_history == view.packed_history)


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    probabilities = np.exp(logits - logits.max())
    return probabilities / probabilities.sum()


def _round_sizes(candidates: int) -> list[int]:
    sizes = []
    while candidates > 1:
        sizes.append(candidates)
        candidates = (candidates + 1) // 2
    return sizes


@dataclass(slots=True)
class _RootHalving:
    node: _Node
    logits: NDArray[np.float64]
    noise: NDArray[np.float64]
    baseline: float
    c_visit: float
    c_scale: float
    record_quality: bool
    winner: int | None = None
    quality: GumbelQuality | None = None

    def policy_logits(self) -> NDArray[np.float64]:
        """Ranking scores: unvisited actions complete with the raw network value, which cancels among candidates."""
        return self._completed_logits(self.baseline)

    def target_logits(self) -> NDArray[np.float64]:
        """Training target: unvisited actions take v_mix (Danihelka et al. 2022, eq. 33)."""
        visits = mass = weighted = total = 0.0
        for prior, value_sum, count in zip(self.node.priors, self.node.value_sums, self.node.visits, strict=True):
            if count:
                visits += count
                mass += prior
                weighted += prior * (value_sum / count)
                total += value_sum
        if not visits:
            return self._completed_logits(self.baseline)
        mean = weighted / mass if mass > 0 else total / visits
        return self._completed_logits((self.baseline + visits * mean) / (1 + visits))

    def _completed_logits(self, completion: float) -> NDArray[np.float64]:
        # Use the fixed WDL interval rather than magnifying arbitrarily small
        # differences with a position-specific min/max range.
        scale = (self.c_visit + max(self.node.visits)) * self.c_scale * 0.5
        if not math.isfinite(scale):
            raise ValueError("Gumbel Q transformation scale must be finite")
        improvements = np.asarray([
            (total / visits - completion) * scale if visits else 0.0
            for total, visits in zip(self.node.value_sums, self.node.visits, strict=True)
        ])
        return self.logits + improvements

    def _rank(self, slots: Sequence[int], scores: NDArray[np.float64]) -> list[int]:
        return sorted(slots, key=lambda slot: (-scores[slot], self.node.actions[slot]))

    def schedule(
        self, simulations: int, max_candidates: int, max_simulations: int, adaptive_margin: float
    ) -> Iterator[tuple[tuple[int, ...], int]]:
        """Yield one shared-world action block and resume once every slot is backed up."""
        initial_scores = self.logits + self.noise
        eligible = list(np.flatnonzero(np.isfinite(self.logits)))
        slots = self._rank(eligible, initial_scores)[:min(simulations, max_candidates)]
        sizes = _round_sizes(len(slots))
        while sum(sizes) > simulations:
            slots.pop()
            sizes = _round_sizes(len(slots))

        candidates = len(slots)
        returns = {slot: [] for slot in slots} if self.record_quality else None
        initial_worlds = finalist_worlds = cutoff_checks = cutoff_reversals = 0
        finalist_wins = finalist_losses = 0
        finalist_delta = finalist_std = None

        def compare(slots: list[int], world: int) -> Iterator[tuple[tuple[int, ...], int]]:
            previous = [self.node.value_sums[slot] for slot in slots] if returns is not None else ()
            yield tuple(slots), world
            if returns is not None:
                for slot, value in zip(slots, previous, strict=True):
                    returns[slot].append(self.node.value_sums[slot] - value)

        remaining, world = simulations, 0
        for index, width in enumerate(sizes):
            minimum_later = sum(sizes[index + 1:])
            round_budget = max(width, remaining // (len(sizes) - index))
            samples = min(round_budget, remaining - minimum_later) // width
            for _ in range(samples):
                yield from compare(slots, world)
                world += 1
            if index == 0:
                initial_worlds = samples
            remaining -= width * samples
            if index == len(sizes) - 1:
                # Keep the two surviving actions on identical fresh worlds. Use
                # their raw Q gap to decide effort without amplifying root noise.
                extra = max_simulations - simulations
                first, second = slots
                while extra >= width and (
                    abs(self.node.value_sums[first] / self.node.visits[first]
                        - self.node.value_sums[second] / self.node.visits[second]) <= adaptive_margin
                ):
                    yield from compare(slots, world)
                    world += 1
                    extra -= width
            scores = self.policy_logits() + self.noise
            ranked = self._rank(slots, scores)
            survivors = (width + 1) // 2
            if returns is not None:
                # Both actions survived all earlier rounds together and were
                # evaluated in the same chronological world sequence.
                deltas = [kept - dropped for kept, dropped in zip(
                    returns[ranked[survivors - 1]], returns[ranked[survivors]], strict=True,
                )]
                midpoint = len(deltas) // 2
                if midpoint:
                    cutoff_checks += 1
                    cutoff_reversals += math.fsum(deltas[:midpoint]) * math.fsum(deltas[midpoint:]) < 0
                if width == 2:
                    finalist_worlds = len(deltas)
                    finalist_delta = math.fsum(deltas) / finalist_worlds
                    finalist_wins = sum(delta > 0 for delta in deltas)
                    finalist_losses = sum(delta < 0 for delta in deltas)
                    if finalist_worlds > 1:
                        finalist_std = math.sqrt(math.fsum(
                            (delta - finalist_delta) ** 2 for delta in deltas
                        ) / (finalist_worlds - 1))
            slots = ranked[:survivors]

        self.winner = slots[0]
        if self.record_quality:
            self.quality = GumbelQuality(
                candidates, len(self.node.actions), initial_worlds, finalist_worlds,
                finalist_delta, finalist_std, finalist_wins, finalist_losses, cutoff_checks, cutoff_reversals,
            )
        # Keep every comparison balanced. An odd final simulation can refine the
        # already chosen action's value without changing the bracket winner.
        for _ in range(remaining):
            yield (self.winner,), world
            world += 1

    def result(self) -> SearchResult:
        assert self.winner is not None
        return SearchResult(
            self.node.actions, tuple(self.node.visits), self.node.mean_value(),
            tuple(_softmax(self.target_logits()).tolist()), self.node.actions[self.winner],
            self.node.action_values(), quality=self.quality,
        )


def _backup(path: _Path, red_value: float) -> None:
    """Store every edge value in the view of the player who took that action."""
    for node, index in path:
        node.visits[index] += 1
        node.total_visits += 1
        node.value_sums[index] += red_value if node.turn == 0 else -red_value


class PUCTSearch:
    """Share tree statistics by actor information set across root-consistent worlds.

    Each wave traverses one fresh sampled world per root and batches its new leaves
    with those from the other roots. Network inputs are player-visible observations
    of hypothetical worlds. Opponent node statistics still use samples conditioned
    on the root's information, so this is a root-sampling approximation.
    """

    def __init__(
        self,
        compact_evaluator: CompactEvaluator,
        *,
        root_evaluator: CompactEvaluator | None = None,
        simulations: int = 64,
        max_simulations: int | None = None,
        adaptive_margin: float = 0.15,
        prediction_cache_size: int = 0,
        paired_diagnostics: bool = False,
        c_puct: float = 1.5,
        batch_size: int = 128,
        dirichlet_alpha: float = 0.3,
        dirichlet_fraction: float = 0.0,
        root_selection: str = "puct",
        gumbel_candidates: int = 4,
        gumbel_scale: float = 1.0,
        gumbel_c_visit: float = 50.0,
        gumbel_c_scale: float = 0.1,
        rng: Random | None = None,
    ) -> None:
        if simulations < 1 or batch_size < 1:
            raise ValueError("simulations and batch_size must be positive")
        if not math.isfinite(c_puct) or c_puct < 0:
            raise ValueError("c_puct must be finite and nonnegative")
        if not math.isfinite(dirichlet_alpha) or dirichlet_alpha <= 0 or not 0 <= dirichlet_fraction <= 1:
            raise ValueError("Dirichlet alpha must be finite and positive and its fraction in [0, 1]")
        if root_selection not in {"puct", "gumbel"}:
            raise ValueError("root_selection must be puct or gumbel")
        if max_simulations is not None and (max_simulations < simulations or (
            max_simulations > simulations and root_selection != "gumbel"
        )):
            raise ValueError("max_simulations must be at least simulations; adaptive search requires Gumbel")
        if not math.isfinite(adaptive_margin) or not 0 <= adaptive_margin <= 2:
            raise ValueError("adaptive_margin must be in [0, 2]")
        if prediction_cache_size < 0:
            raise ValueError("prediction_cache_size must be nonnegative")
        if gumbel_candidates < 1 or not all(
            math.isfinite(value) and value >= 0 for value in (gumbel_scale, gumbel_c_visit, gumbel_c_scale)
        ):
            raise ValueError("Gumbel candidates must be positive and the scaling parameters finite and nonnegative")
        self.evaluator = compact_evaluator
        self.root_evaluator = root_evaluator
        self.simulations = simulations
        self.max_simulations = simulations if max_simulations is None else max_simulations
        self.adaptive_margin = adaptive_margin
        self.prediction_cache_size = prediction_cache_size
        self.paired_diagnostics = paired_diagnostics
        self._prediction_cache: OrderedDict[_ViewKey, _Prediction] = OrderedDict()
        self.c_puct = c_puct
        self.batch_size = batch_size
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_fraction = dirichlet_fraction
        self.root_selection = root_selection
        self.gumbel_candidates = gumbel_candidates
        self.gumbel_scale = gumbel_scale
        self.gumbel_c_visit = gumbel_c_visit
        self.gumbel_c_scale = gumbel_c_scale
        self.rng = rng if rng is not None else Random(0)
        self.last_network_batches = 0
        self.last_network_rows = 0
        self.last_cache_hits = 0
        self.last_quality: tuple[GumbelQuality, ...] = ()

    def clear_prediction_cache(self) -> None:
        """Invalidate clean predictions if the evaluator's checkpoint changes."""
        self._prediction_cache.clear()

    def _predictions(
        self, observations: Sequence[Observation], *, root: bool = False
    ) -> Iterator[tuple[list[int], list[float], float, NDArray[np.float64]]]:
        if root and self.root_evaluator is not None:
            # This callback may collect one record per supplied root, including duplicates.
            evaluator = self.root_evaluator
            grouped = [(view, [index], None) for index, view in enumerate(observations)]
        else:
            evaluator = self.evaluator
            unique: dict[_ViewKey, list[int]] = {}
            for index, view in enumerate(observations):
                unique.setdefault(_ViewKey(view), []).append(index)
            grouped = []
            for key, indices in unique.items():
                cached = self._prediction_cache.get(key)
                if cached is None:
                    grouped.append((key.observation, indices, key if self.prediction_cache_size else None))
                else:
                    self._prediction_cache.move_to_end(key)
                    self.last_cache_hits += len(indices)
                    yield indices, *cached
        for start in range(0, len(grouped), self.batch_size):
            chunk = grouped[start : start + self.batch_size]
            views = [view for view, _, _ in chunk]
            self.last_network_batches += 1
            self.last_network_rows += len(views)
            logits, values = evaluator(views, policy=True)
            if (logits is None or logits.ndim != 2 or logits.shape[0] != len(views)
                    or logits.shape[1] < max(len(view.legal_actions) for view in views)
                    or values.shape != (len(views),)):
                raise ValueError("expected packed evaluator logits for every legal action and one value per view")
            for (view, indices, key), logits_row, value in zip(chunk, logits, values, strict=True):
                legal_logits = logits_row[:len(view.legal_actions)].astype(np.float64, copy=False)
                maximum = float(legal_logits.max())
                if not math.isfinite(maximum) or not -1 <= value <= 1:
                    raise ValueError("expected at least one finite legal logit and an outcome value in [-1, 1]")
                normalized_logits = legal_logits - maximum
                probabilities = np.exp(normalized_logits)
                probabilities /= probabilities.sum()
                prediction = probabilities.tolist(), float(value), normalized_logits
                if key is not None:
                    self._prediction_cache[key] = prediction
                    if len(self._prediction_cache) > self.prediction_cache_size:
                        self._prediction_cache.popitem(last=False)
                yield indices, *prediction

    def _root_prior(self, priors: list[float]) -> list[float]:
        if not self.dirichlet_fraction or len(priors) == 1:
            return priors
        samples = [self.rng.gammavariate(self.dirichlet_alpha, 1.0) for _ in priors]
        total = math.fsum(samples)
        if not total:
            # Very small concentrations converge to a randomly chosen simplex vertex.
            samples[self.rng.randrange(len(samples))] = 1.0
            total = 1.0
        fraction = self.dirichlet_fraction
        return [(1 - fraction) * prior + fraction * sample / total
                for prior, sample in zip(priors, samples, strict=True)]

    def _gumbel_noise(self, size: int) -> NDArray[np.float64]:
        if not self.gumbel_scale or size == 1:
            return np.zeros(size, dtype=np.float64)
        return np.asarray([
            -self.gumbel_scale * math.log(-math.log(max(self.rng.random(), 2.0 ** -53)))
            for _ in range(size)
        ])

    def evaluate(
        self, observations: Sequence[Observation], *, world_factories: Sequence[WorldFactory] | None = None,
        tactical_factories: Sequence[TacticalFactory] | None = None,
        budgets: Sequence[RootBudget | None] | None = None,
    ) -> list[SearchResult]:
        """Return actual search statistics for each nonterminal root.

        ``budgets`` optionally overrides the Gumbel simulation count, candidate
        count and adaptive cap per root; ``None`` keeps the configured budget.

        A root's optional factory, normally its live game's bound ``redeal`` method,
        must produce an independent, freshly resampled world using the supplied RNG.
        A tactical factory, normally ``Game.tactical_outcomes``, must certify results
        using only the public ledger and all feasible reveals in the root view.
        Network counters describe this call, including the explicit root callback
        if supplied. Cache hits count observations served from a previous batch.
        """
        self.last_network_batches = 0
        self.last_network_rows = 0
        self.last_cache_hits = 0
        self.last_quality = ()
        if any(view.viewer is not None and view.viewer != view.turn for view in observations):
            raise ValueError("search requires the side-to-move observation")
        if any(not view.legal_actions for view in observations):
            raise ValueError("search requires nonterminal root observations")
        for name, factories in (("world_factories", world_factories), ("tactical_factories", tactical_factories)):
            if factories is not None and (
                len(factories) != len(observations) or any(not callable(factory) for factory in factories)
            ):
                raise ValueError(f"{name} must supply one callable per root")
        if budgets is not None:
            if len(budgets) != len(observations):
                raise ValueError("budgets must supply one entry per root")
            if self.root_selection != "gumbel" and any(budget is not None for budget in budgets):
                raise ValueError("per-root budgets require Gumbel root selection")
            if any(budget is not None and not 1 <= budget.candidates <= budget.simulations <= budget.max_simulations
                   for budget in budgets):
                raise ValueError("a root budget needs 1 <= candidates <= simulations <= max simulations")
        if not observations:
            return []

        shortcuts: dict[int, tuple[int, int | None]] = {}
        if tactical_factories is not None:
            for index, (view, probe) in enumerate(zip(observations, tactical_factories, strict=True)):
                shortcut = self._tactical_shortcut(view, probe)
                if shortcut is not None:
                    shortcuts[index] = shortcut
        active = [index for index in range(len(observations)) if index not in shortcuts]
        prediction_rows = list(range(len(observations))) if self.root_evaluator is not None else [
            index for index in range(len(observations)) if index not in shortcuts or shortcuts[index][1] is None
        ]
        predictions: dict[int, _Prediction] = {}
        for indices, probabilities, value, logits in self._predictions(
            [observations[index] for index in prediction_rows], root=True
        ):
            predictions.update(dict.fromkeys((prediction_rows[index] for index in indices),
                                             (probabilities, value, logits)))
        results = {
            index: self._tactical_result(observations[index], slot, outcome,
                                         predictions[index][1] if outcome is None else float(outcome))
            for index, (slot, outcome) in shortcuts.items()
        }
        if active:
            searched = self._evaluate_active(
                [observations[index] for index in active], [predictions[index] for index in active],
                None if world_factories is None else [world_factories[index] for index in active],
                None if budgets is None else [budgets[index] for index in active],
            )
            results.update(zip(active, searched, strict=True))
        ordered = [results[index] for index in range(len(observations))]
        if self.paired_diagnostics:
            self.last_quality = tuple(result.quality for result in ordered if result.quality is not None)
        return ordered

    @staticmethod
    def _tactical_shortcut(view: Observation, probe: TacticalFactory) -> tuple[int, int | None] | None:
        owner = getattr(probe, "__self__", None)
        if isinstance(owner, Game) and not _matching_observations(view, owner.observe()):
            raise ValueError("tactical factory belongs to a different root observation")
        outcomes = probe()
        if len(outcomes) != len(view.legal_actions) or any(
            outcome is not None and (type(outcome) is not int or outcome not in (-1, 0, 1))
            for outcome in outcomes
        ):
            raise ValueError("tactical factory must return an aligned certified outcome or None per legal action")
        if 1 in outcomes:
            return outcomes.index(1), 1
        if len(outcomes) == 1:
            return 0, outcomes[0]
        if all(outcome is not None for outcome in outcomes):
            outcome, reverse_slot = max((outcome, -index) for index, outcome in enumerate(outcomes)
                                        if outcome is not None)
            return -reverse_slot, outcome
        return None

    @staticmethod
    def _tactical_result(view: Observation, slot: int, outcome: int | None, value: float) -> SearchResult:
        size = len(view.legal_actions)
        policy = tuple(float(index == slot) for index in range(size))
        return SearchResult(view.legal_actions, (0,) * size, value, policy, view.legal_actions[slot],
                            (None,) * size, outcome)

    def _evaluate_active(
        self, observations: Sequence[Observation], predictions: Sequence[_Prediction],
        world_factories: Sequence[WorldFactory] | None, budgets: Sequence[RootBudget | None] | None = None,
    ) -> list[SearchResult]:
        roots: list[_Node] = []
        halving: list[_RootHalving] = []
        for view, (prior, value, logits) in zip(observations, predictions, strict=True):
            if self.root_selection == "gumbel":
                root = _Node(view.turn, view.legal_actions, prior)
                halving.append(_RootHalving(root, logits, self._gumbel_noise(len(prior)), value,
                                            self.gumbel_c_visit, self.gumbel_c_scale, self.paired_diagnostics))
            else:
                root = _Node(view.turn, view.legal_actions, self._root_prior(prior))
            roots.append(root)
        trees: list[_Tree] = [{} for _ in roots]

        with ExitStack() as stack:
            if world_factories is None:
                bases = [stack.enter_context(Game.from_observation(view, self.rng)) for view in observations]
            else:
                bases = [self._factory_world(view, factory, stack)
                         for view, factory in zip(observations, world_factories, strict=True)]
            if halving:
                self._run_halving(halving, trees, bases, stack, budgets)
                return [plan.result() for plan in halving]
            for simulation in range(self.simulations):
                pending: list[_Leaf] = []
                for root, tree, base in zip(roots, trees, bases, strict=True):
                    sampled = base.redeal(self.rng) if simulation else base.fork()
                    with sampled as game:
                        self._traverse(root, tree, game, pending)
                self._expand(pending)

        return [SearchResult(root.actions, tuple(root.visits), root.mean_value(), action_q=root.action_values())
                for root in roots]

    def _run_halving(
        self, halving: list[_RootHalving], trees: list[_Tree], bases: list[Game], stack: ExitStack,
        budgets: Sequence[RootBudget | None] | None = None,
    ) -> None:
        default = RootBudget(self.simulations, self.gumbel_candidates, self.max_simulations)
        schedules = []
        for index, plan in enumerate(halving):
            budget = default if budgets is None or budgets[index] is None else budgets[index]
            schedules.append(plan.schedule(budget.simulations, budget.candidates, budget.max_simulations,
                                           self.adaptive_margin))
        # Keep at most one extra sampled layout per root. Every action in its
        # comparison block forks that same layout, without sharing game mutations.
        world_contexts = [stack.enter_context(ExitStack()) for _ in bases]
        world_ids = [0] * len(bases)
        worlds = list(bases)
        active = list(range(len(halving)))
        slots_by_root: list[tuple[int, ...]] = [()] * len(bases)
        offsets = [0] * len(bases)
        while active:
            continuing = []
            for index in active:
                if offsets[index] == len(slots_by_root[index]):
                    item = next(schedules[index], None)
                    if item is None:
                        world_contexts[index].close()
                        continue
                    slots_by_root[index], world_id = item
                    offsets[index] = 0
                    if world_id != world_ids[index]:
                        context = world_contexts[index]
                        context.close()
                        worlds[index] = context.enter_context(bases[index].redeal(self.rng))
                        world_ids[index] = world_id
                continuing.append(index)
            active = continuing
            if not active:
                break

            # Distinct root slots lead to disjoint trees because the complete
            # history includes the first move. Accumulate their leaves together,
            # but stop before any root can rerank or draw another layout.
            pending: list[_Leaf] = []
            waves = min(len(slots_by_root[index]) - offsets[index] for index in active)
            for _ in range(waves):
                for index in active:
                    slot = slots_by_root[index][offsets[index]]
                    offsets[index] += 1
                    with worlds[index].fork() as game:
                        self._traverse(halving[index].node, trees[index], game, pending, root_slot=slot)
                # Retain a second batch's worth so a short overflow from one
                # wave can fill out with the next, without increasing GPU batch size.
                if len(pending) >= 2 * self.batch_size:
                    break
            self._expand(pending)

    def _expand(self, pending: list[_Leaf]) -> None:
        views = [key.observation for _, _, key in pending]
        for indices, probabilities, value, _ in self._predictions(views):
            for index in indices:
                tree, path, key = pending[index]
                leaf = key.observation
                tree[key] = _Node(leaf.turn, leaf.legal_actions, probabilities)
                _backup(path, value if leaf.turn == 0 else -value)

    def _factory_world(self, view: Observation, factory: WorldFactory, stack: ExitStack) -> Game:
        sampled = factory(self.rng)
        if not isinstance(sampled, Game) or sampled is getattr(factory, "__self__", None):
            raise ValueError("world factory must return a separate resampled Game")
        game = stack.enter_context(sampled)
        if game.outcome is not None:
            raise ValueError("world factory returned a terminal game")
        if not _matching_observations(view, game.observe()):
            raise ValueError("world factory returned a different root observation")
        return game

    def _traverse(
        self, node: _Node, tree: _Tree, game: Game, pending: list[_Leaf], *, root_slot: int | None = None,
    ) -> None:
        path: _Path = []
        index = node.select(self.c_puct) if root_slot is None else root_slot
        while True:
            path.append((node, index))
            game.step(node.actions[index])
            outcome = game.outcome
            if outcome is not None:
                _backup(path, outcome)
                return

            key = _ViewKey(game.observe())
            child = tree.get(key)
            if child is None:
                pending.append((tree, path, key))
                return
            node = child
            index = node.select(self.c_puct)
