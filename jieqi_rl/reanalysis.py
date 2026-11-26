"""Bounded deeper searches of difficult learner positions from completed self-play."""

from dataclasses import asdict, dataclass
from heapq import heappush, heapreplace
import json
import math
import os
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

from .game import Color, Kind, Observation, ObservedMove, PoolKnowledge
from .model import encode_observation
from .ppo import Decision, SearchTarget
from .rollout_batch import action_q_target_from_search


@dataclass(slots=True)
class _Position:
    view: Observation
    priority: float
    decision: Decision | None = None
    rollout_visits: int = 0


@dataclass(frozen=True, slots=True)
class ReanalysisResult:
    replaced: int
    historical: tuple[Decision, ...]


def _check_view(view):
    if view.turn not in (0, 1) or view.viewer != view.turn or len(view.legal_actions) < 2:
        raise ValueError("Reanalysis requires a nonterminal mover view with at least two legal actions")
    viewer = (Color.RED, Color.BLACK)[view.viewer]
    if any(event.captured_was_hidden and event.actor != viewer and event.captured_identity is not None
           for event in view.history):
        raise ValueError("Reanalysis observation contains another player's private capture identity")


def _encode(view):
    return {name: getattr(view, name) for name in (
        "turn", "board", "no_capture_plies", "legal_actions", "in_check", "position_occurrences", "viewer",
    )} | {"history": [asdict(move) for move in view.history], "pools": [asdict(pool) for pool in view.pools]}


def _decode(data):
    if set(data) != {"turn", "board", "no_capture_plies", "legal_actions", "in_check", "position_occurrences",
                     "viewer", "history", "pools"}:
        raise ValueError("Invalid reanalysis observation fields")
    fields = dict(data)
    fields["legal_actions"] = tuple(fields["legal_actions"])
    fields["history"] = tuple(ObservedMove(
        **(move | {"actor": Color(move["actor"]),
                   "revealed_mover": Kind(move["revealed_mover"]) if move["revealed_mover"] else None,
                   "captured_identity": Kind(move["captured_identity"]) if move["captured_identity"] else None}),
    ) for move in fields["history"])
    fields["pools"] = tuple(PoolKnowledge(**(pool | {"color": Color(pool["color"]),
                                                    "candidates": tuple(pool["candidates"])}))
                            for pool in fields["pools"])
    view = Observation(**fields)
    _check_view(view)
    return view


def _target(view, root):
    visits = root.visits
    if tuple(root.actions) != view.legal_actions or len(visits) != len(view.legal_actions):
        raise ValueError("Reanalysis search actions differ from the recorded legal order")
    total = sum(visits)
    if total <= 0 or any(count < 0 for count in visits) or not -1 <= root.value <= 1:
        raise ValueError("Invalid reanalysis visit counts or value")
    if root.policy is not None:
        if len(root.policy) != len(visits) or root.selected_action not in view.legal_actions:
            raise ValueError("Reanalysis improved policy must describe all legal actions")
        return SearchTarget(tuple(range(len(visits))), tuple(root.policy), 1.0), root.selected_action
    slots = tuple(index for index, visits in enumerate(visits) if visits)
    return (SearchTarget(slots, tuple(visits[index] / total for index in slots), 1.0),
            view.legal_actions[visits.index(max(visits))])


class ReanalysisPool:
    """Keep a bounded local priority sample and replay the old mover views safely.

    Use one pool per rank and collection round. Pass ``checkpoint`` as the
    learner iteration before collection and call ``save`` only after committing
    the next checkpoint. Historical decisions have no terminal outcome label.
    """

    def __init__(self, limit: int, *, seed: int, checkpoint: int, path: Path | None = None, provenance: str = ""):
        if type(limit) is not int or limit < 1 or type(checkpoint) is not int or checkpoint < 0:
            raise ValueError("Reanalysis needs a positive cap and nonnegative checkpoint iteration")
        if path is not None and not provenance:
            raise ValueError("A durable reanalysis pool requires run/rank/model provenance")
        self.limit, self.checkpoint, self.path, self.provenance = limit, checkpoint, path, provenance
        self.rng = Random(seed)
        self._seen = 0
        self._current = []
        self._historical = []
        if path is not None and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            generation = data.get("checkpoint")
            if (data.get("schema") != 1 or data.get("provenance") != provenance
                    or type(generation) is not int or not 0 <= generation <= checkpoint):
                raise ValueError("Reanalysis pond is incompatible with the authoritative checkpoint")
            for row in data["positions"][:limit]:
                priority = row["priority"]
                if not math.isfinite(priority) or priority <= 0:
                    raise ValueError("Invalid reanalysis priority")
                self._historical.append(_Position(_decode(row["view"]), priority))

    def consider(self, observation: Observation, decision: Decision, visits: tuple[int, ...]) -> None:
        # Call only on learner decisions from own self-play; the actual deal is
        # neither required nor retained. The normalized gap is comparable across budgets.
        if len(observation.legal_actions) < 2:
            return
        budget = sum(visits)
        if len(visits) != len(observation.legal_actions) or min(visits) < 0 or budget <= 0:
            raise ValueError("Reanalysis requires aligned positive-budget visits")
        first, second = sorted(visits, reverse=True)[:2]
        close = 1 - (first - second) / budget
        disagreement = decision.action != observation.legal_actions[visits.index(first)]
        tactical = observation.in_check or any(observation.board[action % 90] != "."
                                              for action in (decision.action, observation.legal_actions[visits.index(first)]))
        priority = 0.25 + close + 0.5 * disagreement + 0.25 * tactical
        # Exponential-race reservoir sampling, O(log cap) with no per-game retention.
        key = math.log(max(self.rng.random(), 2.0 ** -53)) / priority
        self._seen += 1
        if len(self._current) == self.limit and key <= self._current[0][0]:
            return
        _check_view(observation)
        if tuple(decision.encoded.legal_actions) != observation.legal_actions or decision.action not in observation.legal_actions:
            raise ValueError("Reanalysis decision does not match the observation's legal actions")
        position = (key, self._seen, _Position(observation, priority, decision, budget))
        if len(self._current) < self.limit:
            heappush(self._current, position)
        else:
            heapreplace(self._current, position)

    def reanalyze(self, search, *, include_historical: bool = True, track_action_q: bool = False) -> ReanalysisResult:
        current = [position for _, _, position in sorted(self._current, reverse=True)]
        historical = []
        if include_historical and self._historical:
            current_views = {position.view for position in current}
            eligible = [position for position in self._historical if position.view not in current_views]
            cap = self.limit if not current else self.limit // 2
            historical = self.rng.sample(eligible, min(cap, len(eligible)))
        positions = current[:self.limit - len(historical)] + historical
        if positions and hasattr(search, "simulations") and search.simulations <= max(
            position.rollout_visits for position in positions
        ):
            raise ValueError("Reanalysis simulation budget must exceed the original rollout visits")
        roots = search.evaluate([position.view for position in positions]) if positions else []
        labels = [_target(position.view, root) for position, root in zip(positions, roots, strict=True)]
        action_q_labels = [
            action_q_target_from_search(root.visits, root.action_q)
            if position.decision is not None and (track_action_q or position.decision.action_q_target is not None)
            else None
            for position, root in zip(positions, roots, strict=True)
        ]
        old_decisions = []
        replaced = 0
        for position, root, (target, action), action_q in zip(positions, roots, labels, action_q_labels, strict=True):
            if position.decision is None:
                old_decisions.append(Decision(encode_observation(position.view), action, 0.0, root.value,
                                              search_target=target))
            else:
                position.decision.search_target = target
                position.decision.value = root.value
                position.decision.action_q_target = action_q
                replaced += 1
        return ReanalysisResult(replaced, tuple(old_decisions))

    def save(self, committed_checkpoint: int) -> None:
        if self.path is None:
            return
        if committed_checkpoint != self.checkpoint + 1:
            raise ValueError("Reanalysis pond must follow the newly committed checkpoint")
        # Reserve a small part of the pond for older hard positions without
        # letting permanently difficult old positions displace all new ones.
        current = [position for _, _, position in sorted(self._current, reverse=True)]
        keep_old = min(len(self._historical), self.limit // 4)
        positions = []
        seen = set()
        for position in current[:self.limit - keep_old] + self._historical + current[self.limit - keep_old:]:
            if position.view not in seen:
                positions.append(position)
                seen.add(position.view)
            if len(positions) == self.limit:
                break
        self.path.parent.mkdir(parents=True, exist_ok=True)
        staged = None
        try:
            with NamedTemporaryFile(dir=self.path.parent, mode="w", encoding="utf-8", delete=False) as stream:
                staged = Path(stream.name)
                json.dump({"schema": 1, "provenance": self.provenance, "checkpoint": committed_checkpoint,
                           "positions": [{"view": _encode(position.view), "priority": position.priority}
                                         for position in positions]}, stream, separators=(",", ":"))
                stream.flush()
                os.fsync(stream.fileno())
            staged.replace(self.path)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
