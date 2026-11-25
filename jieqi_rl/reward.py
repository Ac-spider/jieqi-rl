"""What a game is worth to the learner: outcome targets, graded draws and material shaping.

A game ends won, drawn or lost, and more than half of all games between weak
players are drawn by the no-capture clock. Two material signals keep those games
informative. Both are meant for early training and are annealed to zero.

**Graded draws.** AlphaZero trains on win, draw and loss alone because its search
supplies the policy targets. Its successor KataGo also lets the margin count, so
that equal outcomes are not all the same. Here a drawn game is scored by the true
material left on the board: with margin weight ``k`` and a lead of ``s`` (a full
``DECISIVE_LEAD`` counts as one), the value head assigns ``k * |s|`` to a win
or loss according to the sign of the lead and ``1 - k * |s|`` to a draw. Real
wins and losses are untouched. With ``k < 1`` and draw utility strictly between
-1 and +1, graded draws also stay strictly between -1 and +1. The targets
mirror each other, yielding zero-sum utility when the draw utility is zero.
Grading changes what the learner plays for.

**Potential shaping.** With potential P(o) of the mover's own observation, the
reward between two consecutive decisions of one player is
``weight * (P(next) - P(now))`` and the last decision also receives the terminal
utility, with zero terminal potential. A player's full return is then
``utility - weight * P(first observation)``. The first observation precedes
that player's actions, so this offset preserves the expected full-return
objective. The implementation equivalently adds ``weight * P`` to the value
baseline used by GAE. At lambda one the advantage is the terminal utility
minus this baseline. At lower lambda the estimator gives weight to intermediate
potential changes and can bias the policy update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .game import Observation

# Conventional exchange values with a soldier as the unit, in pool order R N B A C P.
POOL_VALUES = (9.0, 4.0, 2.0, 2.0, 4.5, 1.0)
_RED = tuple(zip("RNBACP", POOL_VALUES))
_BLACK = tuple(zip("rnbacp", POOL_VALUES))
# Two of each piece and five soldiers: the most one side can ever be ahead.
FULL_MATERIAL = 2 * sum(POOL_VALUES[:5]) + 5 * POOL_VALUES[5]
# A drawn game with this lead, about a chariot and a soldier, is graded as a full win.
DECISIVE_LEAD = 10.0

Target = tuple[float, float, float]  # Win, draw and loss shares for the value head.


@dataclass(frozen=True)
class RewardConfig:
    """Scalar worth of each outcome and the current weights of both material signals."""

    draw: float = 0.0
    shaping: float = 0.0
    draw_margin: float = 0.0

    def __post_init__(self) -> None:
        if not -1 <= self.draw <= 1:
            raise ValueError("A draw must be worth between a loss (-1) and a win (+1)")
        if self.shaping < 0:
            raise ValueError("The shaping weight cannot be negative")
        if not 0 <= self.draw_margin <= 1:
            raise ValueError("The draw margin weight must lie in [0, 1]")

    def target(self, result: int, lead: float = 0.0) -> Target:
        """Value target for a +1/0/-1 result, given this player's final material lead in soldiers."""
        if result:
            return (1.0, 0.0, 0.0) if result > 0 else (0.0, 0.0, 1.0)
        share = self.draw_margin * max(-1.0, min(1.0, lead / DECISIVE_LEAD))
        return (max(share, 0.0), 1 - abs(share), max(-share, 0.0))

    def utility(self, target: Target) -> float:
        """Scalar worth of a finished game, on the scale the value estimate uses."""
        win, draw, loss = target
        return win - loss + self.draw * draw


def annealed(initial: float, iteration: int, horizon: int) -> float:
    """Linear decay from ``initial`` at iteration one to zero after ``horizon`` iterations.

    A horizon of zero keeps the weight constant.
    """
    if horizon <= 0:
        return initial
    return initial * max(0.0, 1 - (iteration - 1) / horizon)


def true_material_lead(truth: str) -> float:
    """Red's material lead in soldiers on a fully revealed board (see Game.truth)."""
    return sum(truth.count(piece) * value for piece, value in _RED) - sum(
        truth.count(piece) * value for piece, value in _BLACK
    )


def _side_material(board: str, pool, visible: tuple[tuple[str, float], ...]) -> float:
    material = sum(board.count(piece) * value for piece, value in visible)
    unknown = sum(pool.candidates)
    if unknown and pool.live_hidden_count:
        # Every identity this viewer has not seen is equally likely to be any live dark piece.
        expected = sum(count * value for count, value in zip(pool.candidates, POOL_VALUES)) / unknown
        material += pool.live_hidden_count * expected
    return material


def material_potential(observation: Observation) -> float:
    """Expected material lead of the side to move, in [-1, 1], from its own observation.

    Bright pieces count at face value. Each dark piece counts as the mean of the
    identities this viewer has not yet seen for that color.
    """
    red = _side_material(observation.board, observation.pools[0], _RED)
    black = _side_material(observation.board, observation.pools[1], _BLACK)
    lead = black - red if observation.turn else red - black
    return lead / FULL_MATERIAL
