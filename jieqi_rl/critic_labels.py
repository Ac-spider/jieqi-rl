"""Future labels derived from the public positions in a completed game."""

from dataclasses import dataclass, field
from math import isfinite

from .reward import FULL_MATERIAL, POOL_VALUES, true_material_lead

TACTICAL_WIDTH = 3
MATERIAL_HORIZONS = (5, 10)
MATERIAL_SCALE = 10.0
MATERIAL_LOSS = 3.0
_DARK_VALUE = FULL_MATERIAL / 15
_VALUABLE_CAPTURES = tuple(
    frozenset(piece for piece, value in zip(codes, POOL_VALUES, strict=True) if value >= MATERIAL_LOSS)
    for codes in ("RNBACP", "rnbacp")
)


def visible_material(board: str) -> float:
    """Public red material lead in soldiers, with one fixed value for each dark piece."""
    return true_material_lead(board) + _DARK_VALUE * (board.count("X") - board.count("x"))


@dataclass(frozen=True, slots=True)
class CriticAuxTarget:
    """Tactical events and signed material changes in the root mover's perspective."""

    tactical: tuple[float | None, float | None, float | None]
    material: tuple[float | None, float | None]

    def __post_init__(self) -> None:
        if len(self.tactical) != TACTICAL_WIDTH or any(
            item is not None and item not in (0, 1) for item in self.tactical
        ):
            raise ValueError("critic tactical targets must be binary or missing")
        if len(self.material) != len(MATERIAL_HORIZONS) or any(
            item is not None and not -1 <= item <= 1 for item in self.material
        ):
            raise ValueError("critic material targets must lie in [-1, 1] or be missing")


@dataclass(slots=True)
class CriticTrace:
    """One public material observation per absolute ply, including the final board."""

    _positions: list[tuple[float, str]] = field(default_factory=list, init=False, repr=False)

    def record(self, red_material: float, *, captured: str = ".") -> None:
        """Record the pre-move position and the captured public token, if any."""
        if not isfinite(red_material):
            raise ValueError("visible material must be finite")
        if len(captured) != 1 or captured not in ".XxKkRNBACPrnbacp":
            raise ValueError("captured piece must be a public board token")
        self._positions.append((red_material, captured))

    def targets(self, ply: int, turn: int, outcome: int) -> CriticAuxTarget:
        end = len(self._positions) - 1
        if not 0 <= ply < end or turn not in (0, 1) or outcome not in (-1, 0, 1):
            raise ValueError("critic targets require a played position from a completed rules trajectory")
        sign = 1 if turn == 0 else -1
        remaining = end - ply
        baseline = self._positions[ply][0]

        def delta(horizon: int) -> float:
            return sign * (self._positions[ply + horizon][0] - baseline)

        # The completed game answers whether a loss occurred within the next five
        # plies even if play ended sooner. An absent reply or exact horizon is masked.
        capture_end = min(ply + MATERIAL_HORIZONS[0], end)
        captures = _VALUABLE_CAPTURES[turn]
        return CriticAuxTarget(
            (float(remaining == 1 and sign * outcome == 1),
             float(remaining == 2 and sign * outcome == -1) if remaining >= 2 else None,
             float(any(self._positions[index][1] in captures for index in range(ply, capture_end)))),
            tuple(max(-1.0, min(1.0, delta(horizon) / MATERIAL_SCALE)) if horizon <= remaining else None
                  for horizon in MATERIAL_HORIZONS),
        )
