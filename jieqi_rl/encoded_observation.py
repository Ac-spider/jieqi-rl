"""NumPy observation layout shared by neural inference and the native search wrapper."""

from dataclasses import dataclass

import numpy as np

SQUARES = 90
ACTIONS = SQUARES * SQUARES
HISTORY_LENGTH = 64
GLOBAL_FEATURES = 20


@dataclass(frozen=True, slots=True)
class EncodedObservation:
    """One position in compact mover-relative arrays, encoded once and reused by every PPO epoch."""

    board: np.ndarray  # (90,) uint8 embedding IDs
    global_features: np.ndarray  # (GLOBAL_FEATURES,) float32
    history: np.ndarray  # (events <= HISTORY_LENGTH, EVENT_BYTES) uint8, oldest first
    black_to_move: bool
    legal_actions: np.ndarray  # (moves,) int16 absolute action IDs
