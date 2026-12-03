"""Admission and telemetry for the self-play CUDA graph cache."""

from collections import Counter, deque
from collections.abc import Collection
from dataclasses import asdict, dataclass
import json

import torch


class GraphAdmission:
    """Prefer shapes that recur in the most recent dispatches."""

    def __init__(self, capacity: int, window: int = 64):
        self.capacity = capacity
        self.window = window
        self.recent: deque[tuple[int, int]] = deque()
        self.frequency: Counter[tuple[int, int]] = Counter()

    def clear(self) -> None:
        self.recent.clear()
        self.frequency.clear()

    def record(self, shape: tuple[int, int]) -> None:
        if len(self.recent) == self.window:
            expired = self.recent.popleft()
            self.frequency[expired] -= 1
            if not self.frequency[expired]:
                del self.frequency[expired]
        self.recent.append(shape)
        self.frequency[shape] += 1

    def admit(
        self, shape: tuple[int, int], cached: Collection[tuple[int, int]],
    ) -> tuple[bool, tuple[int, int] | None]:
        # The first two submissions warm up the kernels for these padded inputs.
        visits = self.frequency[shape]
        if visits < 3:
            return False, None
        if len(cached) < self.capacity:
            return True, None
        # Captures are ordered by use. Equal frequencies prefer the oldest victim.
        victim = min(cached, key=self.frequency.__getitem__)
        if visits <= self.frequency[victim]:
            return False, None
        return True, victim


@dataclass(slots=True)
class GraphStats:
    graph_hits: int = 0
    graph_misses: int = 0
    graph_captures: int = 0
    graph_evictions: int = 0
    graph_capture_ms: float = 0.0
    graph_input_rows: int = 0
    graph_padding_rows: int = 0
    graph_checkpoints: int = 0

    def emit(self, device: torch.device, cache_size: int) -> None:
        print(json.dumps(dict(
            event="graph_stats", batches=self.graph_hits + self.graph_misses,
            graph_cache_entries=cache_size,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            **asdict(self),
        )), flush=True)
