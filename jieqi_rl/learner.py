"""AlphaZero-style learner over recent self-play shards, anchored by jqe distillation data.

Every optimizer step trains on one batch per rank built from two streams:
- self-play (``selfplay`` shards): the search's improved policy on full and optionally fast searches, and a value target
  mixing the game result with the root search value;
- jqe (``jqe_data`` shards): jqe's move and its blended score/result target, exactly as in distillation.

Self-play shards are sampled uniformly from the newest ``--window-shards`` files, so the window slides as the
workers write. A throttle keeps the learner from reusing each generated self-play position more than
``--reuse`` times on average, and rank 0 publishes ``last.pt`` (weights and config) every ``--publish-every``
steps for the workers to reload.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from . import distill
from .fast_search import POLICY_TARGET_VERSION
from .model import ACTIONS, SQUARES, ModelConfig, PolicyValueNet, load_policy_state

SELFPLAY_FORMAT = "selfplay-1"
_SELFPLAY_PER_POSITION = ("board", "global_features", "black_to_move", "result", "full", "root_value", "selected",
                          "ply", "capped", "opponent_action", "plies_left", "checkpoint_step", "target_version",
                          "searched", "seed")
# Keys only self-play batches carry; merge() fills them for jqe rows.
_SELFPLAY_ONLY = ("checkpoint_step", "target_version", "searched_action")


@dataclass(frozen=True)
class ValueTargets:
    mode: str = "mix"
    result_weight: float = 0.75
    n_step: int = 8
    trace_lambda: float = 0.8
    full_only: bool = False
    draw_fractions: np.ndarray | None = None
    # "mean": the search's visit-weighted mean root Q, low because sequential halving spends early visits on
    # weak candidates; "improved": the improved policy's expected Q over visited actions.
    root_value: str = "mean"
    # Lambda only: at a move that flips or captures a dark piece, replace the realised reveal by its search
    # expectation, so every earlier target loses that reveal's luck (an AIVAT-style control variate).
    luck_correction: bool = False

    def __post_init__(self):
        if self.mode not in ("mix", "n-step", "lambda"):
            raise ValueError("unknown self-play value target mode")
        if self.root_value not in ("mean", "improved"):
            raise ValueError("root value must be 'mean' or 'improved'")
        if self.luck_correction and self.mode != "lambda":
            raise ValueError("luck correction needs lambda targets")
        if not 0 <= self.result_weight <= 1 or not 0 <= self.trace_lambda <= 1 or self.n_step < 1:
            raise ValueError("result weight and lambda must be in [0, 1], and n-step must be positive")
        if self.draw_fractions is not None:
            fractions = np.asarray(self.draw_fractions, dtype=np.float32)
            if fractions.shape != (2, 3) or not ((0 <= fractions) & (fractions <= 1)).all():
                raise ValueError("draw fractions must be a 2x3 matrix of values in [0, 1]")
            object.__setattr__(self, "draw_fractions", fractions)


def value_phase(ply: np.ndarray) -> np.ndarray:
    return np.searchsorted((40, 120), ply, side="right")


def searched_wdl(root_value, full, ply, draw_fractions=None) -> np.ndarray:
    """Allocate a fraction of the feasible draw mass while preserving W-L."""
    value = np.clip(np.asarray(root_value, np.float32), -1, 1)
    if draw_fractions is None:
        return np.stack(((1 + value) / 2, np.zeros_like(value), (1 - value) / 2), axis=1)
    slack = 1 - np.abs(value)
    draw = np.asarray(draw_fractions, np.float32)[np.asarray(full, dtype=np.intp), value_phase(ply)] * slack
    remainder = (slack - draw) / 2
    return np.stack((np.maximum(value, 0) + remainder, draw, np.maximum(-value, 0) + remainder), axis=1)


def _terminal_wdl(result: np.ndarray) -> np.ndarray:
    return np.eye(3, dtype=np.float32)[1 - result.astype(np.intp)]


def improved_root_value(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Per row: sum of pi'(a) Q(a) over visited root actions, renormalised over them.

    Rows without a visited action carrying policy mass, and proven rows (|value| == 1), keep the stored value.
    """
    root = arrays["root_value"].astype(np.float32)
    if "action_q" not in arrays or not len(root):
        return root
    q = arrays["action_q"].astype(np.float32)
    visited = np.isfinite(q) & (arrays["visits"] > 0)
    weight = np.where(visited, arrays["policy"].astype(np.float32), 0)
    starts = arrays["legal_offsets"][:-1]
    mass = np.add.reduceat(weight, starts)
    total = np.add.reduceat(weight * np.where(visited, q, 0), starts)
    usable = (mass > 1e-6) & (np.abs(root) < 1)
    return np.where(usable, total / np.maximum(mass, 1e-6), root).astype(np.float32)


def selected_q(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Per row: the root Q of the played move from the mover's view, NaN when it was not visited or not stored."""
    rows = len(arrays["root_value"])
    if "action_q" not in arrays:
        return np.full(rows, np.nan, np.float32)
    starts, ends = arrays["legal_offsets"][:-1], arrays["legal_offsets"][1:]
    owner = np.repeat(np.arange(rows), ends - starts)
    hit = arrays["legal"] == arrays["selected"][owner]
    q = np.where(arrays["visits"] > 0, arrays["action_q"].astype(np.float32), np.nan)
    out = np.full(rows, np.nan, np.float32)
    out[owner[hit]] = q[hit]
    return out


_FLIPPED = np.array([(9 - square // 9) * 9 + square % 9 for square in range(90)], dtype=np.intp)
_FIRST_DARK_CODE = 15  # model._board_codes: dark pieces take embedding IDs 15..26


def chance_moves(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Per row: the played move flips a dark piece or captures one (a reveal the mover could not choose)."""
    selected = arrays["selected"].astype(np.intp)
    black = arrays["black_to_move"]
    origin, destination = selected // 90, selected % 90
    origin = np.where(black, _FLIPPED[origin], origin)  # boards are stored in mover-relative squares
    destination = np.where(black, _FLIPPED[destination], destination)
    rows = np.arange(len(selected))
    board = arrays["board"]
    return (board[rows, origin] >= _FIRST_DARK_CODE) | (board[rows, destination] >= _FIRST_DARK_CODE)


def _shift_value(wdl: np.ndarray, delta) -> np.ndarray:
    """Move W - L by delta, keeping the draw mass where it stays feasible."""
    value = np.clip(wdl[..., 0] - wdl[..., 2] + delta, -1, 1)
    draw = np.minimum(wdl[..., 1], 1 - np.abs(value))
    return np.stack(((1 - draw + value) / 2, draw, (1 - draw - value) / 2), axis=-1)


def _mix_value(outcome, searched, capped, result_weight):
    weight = np.where(capped, 0.0, result_weight).astype(np.float32)[:, None]
    return weight * outcome + (1 - weight) * searched


def build_selfplay_value_targets(arrays: dict[str, np.ndarray], config: ValueTargets) -> np.ndarray:
    """Build whole-game returns before replay shuffling or concatenating shard-local game IDs."""
    full, ply, black = arrays["full"], arrays["ply"].astype(np.int32), arrays["black_to_move"]
    root = improved_root_value(arrays) if config.root_value == "improved" else arrays["root_value"]
    searched = searched_wdl(root, full, ply, config.draw_fractions)
    outcome, capped = _terminal_wdl(arrays["result"]), arrays["capped"]
    if config.mode == "mix":
        return _mix_value(outcome, searched, capped, config.result_weight)

    # Work in a fixed Red perspective within each game, then orient the targets back to the mover.
    red_search = np.where(black[:, None], searched[:, ::-1], searched)
    endpoint = np.where(capped[:, None], searched, outcome)
    red_endpoint = np.where(black[:, None], endpoint[:, ::-1], endpoint)
    order = np.lexsort((ply, arrays["game"]))
    boundary = np.flatnonzero(np.diff(arrays["game"][order])) + 1
    future = np.empty_like(searched)
    if config.luck_correction:
        # Red-view luck of a chance move t: the next root's value minus the searched expectation of the move.
        q = selected_q(arrays)
        red_q = np.where(black, -q, q)
        red_root = np.where(black, -root, root).astype(np.float32)
        chance = chance_moves(arrays) & np.isfinite(red_q)
        red_outcome = np.where(black[:, None], outcome[:, ::-1], outcome)
    # Any longer horizon already reaches the endpoint. Bound it before adding to the stored plies.
    distance = min(config.n_step, int(ply.max(initial=0)) + 1) if config.mode == "n-step" else 1
    for rows in np.split(order, boundary):
        if not len(rows):
            continue
        end = red_endpoint[rows[-1]]
        eligible = rows[full[rows]] if config.full_only else rows
        returns = red_search[eligible]
        if config.mode == "lambda":
            # luck_in[i]: the luck of the move that led into eligible row i (only between consecutive plies).
            luck_in = np.zeros(len(eligible), np.float32)
            if config.luck_correction:
                before, after = eligible[:-1], eligible[1:]
                valid = (ply[after] == ply[before] + 1) & chance[before]
                luck_in[1:] = np.where(valid, red_root[after] - np.where(valid, red_q[before], 0), 0)
                # The result term loses every reveal's luck after the row.
                after_row = luck_in.sum() - np.cumsum(luck_in)
                red_outcome[eligible] = _shift_value(red_outcome[eligible], -after_row)
            # Lambda counts eligible future roots. The endpoint receives any remaining trace mass.
            following = end
            for index in range(len(returns) - 1, -1, -1):
                following = (1 - config.trace_lambda) * returns[index] + config.trace_lambda * following
                if luck_in[index]:
                    following = _shift_value(following, -luck_in[index])
                returns[index] = following
        # With sparse full roots, take the first eligible root at or past the horizon.
        next_root = np.searchsorted(ply[eligible], ply[rows] + distance)
        future[rows] = np.concatenate((returns, end[None, :]))[next_root]
    future = np.where(black[:, None], future[:, ::-1], future)
    if config.luck_correction:
        outcome = np.where(black[:, None], red_outcome[:, ::-1], red_outcome)
    return _mix_value(outcome, future, capped, config.result_weight)


def auxiliary_targets(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-position auxiliary targets from the complete game records in a shard.

    ``opponent_action`` is the absolute action the opponent played next (KataGo's opponent-policy target), or -1 on
    a game's last position. ``plies_left`` counts plies from this position to the end of the game (Lc0's moves-left
    target), or -1 for a game stopped by the ply cap, whose length is censored. Both are -1 when the shard has no
    game records.
    """
    rows = len(arrays["ply"])
    if "game_actions" not in arrays:
        missing = np.full(rows, -1, np.int16)
        return dict(opponent_action=missing, plies_left=missing.copy())
    game = arrays["game"].astype(np.int64)
    ply = arrays["ply"].astype(np.int64)
    starts = arrays["game_action_offsets"][:-1].astype(np.int64)
    lengths = np.diff(arrays["game_action_offsets"]).astype(np.int64)
    has_next = ply + 1 < lengths[game]
    following = arrays["game_actions"][np.where(has_next, starts[game] + ply + 1, 0)]
    return dict(opponent_action=np.where(has_next, following, -1).astype(np.int16),
                plies_left=np.where(arrays["capped"], -1, lengths[game] - ply).astype(np.int16))


THREAT_HORIZON = 8  # plies: a piece counts as threatened when it is captured within this many moves


def threat_targets(arrays: dict[str, np.ndarray], horizon: int = THREAT_HORIZON) -> dict[str, np.ndarray]:
    """Per position, over absolute squares (bit-packed, 12 bytes each): ``threat_mask`` marks the occupied
    squares and ``threat_hit`` those whose piece is captured by either side within ``horizon`` plies of the
    game actually played (the tactical consequence the value head keeps missing; a per-square target, as
    KataGo's ownership). Moves are followed from the stored actions, so a piece that moves and is then taken
    still counts. Positions near a game's end see fewer plies; games cut by the ply cap count as played."""
    rows = len(arrays["ply"])
    if "game_actions" not in arrays or not rows:
        empty = np.zeros((rows, 12), np.uint8)
        return dict(threat_hit=empty, threat_mask=empty.copy())
    black = arrays["black_to_move"].astype(bool)
    occupied_relative = arrays["board"] != 0
    # Boards are stored in mover-relative square order; _FLIPPED is an involution between the two orders.
    occupied = np.where(black[:, None], occupied_relative[:, _FLIPPED], occupied_relative)
    occupant = np.where(occupied, np.arange(90, dtype=np.int16)[None, :], np.int16(-1))
    hit = np.zeros((rows, 91), bool)  # column 90 absorbs "no victim"
    game = arrays["game"].astype(np.int64)
    ply = arrays["ply"].astype(np.int64)
    starts = arrays["game_action_offsets"][:-1].astype(np.int64)[game]
    lengths = np.diff(arrays["game_action_offsets"]).astype(np.int64)[game]
    actions = arrays["game_actions"].astype(np.int64)
    index = np.arange(rows)
    for step in range(horizon):
        live = ply + step < lengths
        if not live.any():
            break
        action = actions[np.where(live, starts + ply + step, 0)]
        origin, destination = action // 90, action % 90
        victim = np.where(live, occupant[index, destination], -1)
        hit[index, np.where(victim >= 0, victim, 90)] = True
        mover = occupant[index, origin]
        occupant[index[live], destination[live]] = mover[live]
        occupant[index[live], origin[live]] = -1
    return dict(threat_hit=np.packbits(hit[:, :90] & occupied, axis=1), threat_mask=np.packbits(occupied, axis=1))


def load_selfplay(path: Path, value_targets: ValueTargets | None = None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    meta = json.loads(str(arrays.pop("meta")))
    if meta.get("format") != SELFPLAY_FORMAT:
        raise ValueError(f"{path}: unsupported self-play format {meta.get('format')}")
    # A game stopped by the ply cap has no rules result.
    arrays["capped"] = arrays["game_capped"][arrays["game"]]
    rows = len(arrays["result"])
    if "checkpoint_step" not in arrays:  # the actor's step per row; unknown in hand-built shards
        arrays["checkpoint_step"] = np.full(rows, -1, np.int32)
    # Version 2 targets come from the native search with v_mix; version 1 used the raw network value.
    arrays["target_version"] = np.full(rows, int(arrays.pop("policy_target_version", 1)), np.int8)
    # Past the sampled opening the played move is the halving winner, which the search visited.
    opening = 0 if meta.get("temperature") == 0 else meta.get("opening_plies")
    arrays["searched"] = (np.full(rows, -1, np.int16) if opening is None else
                          np.where(arrays["ply"] >= opening, arrays["selected"], -1).astype(np.int16))
    # The deal seed names a game wherever its shard is stored; hand-built shards may lack it.
    arrays["seed"] = arrays["game_seed"][arrays["game"]] if "game_seed" in arrays else np.zeros(rows, np.uint64)
    arrays.update(auxiliary_targets(arrays))
    arrays.update(threat_targets(arrays))
    if value_targets is not None:
        arrays["value_target_wdl"] = build_selfplay_value_targets(arrays, value_targets)
    return arrays


def concat_selfplay(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    joined = {key: np.concatenate([part[key] for part in parts]) for key in _SELFPLAY_PER_POSITION}
    for name in ("history", "legal"):
        offsets, base = [np.zeros(1, np.int64)], 0
        for part in parts:
            offsets.append(part[f"{name}_offsets"][1:] + base)
            base += len(part[name])
        joined[name] = np.concatenate([part[name] for part in parts])
        joined[f"{name}_offsets"] = np.concatenate(offsets)
    joined["policy"] = np.concatenate([part["policy"] for part in parts])
    for key in ("value_target_wdl", "threat_hit", "threat_mask"):
        if key in parts[0]:
            joined[key] = np.concatenate([part[key] for part in parts])
    return joined


def selfplay_batch(arrays: dict[str, np.ndarray], rows: np.ndarray, result_weight: float,
                   value_weight: float = 1.0, *, fast_policy_weight: float = 0.0) -> dict[str, torch.Tensor]:
    """The distillation layout plus a soft policy target, its row weight and a result/root-value WDL target."""
    # Reuse the jqe collation for inputs by pointing "move" at the played move (always legal).
    shim = dict(arrays, move=arrays["selected"], score=np.zeros_like(arrays["selected"]),
                bound=np.zeros(len(arrays["selected"]), np.int8))
    batch = distill.build_batch(shim, rows, score_weight=0.0)
    legal = batch["legal_actions"]
    width = legal.shape[1]
    start = arrays["legal_offsets"][rows]
    length = arrays["legal_offsets"][rows + 1] - start
    slots = np.arange(width)
    present = slots[None, :] < length[:, None]
    target = np.where(present, arrays["policy"][np.where(present, start[:, None] + slots[None, :], 0)], 0)
    target = target.astype(np.float32)
    sums = target.sum(axis=1, keepdims=True)
    # Legacy fast labels lack the native v_mix correction and cannot use the full-budget relabeler.
    native = arrays["target_version"][rows] >= 2
    weight = np.where(arrays["full"][rows], 1.0, native * fast_policy_weight).astype(np.float32)
    weight = np.where(sums[:, 0] > 0, weight, 0.0)
    batch["policy_target"] = torch.from_numpy(np.where(weight[:, None] > 0, target / np.maximum(sums, 1e-12), 0))
    batch["policy_weight"] = torch.from_numpy(weight)
    if "value_target_wdl" in arrays:
        wdl = arrays["value_target_wdl"][rows]
    else:
        searched = searched_wdl(arrays["root_value"][rows], arrays["full"][rows], arrays["ply"][rows])
        wdl = _mix_value(_terminal_wdl(arrays["result"][rows]), searched, arrays["capped"][rows], result_weight)
    batch["wdl"] = torch.from_numpy(wdl)
    batch["target"] = torch.from_numpy(target.argmax(axis=1))
    batch["value_weight"] = torch.full((len(rows),), float(value_weight))
    batch["opponent_action"] = torch.from_numpy(arrays["opponent_action"][rows].astype(np.int64))
    batch["plies_left"] = torch.from_numpy(arrays["plies_left"][rows].astype(np.float32))
    batch["checkpoint_step"] = torch.from_numpy(arrays["checkpoint_step"][rows].astype(np.int64))
    batch["target_version"] = torch.from_numpy(arrays["target_version"][rows].astype(np.int64))
    batch["searched_action"] = torch.from_numpy(arrays["searched"][rows].astype(np.int64))
    if "threat_hit" in arrays:
        for key in ("threat_hit", "threat_mask"):
            batch[key] = torch.from_numpy(np.unpackbits(arrays[key][rows], axis=1, count=90).astype(np.float32))
    return batch


_FILE_REFLECTION = np.arange(SQUARES, dtype=np.int16).reshape(10, 9)[:, ::-1].flatten()
# Packed legal lists pad with ACTIONS. A missing reply or searched move uses -1.
_REFLECTED_ACTION = np.concatenate(((_FILE_REFLECTION[:, None] * SQUARES + _FILE_REFLECTION).ravel(),
                                    np.array([ACTIONS, -1], dtype=np.int16)))


def reflect_selfplay_batch(batch: dict[str, torch.Tensor], probability: float, *, seed: int, rank: int, step: int):
    """Reflect individual CPU training rows in place, keeping the legal slots aligned with their targets."""
    if not probability:
        return
    # Derive augmentation draws independently of replay sampling, including after a checkpoint restart.
    rng = np.random.default_rng([seed, rank, step, 9281])
    rows = rng.random(len(batch["board"])) < probability
    board = batch["board"].numpy()
    board[rows] = board[rows][:, _FILE_REFLECTION]
    coordinates = batch["history"].numpy()[..., :2]
    valid = rows[:, None] & batch["history_valid"].numpy()
    coordinates[valid] = _FILE_REFLECTION[coordinates[valid]]
    for name in ("legal_actions", "opponent_action", "searched_action"):
        actions = batch[name].numpy()
        actions[rows] = _REFLECTED_ACTION[actions[rows]]


def merge(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Stack two batches, padding the legal-move width with ACTIONS and zero policy mass."""
    width = max(first["legal_actions"].shape[1], second["legal_actions"].shape[1])

    def pad(batch, key, value):
        tensor = batch[key]
        extra = width - tensor.shape[1]
        return torch.nn.functional.pad(tensor, (0, extra), value=value) if extra else tensor

    merged = {}
    for key in first:
        if key == "legal_actions":
            merged[key] = torch.cat((pad(first, key, ACTIONS), pad(second, key, ACTIONS)))
        elif key == "policy_target":
            merged[key] = torch.cat((pad(first, key, 0.0), pad(second, key, 0.0)))
        elif key in _SELFPLAY_ONLY and key not in second:  # jqe rows come from no actor
            merged[key] = torch.cat((first[key], torch.full((len(second["legal_actions"]),), -1, dtype=first[key].dtype)))
        else:
            merged[key] = torch.cat((first[key], second[key]))
    return merged


def add_jqe_weights(batch: dict[str, torch.Tensor], value_weight: float = 1.0, *,
                    policy_weight: float = 1.0) -> dict[str, torch.Tensor]:
    one_hot = torch.zeros(batch["legal_actions"].shape, dtype=torch.float32)
    one_hot.scatter_(1, batch["target"][:, None], 1.0)
    batch["policy_target"] = one_hot
    batch["policy_weight"] = torch.full((len(batch["target"]),), float(policy_weight))
    batch["value_weight"] = torch.full((len(batch["target"]),), float(value_weight))
    # jqe rows carry no game continuation, so they train no auxiliary head.
    batch["opponent_action"] = torch.full((len(batch["target"]),), -1, dtype=torch.int64)
    batch["plies_left"] = torch.full((len(batch["target"]),), -1.0)
    return batch


class JqeStream(distill.ShardStream):
    def __init__(self, *args, value_weight: float = 1.0, policy_weight: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.value_weight = value_weight
        self.policy_weight = policy_weight

    def __iter__(self):
        for batch in super().__iter__():
            yield add_jqe_weights(batch, self.value_weight, policy_weight=self.policy_weight)


def newest_shards(roots: list[Path], window: int, stale_seconds: float = 900, *,
                  excluded_workers: frozenset[Path] = frozenset()) -> list[Path]:
    """The newest shards of every live worker by shard number, ``window`` in total, one stat per worker.

    Workers number their shards consecutively and write at similar rates, so the newest numbers of each
    worker approximate the newest shards overall. A worker whose newest shard is ``stale_seconds`` older
    than the newest shard of any worker has stopped, and its old shards leave the window.
    """
    by_worker = []
    for directory in _worker_directories(roots, excluded_workers):
        names = sorted(entry.name for entry in os.scandir(directory)
                       if entry.name.startswith("shard-") and entry.name.endswith(".npz"))
        if names:
            try:
                written = os.stat(os.path.join(directory, names[-1])).st_mtime
            except FileNotFoundError:
                continue
            by_worker.append((Path(directory), names, written))
    if not by_worker:
        return []
    latest = max(written for _, _, written in by_worker)
    by_worker = [(directory, names) for directory, names, written in by_worker if written >= latest - stale_seconds]
    share = max(1, window // len(by_worker))
    return [directory / name for directory, names in by_worker for name in names[-share:]]


def _worker_directories(roots: list[Path], excluded_workers: frozenset[Path]) -> list[str]:
    found = []
    for root in roots:
        try:
            found += [entry.path for entry in os.scandir(root) if entry.name.startswith("worker-")
                      and not (excluded_workers and Path(entry.path).resolve() in excluded_workers)]
        except FileNotFoundError:
            continue
    return found


def shard_count(roots: list[Path], *, excluded_workers: frozenset[Path] = frozenset()) -> int:
    return sum(1 for directory in _worker_directories(roots, excluded_workers) for entry in os.scandir(directory)
               if entry.name.startswith("shard-") and entry.name.endswith(".npz"))


class SelfplayStream(IterableDataset):
    """Uniform samples from the newest self-play shards; the listing refreshes at most once a minute."""

    def __init__(self, roots: list[Path], batch_size: int, *, window_shards: int, shards_per_group: int,
                 result_weight: float, seed: int, rank: int, world_size: int, refresh_seconds: float = 60,
                 value_weight: float = 1.0, fast_policy_weight: float = 0.0, excluded_workers: frozenset[Path] = frozenset(),
                 value_targets: ValueTargets | None = None, stale_seconds: float = 900,
                 min_target_version: int = 1, excluded_seeds: np.ndarray | None = None) -> None:
        super().__init__()
        self.min_target_version = min_target_version
        self.excluded_seeds = excluded_seeds
        self.excluded_workers = excluded_workers
        self.stale_seconds = stale_seconds
        self.value_weight = value_weight
        self.fast_policy_weight = fast_policy_weight
        self.value_targets = value_targets
        self.roots, self.batch_size, self.window_shards = roots, batch_size, window_shards
        self.shards_per_group, self.result_weight = shards_per_group, result_weight
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.refresh_seconds = refresh_seconds

    def __iter__(self):
        info = get_worker_info()
        workers, worker = (1, 0) if info is None else (info.num_workers, info.id)
        rng = np.random.default_rng([self.seed, self.rank * workers + worker, 17])
        files, listed = [], -math.inf
        while True:
            if not files or time.monotonic() - listed > self.refresh_seconds:
                files = newest_shards(self.roots, self.window_shards, self.stale_seconds,
                                      excluded_workers=self.excluded_workers)
                listed = time.monotonic()
            if not files:
                time.sleep(20)
                continue
            chosen = rng.choice(len(files), size=min(self.shards_per_group, len(files)), replace=False)
            # The trial replay is frozen. A failed read must stop the arm before it changes the batch sequence.
            arrays = concat_selfplay([load_selfplay(files[index], self.value_targets) for index in chosen])
            keep = arrays["target_version"] >= self.min_target_version
            if self.excluded_seeds is not None:
                keep &= ~np.isin(arrays["seed"], self.excluded_seeds)
            order = rng.permutation(np.flatnonzero(keep))
            for first in range(0, len(order) - self.batch_size + 1, self.batch_size):
                yield selfplay_batch(arrays, order[first:first + self.batch_size], self.result_weight,
                                     self.value_weight, fast_policy_weight=self.fast_policy_weight)


def _shard_rows(path: str, min_target_version: int = 1, excluded_seeds: np.ndarray | None = None) -> int:
    try:
        with np.load(path, allow_pickle=False) as data:
            if min_target_version > 1 and int(data.get("policy_target_version", 1)) < min_target_version:
                return 0
            if excluded_seeds is not None and "game_seed" in data:
                eligible = ~np.isin(data["game_seed"], excluded_seeds)
                if not eligible.all():
                    return int(eligible[data["game"]].sum())
            return len(data["result"])
    except (OSError, ValueError, KeyError):  # moved aside or unreadable: it never enters the window either
        return 0


class ReplayCount:
    """The exact number of self-play rows written to the replay roots, each shard counted once.

    A worker numbers its shards consecutively and replaces each one atomically, so (worker directory, number)
    names a finished shard for good. A refresh reads the row count of every shard past its worker's mark. The
    marks and the total are part of the learner state, so a restart neither recounts nor loses positions.
    """

    def __init__(self, roots: list[Path], refresh_seconds: float = 60, *,
                 excluded_workers: frozenset[Path] = frozenset(), state: dict | None = None,
                 threads: int = 16, min_target_version: int = 1, excluded_seeds: np.ndarray | None = None) -> None:
        self.roots, self.refresh_seconds, self.threads = roots, refresh_seconds, threads
        self.excluded_workers = excluded_workers
        self.min_target_version, self.excluded_seeds = min_target_version, excluded_seeds
        self.marks: dict[str, int] = dict(state["marks"]) if state else {}
        self.rows = int(state["rows"]) if state else 0
        self.updated = -math.inf

    def state(self) -> dict:
        return dict(marks=dict(self.marks), rows=self.rows)

    def __call__(self) -> int:
        if time.monotonic() - self.updated < self.refresh_seconds:
            return self.rows
        self.updated = time.monotonic()
        new = []
        for directory in _worker_directories(self.roots, self.excluded_workers):
            mark = self.marks.get(directory, -1)
            for entry in os.scandir(directory):
                number = entry.name[6:-4]
                if entry.name.startswith("shard-") and entry.name.endswith(".npz") and number.isdigit() \
                        and int(number) > mark:
                    new.append((directory, int(number), entry.path))
        if new:
            with ThreadPoolExecutor(self.threads) as pool:
                self.rows += sum(pool.map(self._eligible_rows, [path for _, _, path in new]))
            for directory, number, _ in new:
                self.marks[directory] = max(self.marks.get(directory, -1), number)
        return self.rows

    def _eligible_rows(self, path: str) -> int:
        return _shard_rows(path, self.min_target_version, self.excluded_seeds)


SELFPLAY_PHASE_NAMES = ("early", "middle", "late")


def selfplay_outcome_errors(outcome_logits: torch.Tensor, result: np.ndarray) -> torch.Tensor:
    """Per-position WDL log-loss, summed WDL Brier score, and signed outcome MSE."""
    outcome = torch.as_tensor(result, device=outcome_logits.device, dtype=torch.long)
    target = (1 - outcome)[:, None]
    log_probs = outcome_logits.float().log_softmax(dim=1)
    probs = log_probs.exp()
    log_loss = -log_probs.gather(1, target).squeeze(1)
    wdl = torch.zeros_like(probs).scatter_(1, target, 1.0)
    brier = (probs - wdl).square().sum(dim=1)
    mse = ((probs[:, 0] - probs[:, 2]) - outcome).square()
    return torch.stack((log_loss, brier, mse), dim=1)


def _policy_kl(policy_target, prior_logits, legal_actions):
    """Per-position KL(search target || network policy) on packed legal moves."""
    log_prior = prior_logits.float().log_softmax(dim=-1).masked_fill(legal_actions >= ACTIONS, 0.0)
    target = policy_target.float()
    return (target * (target.clamp_min(1e-12).log() - log_prior)).sum(dim=1).clamp_min(0.0)


class SelfplayValidation:
    """Fixed evaluation batches from games that reached a rules result."""

    def __init__(self, paths: list[Path], positions: int, batch_size: int) -> None:
        # Sample across all eligible rows using the small game-index arrays before loading model inputs.
        paths = sorted(paths)
        rows = []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                rows.append(np.flatnonzero(~data["game_capped"][data["game"]]))
        offsets = np.cumsum([0, *(len(indices) for indices in rows)])
        count = min(positions, int(offsets[-1]))
        if not count:
            raise ValueError("self-play validation needs positions from at least one non-capped game")
        selected = np.sort(np.random.default_rng(0).choice(offsets[-1], size=count, replace=False))
        boundaries = np.searchsorted(selected, offsets)
        self.batches = []
        for index, (path, eligible) in enumerate(zip(paths, rows)):
            sample = selected[boundaries[index]:boundaries[index + 1]] - offsets[index]
            if not len(sample):
                continue
            arrays = load_selfplay(path)
            sample = eligible[sample]
            for start in range(0, len(sample), batch_size):
                part = sample[start:start + batch_size]
                # Evaluation includes every usable target, independently of the learner's training weights.
                batch = selfplay_batch(arrays, part, result_weight=1.0, fast_policy_weight=1.0)
                batch["full"] = torch.from_numpy(arrays["full"][part])
                self.batches.append((batch, arrays["result"][part], arrays["ply"][part],
                                     np.full(len(part), path.parent.name)))

    @torch.no_grad()
    def __call__(self, model: PolicyValueNet, device: torch.device) -> dict[str, float]:
        training = model.training
        model.eval()
        totals = np.zeros((1 + len(SELFPLAY_PHASE_NAMES), 3), dtype=np.float64)
        counts = np.zeros(len(totals), dtype=np.int64)
        policy_totals = np.zeros(2, dtype=np.float64)
        policy_counts = np.zeros(2, dtype=np.int64)
        try:
            for batch, result, ply, _ in self.batches:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    inputs = distill.model_input(batch, device)
                    policy, _, outcome = model(inputs, packed_policy=True, include_outcome=True)
                kl = _policy_kl(batch["policy_target"].to(device), policy, inputs.legal_actions).cpu().numpy()
                eligible = batch["policy_weight"].numpy() > 0
                groups = batch["full"].numpy()[eligible].astype(np.int64)
                policy_totals += np.bincount(groups, weights=kl[eligible], minlength=2)
                policy_counts += np.bincount(groups, minlength=2)
                errors = selfplay_outcome_errors(outcome, result).cpu().numpy()
                phases = value_phase(ply)
                totals[0] += errors.sum(axis=0, dtype=np.float64)
                counts[0] += len(errors)
                np.add.at(totals[1:], phases, errors)
                np.add.at(counts[1:], phases, 1)
        finally:
            model.train(training)
        metrics = {}
        for name, count, total in zip(("fast", "full"), policy_counts, policy_totals):
            metrics[f"val_selfplay_policy_positions_{name}"] = int(count)
            if count:
                metrics[f"val_selfplay_policy_kl_{name}"] = float(total / count)
        for phase, count, sums in zip(("", *(f"_{name}" for name in SELFPLAY_PHASE_NAMES)), counts, totals):
            if count:
                metrics[f"val_selfplay_positions{phase}"] = int(count)
                metrics.update({f"val_selfplay_{name}{phase}": float(value / count) for name, value in
                                zip(("outcome_log_loss", "outcome_brier", "value_mse"), sums)})
        return metrics


_SELFPLAY_VALIDATION_FILE = "selfplay-validation.json"


def validation_seeds(paths: list[Path]) -> np.ndarray:
    """Deal seeds of the held-out games. The same games can sit in training directories under other names
    (hard links, copies), so the learner drops training rows by game seed rather than by path."""
    seeds = [np.zeros(0, np.uint64)]
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            seeds.append(data["game_seed"])
    return np.unique(np.concatenate(seeds))


def _selfplay_validation_plan(out: Path, manifest: Path | None, positions: int | None) -> tuple[list[Path], int]:
    record = out / _SELFPLAY_VALIDATION_FILE
    saved = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
    if manifest is not None:
        paths = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(paths, list) or not paths or not all(isinstance(path, str) and path for path in paths):
            raise ValueError("self-play validation manifest needs a nonempty JSON list of shard paths")
        paths = sorted({str((manifest.parent / path).resolve()) for path in paths})
    else:
        paths = saved["shards"] if saved is not None else []
    if saved is not None and (paths != saved["shards"] or
                              (positions is not None and positions != saved["positions"])):
        raise ValueError("self-play validation data and sample size must match the saved validation plan")
    for path in map(Path, paths):
        if not path.parent.name.startswith("worker-") or not path.match("shard-*.npz") or not path.is_file():
            raise ValueError(f"expected a readable self-play shard at {path}")
    count = positions if positions is not None else (saved["positions"] if saved is not None else 16_384)
    return list(map(Path, paths)), count


def losses(heads, batch, device, smoothing: float):
    logits, shaped, outcome = heads
    target = batch["policy_target"].to(device, non_blocking=True)
    weight = batch["policy_weight"].to(device, non_blocking=True)
    wdl = batch["wdl"].to(device, non_blocking=True)
    legal = batch["legal_actions"].to(device, non_blocking=True) < ACTIONS
    log_policy = logits.float().log_softmax(dim=-1).masked_fill(~legal, 0.0)
    cross = -(target * log_policy).sum(dim=1)
    uniform = -log_policy.sum(dim=1) / legal.sum(dim=1)
    per_row = (1 - smoothing) * cross + smoothing * uniform
    policy_total = weight.sum()
    policy_total = torch.where(policy_total > 0, policy_total, 1.0)
    policy = (per_row * weight).sum() / policy_total
    # Rows with zero value weight (for example self-play rows) teach the policy only.
    value_weight = batch["value_weight"].to(device, non_blocking=True)
    value_total = value_weight.sum().clamp_min(1.0)
    outcome_log = outcome.float().log_softmax(dim=-1)
    outcome_loss = (-(wdl * outcome_log).sum(dim=1) * value_weight).sum() / value_total
    shaped_loss = (-(wdl * shaped.float().log_softmax(dim=-1)).sum(dim=1) * value_weight).sum() / value_total
    with torch.no_grad():
        probabilities = outcome_log.exp()
        value_error = ((((probabilities[:, 0] - probabilities[:, 2]) - (wdl[:, 0] - wdl[:, 2])).square()
                        * value_weight).sum() / value_total)
        agreement = ((logits.argmax(dim=-1) == target.argmax(dim=-1)).float() * weight).sum() / policy_total
    return policy, outcome_loss, shaped_loss, dict(policy=(cross * weight).sum() / policy_total,
                                                   accuracy=agreement, value_mse=value_error)


@torch.no_grad()
def reference_outcome(model, selfplay_batch, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(distill.model_input(selfplay_batch, device), value_only=True, include_outcome=True)


@torch.no_grad()
def reference_policy(model, selfplay_batch, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(distill.model_input(selfplay_batch, device), packed_policy=True)[0]


@torch.no_grad()
def surprise_weights(policy_target, prior_logits, legal_actions, policy_weight, fraction: float):
    """KataGo policy surprise weighting for one self-play batch.

    A ``1 - fraction`` share of each active row's policy weight stays uniform and the ``fraction`` share is
    proportional to KL(search target || actor prior). Total self-play weight stays constant.
    Returns the new weights and the policy-weighted mean KL.
    """
    kl = _policy_kl(policy_target, prior_logits, legal_actions)
    active = policy_weight > 0
    if not bool(active.any()):
        return policy_weight, kl.new_zeros(())
    mean = (kl[active] * policy_weight[active]).sum() / policy_weight[active].sum()
    ratio = torch.where(mean > 0, kl / mean.clamp_min(torch.finfo(kl.dtype).tiny), 1.0)
    weights = torch.where(active, policy_weight * ((1 - fraction) + fraction * ratio), torch.zeros_like(policy_weight))
    return weights, mean


@torch.no_grad()
def vmix_targets(policy_target, prior_logits, legal_actions, policy_weight, simulations: int, *,
                 unvisited_rank: int = 10, minimum_mass: float = 6.2e-5, tolerance: float = 0.05,
                 searched_action=None):
    """Re-complete the actor's Gumbel policy targets with v_mix instead of the raw root value.

    The native search adds ``(q - v_hat) * scale`` to the prior logits of the visited root moves and leaves the
    unvisited moves at the prior (selfplay_search.hpp, ``policy_logits`` with the network value as baseline), so
    ``log(target / prior)`` is one constant C on unvisited moves and ``C + delta`` on visited ones. When the visited
    q sit below v_hat, the target moves mass onto moves the search never tried. Gumbel MuZero completes unvisited
    moves with v_mix, which is (up to the 1 / (1 + N) share of v_hat) the prior-weighted mean of the visited q, so
    every visited delta shifts by minus ``N / (1 + N)`` times its prior-weighted mean; the scale cancels.

    C comes from the median ratio of low-prior moves (prior rank ``unvisited_rank`` or lower, never among the
    candidates in practice) whose float16 target is resolvable. Rows with fewer than two such moves keep their
    target. A ratio cannot tell an unvisited move from a visited one whose q equals v_hat, so ``searched_action``
    (the played move past the sampled opening, the halving winner; -1 otherwise) is always counted as visited.
    This is only an approximation for version 1 shards: version 2 shards carry the native v_mix target.
    Returns the new targets and the share of active rows that were re-completed.
    """
    legal = legal_actions < ACTIONS
    log_prior = prior_logits.float().masked_fill(~legal, -torch.inf).log_softmax(dim=-1)
    target = policy_target.float()
    nonzero = legal & (target > 0)
    precise = legal & (target >= minimum_mass)  # float16 normals: the log ratio is exact to about 1e-3
    ratio = torch.where(nonzero, target.clamp_min(1e-30).log() - log_prior.clamp_min(-1e4), torch.nan)
    rank = (-log_prior).argsort(dim=1).argsort(dim=1)
    known = (legal_actions == searched_action[:, None]) & nonzero if searched_action is not None else \
        torch.zeros_like(nonzero)
    anchor = torch.where(precise & (rank >= unvisited_rank) & ~known, ratio, torch.nan)
    constant = anchor.nanmedian(dim=1).values
    active = (policy_weight > 0) & ((~anchor.isnan()).sum(dim=1) >= 2)
    delta = torch.nan_to_num(ratio - constant[:, None], nan=0.0)
    # A coarse (float16 subnormal) entry counts as visited only among the high-prior moves the search considers.
    visited = (known | nonzero & (delta.abs() > tolerance) & (precise | (rank < unvisited_rank))) & active[:, None]
    prior = log_prior.exp()
    mass = (prior * visited).sum(dim=1)
    shift = (prior * delta * visited).sum(dim=1) / mass.clamp_min(1e-12) * (simulations / (1 + simulations))
    logits = log_prior.clamp_min(-1e4) + torch.where(visited, delta - shift[:, None], 0.0)
    completed = logits.masked_fill(~legal, -torch.inf).softmax(dim=-1)
    changed = active & visited.any(dim=1)
    targets = torch.where(changed[:, None], completed, target)
    rows = policy_weight > 0
    share = changed.sum() / rows.sum().clamp_min(1)
    return targets, share


def weighted_loss(heads, batch, device, smoothing: float, outcome_weight: float, shaped_weight: float,
                  *, reference_outcome: torch.Tensor | None = None, reference_weight: float = 0.0):
    """Apply the reference KL to the self-play prefix of the mixed batch."""
    policy, outcome, shaped, extra = losses(heads, batch, device, smoothing)
    loss = policy + outcome_weight * outcome + shaped_weight * shaped
    if reference_weight:
        if reference_outcome is None or not 0 < len(reference_outcome) <= len(heads[2]):
            raise ValueError("reference KL needs outcome logits for the self-play rows")
        reference_log = reference_outcome.detach().float().log_softmax(dim=-1)
        outcome_log = heads[2][:len(reference_log)].float().log_softmax(dim=-1)
        kl = torch.nn.functional.kl_div(outcome_log, reference_log, log_target=True, reduction="batchmean")
        loss = loss + reference_weight * kl
        extra["value_reference_kl"] = kl
    return loss, outcome, extra


def grafted_groups(model: PolicyValueNet, weight_decay: float,
                   scales: list[tuple[torch.nn.Module | None, float]]) -> list[dict]:
    """The usual decay/no-decay groups, with each grafted module's parameters split off at its rate multiplier."""
    groups = distill.parameter_groups(model, weight_decay)
    for module, scale in scales:
        if module is None or scale == 1:
            continue
        grafted = {id(parameter) for parameter in module.parameters()}
        split = []
        for group in groups:
            split.append(dict(group, params=[p for p in group["params"] if id(p) not in grafted]))
            split.append(dict(group, params=[p for p in group["params"] if id(p) in grafted],
                              lr_scale=group.get("lr_scale", 1.0) * scale))
        groups = [group for group in split if group["params"]]
    return groups


def threat_loss(logits: torch.Tensor, batch, device) -> torch.Tensor:
    """Binary cross-entropy of the per-square capture logits, averaged over occupied squares."""
    target = batch["threat_hit"].to(device, non_blocking=True)
    mask = batch["threat_mask"].to(device, non_blocking=True)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def auxiliary_losses(opponent_logits: torch.Tensor, moves_left: torch.Tensor, batch, device):
    """Mean opponent-reply cross-entropy and moves-left Huber loss over the rows that have each target."""
    action = batch["opponent_action"].to(device, non_blocking=True)
    has_reply = (action >= 0).float()
    reply = torch.nn.functional.cross_entropy(opponent_logits.float(), action.clamp_min(0), reduction="none")
    opponent = (reply * has_reply).sum() / has_reply.sum().clamp_min(1.0)
    plies = batch["plies_left"].to(device, non_blocking=True)
    known = (plies > 0).float()
    error = torch.nn.functional.smooth_l1_loss(moves_left.float(), plies.clamp_min(0) / 100, reduction="none")
    return opponent, (error * known).sum() / known.sum().clamp_min(1.0)


class ActorReference:
    """Actor checkpoints for re-completing version 1 targets with v_mix, by actor step.

    Version 1 rows carry only the actor's step, and steps restart in every run (r3 and r5 both promoted a
    step 25000), so matching by step is only sound when every loaded actor comes from one run. Version 2 rows
    need no reference.

    ``path`` may be the live actor file: it is re-read whenever a gate replaces it. The replaced actor stays loaded
    (up to ``keep`` actors), so its rows that are still in the replay window keep their own prior; ``extra`` preloads
    older actors whose rows a restarted learner may still read.
    """

    def __init__(self, path: Path, device: torch.device, extra: list[Path] = (), keep: int = 3) -> None:
        self.path, self.device, self.keep = Path(path), device, keep
        self.model, self.step, self.stamp = None, None, None
        self.models: dict[int, PolicyValueNet] = {}
        for older in extra:
            step, model = self._load(Path(older))
            self.models[step] = model
        self.keep = max(keep, len(self.models) + 1)
        self.refresh()

    def _load(self, path: Path) -> tuple[int, PolicyValueNet]:
        source = torch.load(path, map_location="cpu", weights_only=True)
        model = PolicyValueNet(ModelConfig(**source["model_config"]))
        load_policy_state(model, source["model"])
        return int(source.get("step", -1)), model.to(self.device).eval().requires_grad_(False)

    def refresh(self) -> bool:
        """Reload when the file changed; returns whether it did."""
        try:
            stamp = os.stat(self.path).st_mtime_ns
        except FileNotFoundError:
            if self.model is None:
                raise
            return False
        if stamp == self.stamp:
            return False
        step, self.model = self._load(self.path)
        self.step, self.stamp = step, stamp
        self.models.pop(step, None)
        self.models[step] = self.model  # newest last
        while len(self.models) > self.keep:
            del self.models[next(iter(self.models))]
        return True


def recent_reuse(consumed: int, generated: int, base: tuple[int, int]) -> float:
    """Self-play rows consumed per row generated since ``base`` = (generated, consumed) at the run's start."""
    return (consumed - base[1]) / max(1, generated - base[0])


def reuse_exceeded(consumed: int, generated: int, args, base: tuple[int, int] | None) -> bool:
    """Whether the learner must wait for self-play.

    ``--reuse`` bounds consumption against every position in the replay roots, which a long history never lets
    bind. ``--recent-reuse`` bounds it against the positions written since this learner run started, with
    ``--recent-reuse-allowance`` positions of credit for the window already on disk, so the learner trains at the
    fleet's pace times the chosen reuse.
    """
    if consumed > args.reuse * generated:
        return True
    if args.recent_reuse is None or base is None:
        return False
    return consumed - base[1] > args.recent_reuse * (generated - base[0]) + args.recent_reuse_allowance


def learning_rate(step: int, args) -> float:
    """Linear warmup, then constant, or with --final-lr-fraction distillation's cosine decay to ``--steps``."""
    if args.final_lr_fraction is None:
        return args.lr * min(1.0, (step + 1) / args.warmup_steps)
    return distill.learning_rate(step, args)


def train(args) -> None:
    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world_size, local_rank = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world_size, local_rank = 0, 1, 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    validation_paths, validation_positions = _selfplay_validation_plan(
        out, args.selfplay_val_manifest, args.selfplay_val_positions)
    excluded_workers = frozenset(path.parent.resolve() for path in validation_paths)
    excluded_seeds = validation_seeds(validation_paths) if validation_paths else None
    state_path = out / "learner.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True) if state_path.exists() else None
    source = state if state is not None else torch.load(args.init, map_location="cpu", weights_only=True)
    config = ModelConfig(**source["model_config"])
    if args.attention_bias and config.attention_bias != args.attention_bias:
        if state is not None or config.attention_bias:
            raise ValueError(f"the checkpoint has attention bias {config.attention_bias}, not {args.attention_bias}")
        config = replace(config, attention_bias=args.attention_bias)  # graft a zero bias onto the init weights
    auxiliary = bool(args.opponent_policy_weight or args.moves_left_weight)
    if auxiliary and not config.auxiliary:
        if state is not None:
            raise ValueError("the learner state has no auxiliary heads")
        config = replace(config, auxiliary=True)  # training-only heads; the policy and value outputs are unchanged
    if args.threat_weight and not config.threat:
        if state is not None:
            raise ValueError("the learner state has no threat head")
        config = replace(config, threat=True)  # training-only head, as the auxiliary heads
    model = PolicyValueNet(config)
    load_policy_state(model, source["model"])
    model.to(device).train()
    optimizer = torch.optim.AdamW(
        grafted_groups(model, args.weight_decay, [(model.attention_bias, args.attention_bias_lr_scale),
                                                  (model.auxiliary, args.auxiliary_lr_scale),
                                                  (model.threat, args.auxiliary_lr_scale)]),
        lr=args.lr, betas=(0.9, 0.98), fused=device.type == "cuda")
    step = consumed = 0
    replay_state = recent_base = None  # (generated, consumed) when the run first counted rows, for --recent-reuse
    fresh_init_step = state is None and args.init_step
    if fresh_init_step:
        # Continue the init checkpoint's numbering, so actor steps, snapshots and gates stay comparable.
        step = int(source.get("step", source.get("iteration", 0)))
    start_step = step  # warmup counts from here
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        step, consumed = state["step"], state["selfplay_consumed"]
        start_step = int(state.get("start_step", 0))
        replay_state = state.get("selfplay_replay")
        if state.get("selfplay_reuse_base") is not None:
            recent_base = tuple(state["selfplay_reuse_base"])
    del source, state
    reference = None
    if args.value_reference_weight:
        source = torch.load(args.value_reference, map_location="cpu", weights_only=True)
        reference = PolicyValueNet(ModelConfig(**source["model_config"]))
        if not load_policy_state(reference, source["model"]):
            raise ValueError("the value reference checkpoint must have a trained outcome head")
        reference.to(device).eval().requires_grad_(False)
        del source
    surprise_reference = None
    if args.policy_surprise_weight:
        # The actor's search prior; the sealed replay comes from one actor checkpoint, by default the init.
        source = torch.load(args.policy_surprise_reference or args.init, map_location="cpu", weights_only=True)
        surprise_reference = PolicyValueNet(ModelConfig(**source["model_config"]))
        load_policy_state(surprise_reference, source["model"])
        surprise_reference.to(device).eval().requires_grad_(False)
        del source
    # The actor whose prior and Gumbel targets made the replay; its prior re-completes the targets with v_mix.
    vmix_reference = (ActorReference(args.policy_vmix_reference, device, args.policy_vmix_extra_reference)
                      if args.policy_vmix_reference else None)
    network = model
    if distributed:
        network = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda"
                                                            else None)
    if args.compile:
        torch._dynamo.config.cache_size_limit = 64
        network = torch.compile(network)

    per_rank = args.batch // world_size
    context = "forkserver" if sys.platform.startswith("linux") else None
    selfplay_rows = round(per_rank * (1 - args.jqe_fraction))
    jqe_rows = per_rank - selfplay_rows
    selfplay_roots = [Path(root) for root in args.selfplay]
    loaders = []
    if selfplay_rows:
        loaders.append(DataLoader(SelfplayStream(
            selfplay_roots, selfplay_rows, window_shards=args.window_shards, shards_per_group=args.shards_per_group,
            result_weight=args.result_weight, seed=args.seed + 7919 * step, rank=rank, world_size=world_size,
            value_weight=args.selfplay_value_weight, fast_policy_weight=args.fast_policy_weight,
            excluded_workers=excluded_workers,
            value_targets=args.value_targets, stale_seconds=args.stale_seconds,
            refresh_seconds=args.window_refresh_seconds, min_target_version=args.min_target_version,
            excluded_seeds=excluded_seeds),
            batch_size=None, num_workers=args.loader_workers, pin_memory=device.type == "cuda",
            prefetch_factor=4 if args.loader_workers else None, persistent_workers=args.loader_workers > 0,
            multiprocessing_context=context if args.loader_workers else None))
    if jqe_rows:
        loaders.append(DataLoader(JqeStream(
            [Path(root) for root in args.jqe], jqe_rows, shards_per_group=args.shards_per_group,
            score_weight=args.score_weight, seed=args.seed + 104729 + 7919 * step, rank=rank, world_size=world_size,
            value_weight=args.jqe_value_weight, policy_weight=args.jqe_policy_weight),
            batch_size=None, num_workers=max(1, args.loader_workers // 2), pin_memory=device.type == "cuda",
            prefetch_factor=4, persistent_workers=True, multiprocessing_context=context))
    log = open(out / "log.jsonl", "a", encoding="utf-8") if rank == 0 else None
    # Agreement with jqe on held-out distillation games, to watch how far self-play moves the policy.
    validation = (distill.Validation(out, [Path(root) for root in args.jqe], 24, args.val_positions, 1024,
                                     args.score_weight) if rank == 0 and args.jqe else None)
    selfplay_validation = None
    if rank == 0 and validation_paths:
        selfplay_validation = SelfplayValidation(validation_paths, validation_positions, 1024)
        plan = out / _SELFPLAY_VALIDATION_FILE
        if not plan.exists():
            partial = plan.with_suffix(".partial")
            partial.write_text(json.dumps(dict(shards=list(map(str, validation_paths)),
                                               positions=validation_positions), indent=1), encoding="utf-8")
            partial.replace(plan)

    def record(entry):
        if log is not None:
            line = json.dumps(entry)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

    def validate(**labels):
        if validation is None and selfplay_validation is None:
            return
        metrics = validation(model, device, 0.0) if validation is not None else {}
        if selfplay_validation is not None:
            metrics.update(selfplay_validation(model, device))
        record(dict(event="validation", step=step, **labels,
                    **{key: round(value, 5) for key, value in metrics.items()}))

    def publish(final=False):
        if rank != 0:
            return
        weights = dict(model=model.state_dict(), model_config=asdict(config), step=step, iteration=step,
                       algorithm="selfplay")
        # Commit the training state before exposing the weights to the workers.
        distill.atomic_save(dict(weights, optimizer=optimizer.state_dict(), selfplay_consumed=consumed,
                                 selfplay_replay=replay.state(), selfplay_reuse_base=recent_base,
                                 start_step=start_step), state_path)
        distill.atomic_save(weights, out / "last.pt")
        if final or step % args.snapshot_every == 0:
            distill.atomic_save(weights, out / f"step-{step:07d}.pt")
            validate()

    replay = ReplayCount(selfplay_roots, excluded_workers=excluded_workers, state=replay_state,
                         min_target_version=args.min_target_version, excluded_seeds=excluded_seeds)
    if step == 0 and step < args.steps:
        publish()  # the workers start from the initial weights
    elif fresh_init_step and step < args.steps and selfplay_validation is not None:
        validate(initial_actor=True)
    if distributed:
        dist.barrier()
    target_settings = asdict(args.value_targets) if args.value_targets is not None else dict(
        mode="mix", result_weight=args.result_weight)
    if target_settings.get("draw_fractions") is not None:
        target_settings["draw_fractions"] = target_settings["draw_fractions"].tolist()
    record(dict(event="start", step=step, world_size=world_size, selfplay_rows=selfplay_rows, jqe_rows=jqe_rows,
                global_batch=args.batch, reuse_limit=args.reuse, min_positions=args.min_positions,
                shards_per_group=args.shards_per_group,
                value_targets=target_settings, selfplay_value_weight=args.selfplay_value_weight,
                fast_policy_weight=args.fast_policy_weight, selfplay_reflection_probability=args.selfplay_reflection_probability,
                jqe_policy_weight=args.jqe_policy_weight, jqe_value_weight=args.jqe_value_weight,
                value_reference_weight=args.value_reference_weight,
                policy_surprise_weight=args.policy_surprise_weight,
                policy_vmix_reference=str(args.policy_vmix_reference) if args.policy_vmix_reference else None,
                policy_vmix_match_step=args.policy_vmix_match_step, min_target_version=args.min_target_version,
                held_out_games=0 if excluded_seeds is None else len(excluded_seeds),
                replay_rows=replay.rows, recent_reuse_base=recent_base,
                vmix_actor_step=vmix_reference.step if vmix_reference is not None else None,
                vmix_actor_steps=list(vmix_reference.models) if vmix_reference is not None else None,
                final_lr_fraction=args.final_lr_fraction,
                attention_bias_lr_scale=args.attention_bias_lr_scale,
                opponent_policy_weight=args.opponent_policy_weight, moves_left_weight=args.moves_left_weight,
                auxiliary_lr_scale=args.auxiliary_lr_scale,
                config=asdict(config)))
    deadline = time.monotonic() + args.hours * 3600
    streams = zip(*loaders) if len(loaders) > 1 else ((batch,) for batch in loaders[0])
    sums, window_start, window_steps, waited = {}, time.monotonic(), 0, 0.0
    generated = replay() if rank == 0 and selfplay_rows else replay.rows
    window_generated = generated
    global_selfplay_rows = selfplay_rows * world_size
    while step < args.steps:
        # Throttle on self-play reuse, and stop on the deadline, both decided by rank 0 for every rank.
        wait_reason = None
        while True:
            flags = torch.zeros(2, device=device)
            if rank == 0:
                if selfplay_rows and step % args.log_every == 0:
                    generated = replay()
                if recent_base is None and generated:
                    recent_base = (generated, consumed)
                reason = None
                if selfplay_rows and generated < args.min_positions:
                    reason = "min_positions"
                elif selfplay_rows and reuse_exceeded(consumed + global_selfplay_rows, generated, args, recent_base):
                    reason = "reuse"
                if reason and reason != wait_reason:
                    record(dict(event="wait", step=step, reason=reason, selfplay_generated=generated,
                                selfplay_consumed=consumed, next_batch_rows=global_selfplay_rows,
                                min_positions=args.min_positions, reuse_limit=args.reuse))
                wait_reason = reason
                flags[0] = float(reason is not None)
                flags[1] = float(time.monotonic() > deadline)
            if distributed:
                dist.broadcast(flags, 0)
            if flags[1] or not flags[0]:
                break
            time.sleep(15)
            waited += 15
            if rank == 0:
                generated = replay()
        if flags[1]:
            break
        parts = next(streams)
        vmix_share = vmix_matched = None
        if selfplay_rows:
            # Per-row provenance; the jqe batch has no such keys.
            row_steps = parts[0].pop("checkpoint_step")
            legacy = parts[0].pop("target_version") < POLICY_TARGET_VERSION  # native v_mix rows need no relabel
            if vmix_reference is not None:
                if step % args.publish_every == 0 and vmix_reference.refresh() and rank == 0:
                    record(dict(event="vmix_reference", step=step, actor_step=vmix_reference.step))
                sp = parts[0]  # the self-play loader comes first
                weight = sp["policy_weight"].to(device) * legacy.to(device)
                targets, legal_actions = sp["policy_target"].to(device), sp["legal_actions"].to(device)
                searched = sp["searched_action"].to(device)
                if args.policy_vmix_match_step:
                    # Each row is re-completed with the prior of the actor that played it, if that actor is loaded.
                    steps, active = row_steps.to(device), weight > 0
                    matched, changed = torch.zeros_like(active), weight.new_zeros(())
                    for actor_step, actor in vmix_reference.models.items():
                        rows = steps == actor_step
                        if not bool((rows & active).any()):
                            continue
                        targets, share = vmix_targets(targets, reference_policy(actor, sp, device), legal_actions,
                                                      weight * rows, args.policy_vmix_simulations,
                                                      searched_action=searched)
                        changed = changed + share * (rows & active).sum()
                        matched |= rows & active
                    vmix_matched = matched.sum() / active.sum().clamp_min(1)
                    vmix_share = changed / active.sum().clamp_min(1)
                else:
                    targets, vmix_share = vmix_targets(
                        targets, reference_policy(vmix_reference.model, sp, device), legal_actions, weight,
                        args.policy_vmix_simulations, searched_action=searched)
                sp["policy_target"] = targets.cpu()
        surprise = None
        if surprise_reference is not None:
            sp = parts[0]  # the self-play loader comes first
            weights, surprise = surprise_weights(
                sp["policy_target"].to(device), reference_policy(surprise_reference, sp, device),
                sp["legal_actions"].to(device), sp["policy_weight"].to(device), args.policy_surprise_weight)
            sp["policy_weight"] = weights.cpu()
        if selfplay_rows:
            # Legacy v_mix and surprise weights depend on the actor's actual (unreflected) prior.
            reflect_selfplay_batch(parts[0], args.selfplay_reflection_probability, seed=args.seed, rank=rank, step=step)
            parts[0].pop("searched_action")
        batch = parts[0] if len(parts) == 1 else merge(*parts)
        rate = learning_rate(step - start_step, args)
        for group in optimizer.param_groups:
            group["lr"] = rate * group.get("lr_scale", 1.0)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            heads = network(distill.model_input(batch, device), packed_policy=True, include_outcome=True,
                            include_auxiliary=config.auxiliary, include_threat=config.threat)
        teacher = reference_outcome(reference, parts[0], device) if reference is not None else None
        loss, outcome, extra = weighted_loss(
            heads[:3], batch, device, args.label_smoothing, args.outcome_weight, args.shaped_weight,
            reference_outcome=teacher, reference_weight=args.value_reference_weight)
        if surprise is not None:
            extra["policy_surprise_kl"] = surprise
        if vmix_share is not None:
            extra["policy_vmix_share"] = vmix_share
        if vmix_matched is not None:
            extra["policy_vmix_matched"] = vmix_matched
        if config.auxiliary:
            # Heads loaded from a checkpoint stay in the graph even at zero weight, so every rank uses every parameter.
            opponent, moves_left = auxiliary_losses(*heads[3:5], batch, device)
            loss = loss + args.opponent_policy_weight * opponent + args.moves_left_weight * moves_left
            extra.update(opponent_policy=opponent.detach(), moves_left=moves_left.detach())
        if config.threat:
            threat = threat_loss(heads[-1], batch, device)
            loss = loss + args.threat_weight * threat
            extra.update(threat=threat.detach())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
        optimizer.step()
        step += 1
        consumed += global_selfplay_rows
        window_steps += 1
        for name, value in dict(extra, loss=loss, outcome=outcome, grad_norm=grad_norm).items():
            sums[name] = sums.get(name, 0.0) + value.detach()
        if step % args.log_every == 0:
            values = torch.stack([sums[name] for name in sorted(sums)]) / window_steps
            if distributed:
                dist.all_reduce(values)
                values /= world_size
            elapsed = time.monotonic() - window_start
            if rank == 0 and selfplay_rows:
                generated = replay()
            record(dict(event="train", step=step, selfplay_generated=generated, selfplay_consumed=consumed,
                        generated_rows_per_second=round((generated - window_generated) / max(elapsed, 1e-6), 1),
                        consumed_rows_per_second=round(window_steps * global_selfplay_rows / max(elapsed, 1e-6), 1),
                        reuse=round(consumed / max(1, generated), 2), waited_seconds=round(waited),
                        **(dict(recent_reuse=round(recent_reuse(consumed, generated, recent_base), 3))
                           if args.recent_reuse is not None and recent_base is not None else {}),
                        positions_per_second=round(window_steps * args.batch / max(1e-6, elapsed - waited)),
                        **{name: round(float(value), 5) for name, value in zip(sorted(sums), values)}))
            sums, window_start, window_steps, waited = {}, time.monotonic(), 0, 0.0
            window_generated = generated
        if step < args.steps and step % args.publish_every == 0:
            publish()
            if distributed:
                dist.barrier()
    publish(final=True)
    record(dict(event="stop", step=step))
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selfplay", nargs="+", required=True, help="self-play shard directories")
    parser.add_argument("--jqe", nargs="*", default=[], help="jqe_data directories")
    parser.add_argument("--out", type=Path, required=True, help="learner directory; workers read its last.pt")
    parser.add_argument("--init", help="weights for a new learner, e.g. a distilled checkpoint")
    parser.add_argument("--init-step", action="store_true",
                        help="a new learner continues the step count of --init (warmup still starts at zero)")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--selfplay-value-target", choices=("mix", "n-step", "lambda"), default="mix")
    parser.add_argument("--value-n-step", type=int, default=8)
    parser.add_argument("--value-lambda", type=float, default=0.8)
    parser.add_argument("--value-full-only", action="store_true", help="bootstrap TD at full roots before the endpoint")
    parser.add_argument("--root-draw-fractions", type=Path, help="JSON 2x3 array (fast/full x early/middle/late)")
    parser.add_argument("--value-root", choices=("mean", "improved"), default="mean",
                        help="root value the targets bootstrap from: the search's visit-weighted mean Q, or the "
                             "improved policy's expected Q")
    parser.add_argument("--value-luck-correction", action="store_true",
                        help="lambda targets: replace each realised reveal by the search's expectation of the move")
    parser.add_argument("--value-reference", type=Path, help="frozen checkpoint for self-play outcome KL")
    parser.add_argument("--value-reference-weight", type=float, default=0.0)
    parser.add_argument("--selfplay-reflection-probability", type=float, default=0.0,
                        help="probability of reflecting each self-play training row across the board's files")
    parser.add_argument("--fast-policy-weight", type=float, default=0.0,
                        help="relative policy loss weight per native v2+ fast-search row (full rows have weight 1)")
    parser.add_argument("--jqe-policy-weight", type=float, default=1.0,
                        help="policy loss weight per jqe row (full self-play rows have weight 1)")
    parser.add_argument("--jqe-value-weight", type=float, default=1.0, help="relative value loss weight per jqe row")
    parser.add_argument("--policy-surprise-weight", type=float, default=0.0,
                        help="KataGo policy surprise weighting: share of each active self-play row's policy weight "
                             "set proportional to KL(search target || actor prior); 0 disables it")
    parser.add_argument("--policy-surprise-reference", type=Path,
                        help="frozen actor checkpoint whose policy is the search prior (default --init)")
    parser.add_argument("--policy-vmix-reference", type=Path,
                        help="actor checkpoint of the replay; its prior re-completes the self-play policy targets "
                             "with v_mix instead of the raw root value (Gumbel MuZero completed Q)")
    parser.add_argument("--policy-vmix-match-step", action="store_true",
                        help="re-complete only rows whose actor step equals the reference's step; a live actor file "
                             "as --policy-vmix-reference is re-read when replaced")
    parser.add_argument("--policy-vmix-extra-reference", type=Path, nargs="*", default=[],
                        help="older actor checkpoints whose rows may still be in the window (with --policy-vmix-match-step)")
    parser.add_argument("--policy-vmix-simulations", type=int, default=96,
                        help="root simulations N of the actor's full search (v_mix weighs v_hat by 1 / (1 + N))")
    parser.add_argument("--recent-reuse", type=float,
                        help="wait whenever self-play rows consumed since this learner run started exceed this "
                             "multiple of the positions generated since then (plus --recent-reuse-allowance)")
    parser.add_argument("--recent-reuse-allowance", type=float, default=0.0,
                        help="self-play rows the learner may consume before new positions arrive (the window on disk)")
    parser.add_argument("--min-target-version", type=int, default=1,
                        help="train only on self-play rows whose policy target has at least this version "
                             f"({POLICY_TARGET_VERSION}: native v_mix targets)")
    parser.add_argument("--final-lr-fraction", type=float,
                        help="cosine-decay the learning rate after warmup to this share of --lr at --steps "
                             "(default: constant)")
    parser.add_argument("--stale-seconds", type=float, default=900,
                        help="drop workers whose newest shard is this much older than any worker's newest; "
                             "inf keeps every worker's shards in the window")
    parser.add_argument("--window-refresh-seconds", type=float, default=60,
                        help="how often each loader lists the self-play shards")
    parser.add_argument("--attention-bias", type=int, default=0,
                        help="graft a zero-initialised geometric attention bias of this hidden width onto --init")
    parser.add_argument("--attention-bias-lr-scale", type=float, default=1.0,
                        help="learning-rate multiplier for the attention-bias parameters")
    parser.add_argument("--opponent-policy-weight", type=float, default=0.0,
                        help="loss weight of the opponent's next move (KataGo uses .15); grafts the auxiliary heads")
    parser.add_argument("--moves-left-weight", type=float, default=0.0,
                        help="loss weight of the plies-left Huber loss; grafts the auxiliary heads")
    parser.add_argument("--threat-weight", type=float, default=0.0,
                        help="loss weight of the per-square capture head (captured within 8 plies); grafts the head")
    parser.add_argument("--auxiliary-lr-scale", type=float, default=1.0,
                        help="learning-rate multiplier for the auxiliary heads")
    parser.add_argument("--selfplay-val-manifest", type=Path,
                        help="JSON list of fixed self-play shards; reserve their workers from replay")
    parser.add_argument("--selfplay-val-positions", type=int,
                        help="sample size for fixed non-capped validation positions (default 16384)")
    for name, value in dict(batch=4096, steps=10_000_000, warmup_steps=500, loader_workers=8, shards_per_group=16,
                            window_shards=4000, min_positions=500_000, log_every=50, publish_every=250,
                            snapshot_every=2500, val_positions=65_536, seed=1).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=value)
    for name, value in dict(lr=2e-4, weight_decay=0.05, grad_norm=1.0, label_smoothing=0.0, jqe_fraction=0.5,
                            selfplay_value_weight=1.0,
                            score_weight=0.7, result_weight=0.75, outcome_weight=1.0, shaped_weight=0.25, reuse=4.0,
                            hours=1000.0).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=value)
    args = parser.parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.batch % world_size or not 0 <= args.jqe_fraction <= 1 or (args.jqe_fraction and not args.jqe):
        parser.error("the batch must split across ranks; a jqe fraction needs --jqe directories")
    if not (math.isfinite(args.threat_weight) and args.threat_weight >= 0) or (
            args.threat_weight and (args.jqe_fraction or args.selfplay_reflection_probability)):
        parser.error("--threat-weight must be nonnegative and needs self-play only rows without reflection")
    try:
        draw_fractions = (json.loads(args.root_draw_fractions.read_text(encoding="utf-8"))
                          if args.root_draw_fractions is not None else None)
        config = ValueTargets(args.selfplay_value_target, args.result_weight, args.value_n_step,
                              args.value_lambda, args.value_full_only, draw_fractions,
                              root_value=args.value_root, luck_correction=args.value_luck_correction)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    args.value_targets = config if config.mode != "mix" or draw_fractions is not None else None
    if not 0 <= args.selfplay_reflection_probability <= 1:
        parser.error("--selfplay-reflection-probability must be in [0, 1]")
    weights = (args.fast_policy_weight, args.jqe_policy_weight, args.selfplay_value_weight, args.jqe_value_weight,
               args.value_reference_weight)
    if not all(math.isfinite(weight) and weight >= 0 for weight in weights):
        parser.error("policy and value weights must be finite and non-negative")
    if args.value_reference_weight and (
        args.value_reference is None or not round(args.batch / world_size * (1 - args.jqe_fraction))
    ):
        parser.error("a reference weight needs --value-reference and self-play rows")
    if not (math.isfinite(args.policy_surprise_weight) and 0 <= args.policy_surprise_weight <= 1):
        parser.error("--policy-surprise-weight must be in [0, 1]")
    if args.policy_surprise_weight and (
        not round(args.batch / world_size * (1 - args.jqe_fraction))
        or (args.policy_surprise_reference is None and not args.init)
    ):
        parser.error("policy surprise weighting needs self-play rows and --policy-surprise-reference or --init")
    if args.policy_vmix_reference is not None and (
        args.policy_vmix_simulations < 1 or not round(args.batch / world_size * (1 - args.jqe_fraction))
    ):
        parser.error("v_mix targets need self-play rows and a positive simulation count")
    if args.policy_vmix_match_step and args.policy_vmix_reference is None:
        parser.error("--policy-vmix-match-step needs --policy-vmix-reference")
    if args.recent_reuse is not None and not (args.recent_reuse > 0 and args.recent_reuse_allowance >= 0):
        parser.error("--recent-reuse must be positive and its allowance non-negative")
    if not 1 <= args.min_target_version <= POLICY_TARGET_VERSION:
        parser.error(f"--min-target-version must be in [1, {POLICY_TARGET_VERSION}]")
    if args.final_lr_fraction is not None and not 0 <= args.final_lr_fraction <= 1:
        parser.error("--final-lr-fraction must be in [0, 1]")
    if not (args.stale_seconds > 0 and args.window_refresh_seconds > 0):
        parser.error("--stale-seconds and --window-refresh-seconds must be positive")
    if args.attention_bias < 0 or not (math.isfinite(args.attention_bias_lr_scale) and args.attention_bias_lr_scale > 0):
        parser.error("--attention-bias must be nonnegative and its learning-rate scale positive")
    if not all(math.isfinite(value) and value >= 0 for value in (args.opponent_policy_weight, args.moves_left_weight)):
        parser.error("auxiliary loss weights must be finite and non-negative")
    if not (math.isfinite(args.auxiliary_lr_scale) and args.auxiliary_lr_scale > 0):
        parser.error("--auxiliary-lr-scale must be positive")
    if not (args.out / "learner.pt").exists() and not args.init:
        parser.error("a new learner needs --init")
    if args.publish_every < 1 or args.snapshot_every % args.publish_every:
        parser.error("snapshots must fall on publications")
    if args.selfplay_val_positions is not None and args.selfplay_val_positions < 1:
        parser.error("--selfplay-val-positions must be positive")
    return args


def main(argv=None) -> int:
    train(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
