"""Immutable, portable AlphaZero collection shards for file-backed actors."""

from __future__ import annotations

import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Sequence
from zipfile import BadZipFile

import numpy as np

from .critic_labels import MATERIAL_HORIZONS, TACTICAL_WIDTH, CriticAuxTarget
from .model import ACTIONS, EVENT_BYTES, GLOBAL_FEATURES, HISTORY_LENGTH, SQUARES, EncodedObservation
from .ppo import ActionQTarget, Decision, Sample, SearchTarget

_BASE_VERSION = 1
_ACTION_Q_VERSION = 2
_CRITIC_VERSION = 3
# Version 4 always writes the Q and critic layouts so the training labels have one schema.
_LABEL_VERSION = 4
_SHARD_NAME = re.compile(r"iteration-(\d{8,})-shard-(\d{8,})\.npz")
# Observation bytes are compact; use little-endian numeric fields for interchange.
_ARRAYS = {
    "board": ("u1", (SQUARES,)),
    "globals": ("<f4", (GLOBAL_FEATURES,)),
    "turn": ("?", ()),
    "history": ("u1", (EVENT_BYTES,)),
    "legal": ("<i2", ()),
    "search_slots": ("<i2", ()),
    "search_probabilities": ("<f8", ()),
    "action": ("<i2", ()),
    "decision": ("<f8", (4,)),  # Log probability, value, potential, advantage.
    "outcome_log_probs": ("<f8", (3,)),
    "has_outcome": ("?", ()),
    "search_confidence": ("<f8", ()),
    "target": ("<f8", (3,)),
    "result": ("i1", ()),
}
_RAGGED = ("history", "legal", "search_slots")
_FIELDS = set(_ARRAYS) | {"metadata", *(f"{name}_offsets" for name in _RAGGED)}
_Q_ARRAYS = {"action_q_slots": ("<i2", ()), "action_q_values": ("<f8", ()), "action_q_visits": ("<i8", ())}
_Q_FIELDS = _FIELDS | set(_Q_ARRAYS) | {"action_q_slots_offsets"}
# NaN denotes an unavailable target; finite floats preserve label precision.
_CRITIC_ARRAYS = {"critic_tactical": ("<f8", (TACTICAL_WIDTH,)),
                  "critic_material": ("<f8", (len(MATERIAL_HORIZONS),))}
_LABEL_ARRAYS = {"full_search": ("?", ()), "value_label": ("?", ())}
_VERSION_FIELDS = {
    _BASE_VERSION: _FIELDS, _ACTION_Q_VERSION: _Q_FIELDS, _CRITIC_VERSION: _Q_FIELDS | set(_CRITIC_ARRAYS),
    _LABEL_VERSION: _Q_FIELDS | set(_CRITIC_ARRAYS) | set(_LABEL_ARRAYS),
}


def _filename(iteration: int, shard_id: int) -> str:
    if type(iteration) is not int or iteration < 0 or type(shard_id) is not int or shard_id < 0:
        raise ValueError("iteration and shard ID must be nonnegative integers")
    return f"iteration-{iteration:08d}-shard-{shard_id:08d}.npz"


def _shard_files(directory: str | Path):
    try:
        entries = list(Path(directory).iterdir())
    except FileNotFoundError:
        return
    for path in entries:
        match = _SHARD_NAME.fullmatch(path.name)
        if match:
            iteration, shard_id = map(int, match.groups())
            if _filename(iteration, shard_id) == path.name and path.is_file():
                yield path, iteration, shard_id


def ready_shards(directory: str | Path, iteration: int) -> list[int]:
    """List committed shard IDs for this iteration, in stable order."""
    _filename(iteration, 0)  # Validate even when the directory is absent.
    return sorted(shard_id for _, step, shard_id in _shard_files(directory) if step == iteration)


def prune_actor_shards(directory: str | Path, through_iteration: int) -> int:
    """Remove actor shards for iterations already durably saved by the learner."""
    _filename(through_iteration, 0)
    removed = 0
    for path, iteration, _ in _shard_files(directory):
        if iteration <= through_iteration:
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            removed += 1
    return removed


def _score_counts(scores) -> dict[int, list[int]]:
    counts = {}
    for pair in scores:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("invalid actor shard score entry")
        key, row = pair
        if type(key) is not int or key < 0 or key in counts:
            raise ValueError("invalid or duplicate actor shard score key")
        if not isinstance(row, (list, tuple)) or len(row) != 3 or any(type(count) is not int or count < 0 for count in row):
            raise ValueError("actor shard scores must be nonnegative integer W/D/L counts")
        counts[key] = list(row)
    return counts


def _stat_values(stats) -> list[float]:
    if not isinstance(stats, (list, tuple)) or not stats:
        raise ValueError("actor shard must contain collection statistics")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
           or not isfinite(value) for value in stats):
        raise ValueError("actor shard statistics must be finite numbers")
    return list(map(float, stats))


def _packed_rows(rows, dtype: str, tail: tuple, sizes: np.ndarray) -> np.ndarray:
    arrays = [np.asarray(row, dtype=dtype).reshape((size, *tail)) for row, size in zip(rows, sizes, strict=True)]
    return np.concatenate(arrays, axis=0)


def _encode(iteration, shard_id, samples: Sequence[Sample], scores, stats) -> dict[str, np.ndarray]:
    counts = _score_counts(scores.items())
    stats = _stat_values(stats)
    decisions = [sample.decision for sample in samples]
    encoded = [decision.encoded for decision in decisions]
    search = [decision.search_target for decision in decisions]
    action_q = [decision.action_q_target for decision in decisions]
    critic = [sample.critic_aux for sample in samples]
    outcomes = [decision.outcome_log_probs for decision in decisions]
    if any(sample.policy_only for sample in samples):
        raise ValueError("actor shards require original collection samples")
    if any(sample.result not in (-1, 0, 1) for sample in samples):
        raise ValueError("actor shard rules result must be -1, 0, or 1")
    for row, decision, target, q_target in zip(encoded, decisions, search, action_q, strict=True):
        legal = row.legal_actions.tolist()
        if not 0 <= decision.action < ACTIONS or decision.action not in legal or len(set(legal)) != len(legal):
            raise ValueError("actor shard action is not in its unique legal slots")
        if target is not None and max(target.slots) >= len(legal):
            raise ValueError("actor shard search target is outside its legal slots")
        if q_target is not None and max(q_target.slots) >= len(legal):
            raise ValueError("actor shard action Q target is outside its legal slots")
    arrays = {
        "board": [row.board for row in encoded],
        "globals": [row.global_features for row in encoded],
        "turn": [row.black_to_move for row in encoded],
        "action": [decision.action for decision in decisions],
        "decision": [(decision.log_prob, decision.value, decision.potential, sample.advantage)
                     for decision, sample in zip(decisions, samples, strict=True)],
        "outcome_log_probs": [outcome if outcome is not None else (0.0, 0.0, 0.0) for outcome in outcomes],
        "has_outcome": [outcome is not None for outcome in outcomes],
        "search_confidence": [target.confidence if target is not None else 0.0 for target in search],
        "target": [sample.target for sample in samples],
        "result": [sample.result for sample in samples],
    }
    data = {name: np.asarray(array, dtype=_ARRAYS[name][0]) for name, array in arrays.items()}
    ragged = {
        "history": [row.history for row in encoded],
        "legal": [row.legal_actions for row in encoded],
        "search_slots": [target.slots if target is not None else () for target in search],
    }
    version = _LABEL_VERSION
    ragged["action_q_slots"] = [target.slots if target is not None else () for target in action_q]
    data["full_search"] = np.asarray([decision.full_search for decision in decisions], dtype="?")
    data["value_label"] = np.asarray([sample.value_label for sample in samples], dtype="?")
    for name, (dtype, (width,)) in _CRITIC_ARRAYS.items():
        attribute = name.removeprefix("critic_")
        data[name] = np.asarray([
            getattr(target, attribute) if target is not None else (None,) * width for target in critic
        ], dtype=dtype)
    for name, rows in ragged.items():
        dtype, tail = (_ARRAYS | _Q_ARRAYS)[name]
        sizes = np.asarray([len(row) for row in rows], dtype="<i8")
        offsets = np.empty(len(sizes) + 1, dtype="<i8")
        offsets[0] = 0
        np.cumsum(sizes, out=offsets[1:])
        data[name] = _packed_rows(rows, dtype, tail, sizes)
        data[f"{name}_offsets"] = offsets
        if name == "search_slots":
            data["search_probabilities"] = _packed_rows(
                [target.probabilities if target is not None else () for target in search], "<f8", (), sizes,
            )
        elif name == "action_q_slots":
            data["action_q_values"] = _packed_rows(
                [target.values if target is not None else () for target in action_q], "<f8", (), sizes,
            )
            data["action_q_visits"] = _packed_rows(
                [target.visits if target is not None else () for target in action_q], "<i8", (), sizes,
            )

    info = dict(version=version, iteration=iteration, shard_id=shard_id, samples=len(samples),
                scores=list(counts.items()), stats=stats)
    metadata = json.dumps(info, allow_nan=False, separators=(",", ":")).encode("utf-8")
    data["metadata"] = np.frombuffer(metadata, dtype="u1")
    return data


def publish_shard(
    directory: str | Path, iteration: int, shard_id: int, samples: Sequence[Sample],
    scores: dict[int, list[int]], stats: Sequence[float],
) -> bool:
    """Write a cohort once. Return False if another actor already published it."""
    path = Path(directory) / _filename(iteration, shard_id)
    if path.exists():
        return False
    if not samples:
        raise ValueError("an actor shard must contain at least one sample")
    data = _encode(iteration, shard_id, samples, scores, stats)
    _validate_arrays(data, len(samples))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
                                delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            # link is atomic and cannot overwrite an existing name, unlike replace.
            os.link(temporary, path)
        except FileExistsError:
            return False
        return True
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _offsets(data, name: str, size: int, limit: int) -> np.ndarray:
    offsets = data[f"{name}_offsets"]
    if offsets.dtype != np.dtype("<i8") or offsets.shape != (size + 1,):
        raise ValueError(f"invalid {name} offsets")
    if offsets[0] != 0 or offsets[-1] != len(data[name]):
        raise ValueError(f"{name} does not match offsets")
    differences = np.diff(offsets)
    if np.any(differences < 0) or np.any(differences > limit):
        raise ValueError(f"invalid {name} row lengths")
    return differences


def _validate_arrays(data, count: int) -> None:
    has_q = "action_q_slots" in data
    arrays = _ARRAYS | _Q_ARRAYS if has_q else _ARRAYS
    has_critic = "critic_tactical" in data
    if has_critic:
        arrays = arrays | _CRITIC_ARRAYS
    if "full_search" in data:
        arrays = arrays | _LABEL_ARRAYS
    for name, (dtype, tail) in arrays.items():
        array = data[name]
        variable = name in (*_RAGGED, "search_probabilities") or name in _Q_ARRAYS
        if (array.dtype != np.dtype(dtype) or array.ndim != 1 + len(tail)
                or array.shape[1:] != tail or (not variable and len(array) != count)):
            raise ValueError(f"invalid actor shard array {name}")
    _offsets(data, "history", count, HISTORY_LENGTH)
    legal_lengths = _offsets(data, "legal", count, ACTIONS)
    search_lengths = _offsets(data, "search_slots", count, ACTIONS)
    if np.any(legal_lengths == 0) or np.any(search_lengths > legal_lengths):
        raise ValueError("invalid actor shard legal/search lengths")
    if len(data["search_slots"]) != len(data["search_probabilities"]):
        raise ValueError("actor shard search arrays must have equal length")
    if has_q:
        q_lengths = _offsets(data, "action_q_slots", count, ACTIONS)
        if (np.any(q_lengths > legal_lengths)
                or not len(data["action_q_slots"]) == len(data["action_q_values"]) == len(data["action_q_visits"])):
            raise ValueError("invalid actor shard action Q lengths")
    if has_critic:
        tactical, material = data["critic_tactical"], data["critic_material"]
        if not (np.isnan(tactical) | (tactical == 0) | (tactical == 1)).all():
            raise ValueError("invalid actor shard critic tactical targets")
        if not (np.isnan(material) | ((material >= -1) & (material <= 1))).all():
            raise ValueError("invalid actor shard critic material targets")
    if np.any(data["board"] > 26):
        raise ValueError("invalid board piece embedding ID")
    if np.any(data["history"] > np.array([89, 89, 1, 7, 8, 1], dtype="u1")):
        raise ValueError("invalid actor shard history event")
    for name in ("legal", "action"):
        if np.any(data[name] < 0) or np.any(data[name] >= ACTIONS):
            raise ValueError(f"invalid actor shard {name} IDs")
    for name in ("globals", "decision", "outcome_log_probs", "search_confidence", "search_probabilities", "target"):
        if not np.isfinite(data[name]).all():
            raise ValueError(f"nonfinite actor shard array {name}")
    if np.any(data["target"] < 0) or not np.allclose(data["target"].sum(axis=1), 1.0, rtol=1e-6, atol=0):
        raise ValueError("actor shard utility targets must be probability distributions")
    if np.any(np.abs(data["result"].astype("i2")) > 1):
        raise ValueError("actor shard rules result must be -1, 0, or 1")


def _row(data, name: str, index: int, *, offset_name: str | None = None) -> np.ndarray:
    offsets = data[f"{offset_name or name}_offsets"]
    return data[name][offsets[index]:offsets[index + 1]]


def _critic_target(data, index: int) -> CriticAuxTarget | None:
    if "critic_tactical" not in data:
        return None
    tactical = tuple(None if np.isnan(value) else value for value in data["critic_tactical"][index].tolist())
    material = tuple(None if np.isnan(value) else value for value in data["critic_material"][index].tolist())
    return CriticAuxTarget(tactical, material) if any(value is not None for value in tactical + material) else None


def _decode(data, count: int) -> list[Sample]:
    samples = []
    for index in range(count):
        legal = _row(data, "legal", index)
        action = int(data["action"][index])
        if action not in legal or len(set(legal.tolist())) != len(legal):
            raise ValueError("actor shard action is not in its unique legal slots")
        slot_array = _row(data, "search_slots", index)
        target = None
        if len(slot_array):
            if np.any(slot_array < 0) or np.any(slot_array >= len(legal)):
                raise ValueError("actor shard search target is outside its legal slots")
            target = SearchTarget(
                tuple(slot_array.tolist()),
                tuple(_row(data, "search_probabilities", index, offset_name="search_slots").tolist()),
                float(data["search_confidence"][index]),
            )
        elif data["search_confidence"][index] != 0.0:
            raise ValueError("actor shard has search confidence without a search target")
        encoded = EncodedObservation(
            data["board"][index], data["globals"][index], _row(data, "history", index),
            bool(data["turn"][index]), legal,
        )
        log_prob, value, potential, advantage = data["decision"][index].tolist()
        outcome = tuple(data["outcome_log_probs"][index].tolist()) if data["has_outcome"][index] else None
        q_target = None
        if "action_q_slots" in data and len(q_slots := _row(data, "action_q_slots", index)):
            if np.any(q_slots < 0) or np.any(q_slots >= len(legal)):
                raise ValueError("actor shard action Q target is outside its legal slots")
            q_target = ActionQTarget(
                tuple(q_slots.tolist()),
                tuple(_row(data, "action_q_values", index, offset_name="action_q_slots").tolist()),
                tuple(_row(data, "action_q_visits", index, offset_name="action_q_slots").tolist()),
            )
        # Shards before version 4 carried only full-search rows with valid outcome labels.
        full_search = bool(data["full_search"][index]) if "full_search" in data else True
        value_label = bool(data["value_label"][index]) if "value_label" in data else True
        decision = Decision(encoded, action, log_prob, value, potential, outcome, target, q_target, full_search)
        samples.append(Sample(decision, advantage, tuple(data["target"][index].tolist()), int(data["result"][index]),
                              critic_aux=_critic_target(data, index), value_label=value_label))
    return samples


def load_shard(
    directory: str | Path, iteration: int, shard_id: int,
) -> tuple[list[Sample], dict[int, list[int]], list[float]]:
    """Read one committed shard, verifying schema, round, and sample alignment."""
    path = Path(directory) / _filename(iteration, shard_id)
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "metadata" not in archive.files:
                raise ValueError("unknown or incomplete actor shard schema")
            metadata = archive["metadata"]
            if metadata.dtype != np.dtype("u1") or metadata.ndim != 1:
                raise ValueError("invalid actor shard metadata")
            info = json.loads(metadata.tobytes())
            if (not isinstance(info, dict) or set(info) != {"version", "iteration", "shard_id", "samples", "scores", "stats"}
                    or any(type(info[key]) is not int for key in ("version", "iteration", "shard_id", "samples"))
                    or info["version"] not in _VERSION_FIELDS or (info["iteration"], info["shard_id"]) != (iteration, shard_id)
                    or info["samples"] <= 0 or not isinstance(info["scores"], list)):
                raise ValueError("actor shard version, iteration or ID does not match")
            fields = _VERSION_FIELDS[info["version"]]
            if len(archive.files) != len(fields) or set(archive.files) != fields:
                raise ValueError("unknown or incomplete actor shard schema")
            scores = _score_counts(info["scores"])
            stats = _stat_values(info["stats"])
            data = {name: archive[name] for name in fields - {"metadata"}}
            _validate_arrays(data, info["samples"])
            samples = _decode(data, info["samples"])
    except (ValueError, BadZipFile, EOFError, TypeError) as error:
        raise ValueError(f"Invalid actor shard {path}: {error}") from error
    return samples, scores, stats

