"""Reanalyse replay shards: search their positions again with the current actor (MuZero Reanalyse).

Each pass picks one self-play shard whose rows came from an actor at least ``--min-age-steps`` older than the
current one, replays every game from its deal seed and recorded moves, and searches each stored position again
with the self-play settings (full rows with the full budget, fast rows with the fast budget). The output shard is
the input shard with only the search fields replaced: ``policy``, ``visits``, ``action_q``, ``root_value``,
``checkpoint_step`` and ``actor_id``. The played moves, results and encodings stay, so value targets are rebuilt
from fresh root values along the same games, and the learner reads the shard like any other.

  python -m jieqi_rl.replay_reanalysis --actor RUN/actors/last.pt --replay RUN/selfplay --worker 900
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from .fast_search import POLICY_TARGET_VERSION, FastEngine, FastGame, SearchConfig, _library_path, _load_library
from .learner import newest_shards
from .selfplay import _load_checkpoint, encoded_search_predictions

SEARCHED = ("policy", "visits", "action_q", "root_value", "checkpoint_step", "actor_id")


def _setup_from_truth(truth: str):
    from .selfplay import setup_from_truth
    return setup_from_truth(truth)


def _drain(engine: FastEngine, model, device, pending: dict[int, int], results: dict[int, object]) -> None:
    """Finish every queued search; ``pending`` maps engine IDs to shard rows."""
    while batch := engine.request():
        engine.respond(*encoded_search_predictions(model, batch, device))
    while (report := engine.harvest_search()) is not None:
        results[pending.pop(report.game_id)] = report.result
    if pending:
        raise RuntimeError(f"{len(pending)} searches did not finish")


def reanalyse(arrays: dict[str, np.ndarray], model, device, full: SearchConfig, fast: SearchConfig,
              capacity: int, seed: int) -> dict[str, np.ndarray]:
    """Search every stored row again; returns the replacement search fields."""
    rows = len(arrays["ply"])
    results: dict[int, object] = {}
    engines = (FastEngine(fast, capacity=capacity, seed=seed, selfplay=False),
               FastEngine(full, capacity=capacity, seed=seed + 1, selfplay=False))
    pending: tuple[dict[int, int], dict[int, int]] = ({}, {})
    try:
        order = np.lexsort((arrays["ply"], arrays["game"]))
        offsets = arrays["game_action_offsets"]
        for game_index in np.unique(arrays["game"]):
            game_rows = order[arrays["game"][order] == game_index]
            moves = arrays["game_actions"][offsets[game_index]:offsets[game_index + 1]]
            setup = arrays["game_setup"][game_index] if "game_setup" in arrays else b""
            game = FastGame(_setup_from_truth(setup.decode("ascii")) if len(setup) else int(arrays["game_seed"][game_index]))
            try:
                ply = 0
                for row in game_rows:
                    while ply < arrays["ply"][row]:
                        game.step(int(moves[ply]))
                        ply += 1
                    kind = int(bool(arrays["full"][row]))
                    if len(pending[kind]) >= capacity:
                        _drain(engines[kind], model, device, pending[kind], results)
                    pending[kind][engines[kind].add_search(game)] = int(row)
            finally:
                game.close()
        for kind in (0, 1):
            _drain(engines[kind], model, device, pending[kind], results)
    finally:
        for engine in engines:
            engine.close()
    if len(results) != rows:
        raise RuntimeError(f"searched {len(results)} of {rows} rows")
    legal, legal_offsets = arrays["legal"], arrays["legal_offsets"]
    policy = np.zeros(len(legal), np.float32)
    visits = np.zeros(len(legal), np.int64)
    action_q = np.full(len(legal), np.nan, np.float32)
    root_value = np.zeros(rows, np.float32)
    for row, result in results.items():
        start, end = legal_offsets[row], legal_offsets[row + 1]
        slot = {int(action): start + index for index, action in enumerate(legal[start:end])}
        if len(slot) != len(result.actions) or any(int(action) not in slot for action in result.actions):
            raise ValueError(f"row {row}: replayed legal moves differ from the stored ones")
        for action, p, n, q in zip(result.actions, result.policy, result.visits, result.action_q):
            index = slot[int(action)]
            policy[index], visits[index] = p, n
            action_q[index] = np.nan if q is None else q
        root_value[row] = result.value  # the native result already reports a proven value
    return dict(policy=policy.astype(np.float16), visits=visits.astype(np.uint16),
                action_q=action_q.astype(np.float16), root_value=root_value.astype(np.float16))


def _candidates(replay: Path, window: int) -> list[Path]:
    """The learner's window, without reanalysed shards (each source is searched once, from self-play)."""
    return [path for path in newest_shards([replay], window) if not path.parent.name.startswith("worker-ra")]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True, help="live actor checkpoint, reloaded when replaced")
    parser.add_argument("--replay", type=Path, required=True, help="self-play directory with worker-*/ shards")
    parser.add_argument("--worker", type=int, required=True, help="output goes to REPLAY/worker-raNNN")
    parser.add_argument("--workers", type=int, default=1,
                        help="reanalysis workers in total; each takes the sources whose path hash matches its number")
    parser.add_argument("--window", type=int, default=3000, help="pick among the newest shards, as the learner")
    parser.add_argument("--min-age-steps", type=int, default=10000,
                        help="only shards whose newest actor is at least this many learner steps older")
    parser.add_argument("--simulations", type=int, default=192)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--fast-simulations", type=int, default=32)
    parser.add_argument("--fast-candidates", type=int, default=4)
    parser.add_argument("--c-scale", type=float, default=0.45)
    parser.add_argument("--gumbel-scale", type=float, default=0.35)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--capacity", type=int, default=1024, help="concurrent searches per engine")
    parser.add_argument("--stratified-reveals", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stratified-captures", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--capture-revisits-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shards", type=int, help="stop after this many shards")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--paired-private-histories", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tree-keys", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--fpu-reduction", type=float, default=-1.0)
    parser.add_argument("--value-offset", type=float, default=0.0)
    args = parser.parse_args(argv)
    if max(args.simulations, args.fast_simulations) >= 65536:
        parser.error("shards store root visits as uint16")
    device = torch.device(args.device)
    _load_library(_library_path())
    full = SearchConfig(simulations=args.simulations, candidates=args.candidates, c_scale=args.c_scale,
                        gumbel_scale=args.gumbel_scale, batch_size=args.batch_size,
                        stratified_reveals=args.stratified_reveals, stratified_captures=args.stratified_captures,
                        capture_revisits_only=args.capture_revisits_only, paired_private_histories=args.paired_private_histories,
                        tree_keys=args.tree_keys, fpu_reduction=args.fpu_reduction, value_offset=args.value_offset)
    fast = SearchConfig(simulations=args.fast_simulations, candidates=args.fast_candidates, c_scale=args.c_scale,
                        gumbel_scale=args.gumbel_scale, batch_size=args.batch_size,
                        stratified_reveals=args.stratified_reveals, stratified_captures=args.stratified_captures,
                        capture_revisits_only=args.capture_revisits_only, paired_private_histories=args.paired_private_histories,
                        tree_keys=args.tree_keys, fpu_reduction=args.fpu_reduction, value_offset=args.value_offset)
    out = args.replay / f"worker-ra{args.worker:03d}"
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / "sources.txt"
    done = set(done_path.read_text(encoding="utf-8").split()) if done_path.exists() else set()
    shard = max((int(path.stem[6:]) for path in out.glob("shard-*.npz") if path.stem[6:].isdigit()), default=-1) + 1
    rng = random.Random(args.seed * 7919 + shard)
    checkpoint = None
    written = 0
    while args.shards is None or written < args.shards:
        checkpoint = _load_checkpoint(args.actor, device, checkpoint)
        if checkpoint.step is None:
            raise ValueError("the actor checkpoint has no step")
        eligible = []
        candidates = [path for path in _candidates(args.replay, args.window) if str(path) not in done
                      and zlib.crc32(str(path).encode()) % args.workers == args.worker % args.workers]
        rng.shuffle(candidates)
        for path in candidates:
            try:
                meta = json.loads(str(np.load(path, allow_pickle=False)["meta"]))
            except (OSError, ValueError, KeyError):
                continue  # a shard being replaced or deleted
            newest = meta.get("checkpoint_step_max", meta.get("checkpoint_step"))
            if newest is not None and 0 <= newest <= checkpoint.step - args.min_age_steps:
                eligible.append(path)
            if eligible:
                break
        if not eligible:
            time.sleep(60)
            continue
        source = rng.choice(eligible)
        started = time.monotonic()
        with np.load(source, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        meta = json.loads(str(arrays["meta"]))
        if int(arrays.get("policy_target_version", 1)) != POLICY_TARGET_VERSION:
            done.add(str(source))
            continue
        searched = reanalyse(arrays, checkpoint.model, device, full, fast, args.capacity,
                             seed=rng.randrange(2**62))
        arrays.update(searched)
        arrays["checkpoint_step"] = np.full(len(arrays["ply"]), checkpoint.step, np.int32)
        arrays["actor_id"] = np.full(len(arrays["ply"]), checkpoint.actor_id, np.int64)
        arrays["meta"] = np.array(json.dumps(dict(
            meta, checkpoint_step=checkpoint.step, checkpoint_step_min=checkpoint.step,
            checkpoint_step_max=checkpoint.step, checkpoint_mtime_ns=checkpoint.mtime_ns, shard=shard,
            worker=f"ra{args.worker:03d}", reanalysed_from=str(source),
            reanalysis=dict(simulations=args.simulations, candidates=args.candidates,
                            fast_simulations=args.fast_simulations, fast_candidates=args.fast_candidates,
                            c_scale=args.c_scale, gumbel_scale=args.gumbel_scale,
                            stratified_reveals=args.stratified_reveals, stratified_captures=args.stratified_captures,
                        capture_revisits_only=args.capture_revisits_only, paired_private_histories=args.paired_private_histories,
                        tree_keys=args.tree_keys, fpu_reduction=args.fpu_reduction, value_offset=args.value_offset))))
        path = out / f"shard-{shard:06d}.npz"
        temporary = path.with_name(path.name + ".partial")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
        done.add(str(source))
        with done_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{source}\n")
        old = json.loads(str(np.load(source, allow_pickle=False)["meta"])).get("checkpoint_step_max")
        print(json.dumps(dict(event="reanalysed", shard=shard, source=str(source), rows=len(arrays["ply"]),
                              source_step=old, actor_step=checkpoint.step,
                              seconds=round(time.monotonic() - started, 1))), flush=True)
        shard += 1
        written += 1


if __name__ == "__main__":
    main()
