"""Middle-game reanalysis in place (R12-设计.md 4.4b): search a share of the full-search rows at ply >= --min-ply
again with a bigger budget and replace only those rows' search fields (policy, visits, action_q, root_value).

O3 showed that in the middle game a bigger search finds moves AB-JChess also rates better (384 -> 54720 sims:
-9.3 +- 7.7 cp per move), so these rows get better policy targets and root values; the games, moves and other rows
stay as self-play produced them. Shards are rewritten atomically; done shards are listed in DIR/mid-reanalysed.txt.
python scripts/mid_reanalyse.py --checkpoint CKPT --replay DIR [--fraction 0.25] [--min-ply 30] [--simulations 1536]
       [--candidates 16] [--shard-mod K --shard-rest R]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from jieqi_rl.fast_search import FastEngine, FastGame, SearchConfig, _library_path, _load_library
from jieqi_rl.jqe_arena import load_model
from jieqi_rl.replay_reanalysis import _drain
from jieqi_rl.selfplay import setup_from_truth


def reanalyse_rows(arrays, rows: np.ndarray, model, device, config: SearchConfig, capacity: int, seed: int) -> int:
    results, pending = {}, {}
    wanted = set(int(r) for r in rows)
    with FastEngine(config, capacity=capacity, seed=seed, selfplay=False) as engine:
        offsets = arrays["game_action_offsets"]
        order = np.lexsort((arrays["ply"], arrays["game"]))
        for game_index in np.unique(arrays["game"][rows]):
            game_rows = [int(r) for r in order[arrays["game"][order] == game_index] if int(r) in wanted]
            moves = arrays["game_actions"][offsets[game_index]:offsets[game_index + 1]]
            setup = arrays["game_setup"][game_index] if "game_setup" in arrays else b""
            game = FastGame(setup_from_truth(setup.decode("ascii")) if len(setup) else int(arrays["game_seed"][game_index]))
            try:
                ply = 0
                for row in game_rows:
                    while ply < arrays["ply"][row]:
                        game.step(int(moves[ply]))
                        ply += 1
                    if len(pending) >= capacity:
                        _drain(engine, model, device, pending, results)
                    pending[engine.add_search(game)] = row
            finally:
                game.close()
        _drain(engine, model, device, pending, results)
    legal, offsets = arrays["legal"], arrays["legal_offsets"]
    policy = arrays["policy"].astype(np.float32)
    visits = arrays["visits"].astype(np.int64)
    action_q = arrays["action_q"].astype(np.float32)
    root_value = arrays["root_value"].astype(np.float32)
    for row, result in results.items():
        start, end = offsets[row], offsets[row + 1]
        slot = {int(action): start + index for index, action in enumerate(legal[start:end])}
        if len(slot) != len(result.actions) or any(int(a) not in slot for a in result.actions):
            raise ValueError(f"row {row}: replayed legal moves differ from the stored ones")
        for action, p, n, q in zip(result.actions, result.policy, result.visits, result.action_q):
            index = slot[int(action)]
            policy[index], visits[index] = p, n
            action_q[index] = np.nan if q is None else q
        root_value[row] = result.value
    arrays.update(policy=policy.astype(np.float16), visits=visits.astype(np.uint16),
                  action_q=action_q.astype(np.float16), root_value=root_value.astype(np.float16))
    return len(results)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--replay", type=Path, required=True, help="directory with worker-*/shard-*.npz")
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--min-ply", type=int, default=30)
    parser.add_argument("--simulations", type=int, default=1536)
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--gumbel-scale", type=float, default=0.35, help="as self-play, so targets stay comparable")
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--shard-mod", type=int, default=1)
    parser.add_argument("--shard-rest", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    _load_library(_library_path())
    model = load_model(args.checkpoint, device, bf16_search=True)
    config = SearchConfig(simulations=args.simulations, candidates=args.candidates, c_scale=0.45,
                          gumbel_scale=args.gumbel_scale, batch_size=4096, stratified_reveals=True, tree_keys=1,
                          fpu_reduction=0.2)
    done_path = args.replay / f"mid-reanalysed-{args.shard_rest}.txt"
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    shards = sorted(p for p in args.replay.glob("worker-*/shard-*.npz")
                    if zlib.crc32(str(p.relative_to(args.replay)).encode()) % args.shard_mod == args.shard_rest)
    for path in shards:
        key = str(path.relative_to(args.replay))
        if key in done:
            continue
        started = time.monotonic()
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        rng = np.random.default_rng([args.seed, zlib.crc32(key.encode())])
        mask = arrays["full"].astype(bool) & (arrays["ply"] >= args.min_ply) & (rng.random(len(arrays["ply"])) < args.fraction)
        rows = np.flatnonzero(mask)
        searched = reanalyse_rows(arrays, rows, model, device, config, args.capacity,
                                  seed=int(rng.integers(2**62))) if len(rows) else 0
        meta = json.loads(str(arrays["meta"]))
        meta["mid_reanalysis"] = dict(rows=int(searched), fraction=args.fraction, min_ply=args.min_ply,
                                      simulations=args.simulations, candidates=args.candidates,
                                      checkpoint=str(args.checkpoint))
        arrays["meta"] = np.array(json.dumps(meta, sort_keys=True))
        temporary = path.with_name(path.name + ".partial")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
        with done_path.open("a") as handle:
            handle.write(key + "\n")
        print(json.dumps(dict(event="mid_reanalysed", shard=key, rows=int(searched), of=len(arrays["ply"]),
                              seconds=round(time.monotonic() - started, 1))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
