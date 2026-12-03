"""Nominate weak-spot candidates with AB-JChess (R12-设计.md, section 4.5). AB only nominates; verify_weak.py decides.

Samples positions from recent self-play shards of the current actor (both colours, --min-ply..--max-ply, full-search
rows, games replayable from their seed), asks AB-JChess for a free search and for a search restricted to the move we
played (go movetime T searchmoves <ours>), and writes a candidate whenever AB scores its own move more than --margin
centipawns better than ours and the position is not already decided (|AB score| < --decided).
python scripts/ab_nominate.py --run RUN --engine AB.json --out CAND.jsonl [--positions 400] [--movetime-ms 10000]
       [--engines 8] [--shards 200] [--margin 100] [--min-ply 10] [--max-ply 90]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

from jieqi_rl.evaluation import EngineConfig, UCIEngine, position_command
from jieqi_rl.game import Game, action_code, action_token

SCORE = re.compile(r"score (cp|mate) (-?\d+)")


def ab_search(engine: UCIEngine, position: str, movetime: int, restrict: str | None = None):
    engine._send("ucinewgame")
    engine._send(position)
    engine._send(f"go movetime {movetime}" + (f" searchmoves {restrict}" if restrict else ""))
    score = depth = None
    deadline = time.monotonic() + movetime / 1000 + 30
    while True:
        line = engine.responses.get(timeout=max(.1, deadline - time.monotonic()))
        if not isinstance(line, str):
            raise RuntimeError(f"engine: {line}")
        match = SCORE.search(line)
        if match and " pv " in line:
            n = int(match[2])
            score = n if match[1] == "cp" else (30000 - abs(n)) * (1 if n > 0 else -1)
            depth = int(line.split(" depth ")[1].split()[0])
        if line.startswith("bestmove"):
            return score, line.split()[1], depth


def sample_positions(run: Path, count: int, shards: int, min_ply: int, max_ply: int, rng) -> list[dict]:
    paths = sorted((p.stat().st_mtime, p) for p in (run / "selfplay").glob("worker-*/shard-*.npz"))[-shards:]
    pool = []
    for _, path in paths:
        with np.load(path, allow_pickle=False) as d:
            setups = d["game_setup"] if "game_setup" in d.files else None
            off, acts = d["game_action_offsets"], d["game_actions"]
            for row in np.flatnonzero(d["full"] & (d["ply"] >= min_ply) & (d["ply"] <= max_ply)):
                g = int(d["game"][row])
                if setups is not None and len(setups[g]):
                    continue  # explicit deals are not replayable by the Python referee from a seed
                ply = int(d["ply"][row])
                pool.append(dict(seed=int(d["game_seed"][g]), actions=acts[off[g]:off[g] + ply].tolist(),
                                 ours=int(d["selected"][row]), ply=ply, shard=path.name))
    picks = rng.choice(len(pool), size=min(count, len(pool)), replace=False)
    return [pool[i] for i in picks]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=400)
    parser.add_argument("--movetime-ms", type=int, default=10000)
    parser.add_argument("--engines", type=int, default=8)
    parser.add_argument("--shards", type=int, default=200)
    parser.add_argument("--margin", type=int, default=100)
    parser.add_argument("--decided", type=int, default=400)
    parser.add_argument("--min-ply", type=int, default=10)
    parser.add_argument("--max-ply", type=int, default=90)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    positions = sample_positions(args.run, args.positions, args.shards, args.min_ply, args.max_ply, rng)
    config = EngineConfig.load(args.engine)
    engines: Queue = Queue()
    for _ in range(args.engines):
        engines.put(UCIEngine(config, args.movetime_ms, 30000, 60.0))

    def judge(p: dict) -> dict:
        engine = engines.get()
        try:
            with Game(p["seed"]) as game:
                for action in p["actions"]:
                    game.step(action)
                position = position_command(game.observe(), config.pad_reveals)
            ours = action_token(p["ours"])
            free, best, depth = ab_search(engine, position, args.movetime_ms)
            mine = free if best == ours else ab_search(engine, position, args.movetime_ms, ours)[0]
            return dict(p, ab_best=best, ab_free=free, ab_ours=mine, ab_depth=depth,
                        loss=None if None in (free, mine) else free - mine)
        finally:
            engines.put(engine)

    nominated = judged = 0
    with args.out.open("a", encoding="utf-8", newline="\n") as out, \
            args.out.with_name(args.out.stem + "-judged.jsonl").open("a", encoding="utf-8", newline="\n") as log, \
            ThreadPoolExecutor(args.engines) as pool:
        for row in pool.map(judge, positions):
            judged += 1
            log.write(json.dumps(row) + "\n")
            if row["loss"] is not None and row["loss"] > args.margin and abs(row["ab_free"]) < args.decided:
                nominated += 1
                out.write(json.dumps(dict(seed=row["seed"], setup="", actions=row["actions"], ours=row["ours"],
                                          alt=action_code(row["ab_best"]), src="AB", ab_loss=row["loss"],
                                          ply=row["ply"])) + "\n")
                out.flush()
    print(json.dumps(dict(event="nominated", judged=judged, nominated=nominated)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
