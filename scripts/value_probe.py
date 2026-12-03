"""Value probe on games against AB-JChess (R12-设计.md 4.7): how well each checkpoint's value head predicts the result
in positions a stronger-or-different opponent steered into. All checkpoints see the same positions, so arms can be
compared row by row (the reveal luck in the results is common to all of them).

For every game record (time_arena / E1 JSON lines with deal, our_color, actions, score, move_values) and every ply
in [--min-ply, --max-ply] where we were to move: the network's expected score for us vs the game score. Reports
log-loss and Brier overall, by ply band, and on "drop" rows (the next search value fell by more than 0.3 below the
Q of the move played), plus a paired comparison of each checkpoint against the first one.
python scripts/value_probe.py --games 'DIR/slot-*.jsonl' --checkpoints A.pt B.pt ... [--out OUT.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
import torch

from jieqi_rl.game import Game
from jieqi_rl.jqe_arena import NetworkPlayer, load_model

BANDS = [(0, 20), (20, 40), (40, 60), (60, 90)]


def rows_from(pattern: str, min_ply: int, max_ply: int, deal_mod: int = 0, deal_rest: int = 0) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            g = json.loads(line)
            if g.get("fault") is not None or "actions" not in g:
                continue
            if deal_mod and int(g["deal"]) % deal_mod != deal_rest:
                continue
            values = {mv["ply"]: mv for mv in g.get("move_values", [])}
            for ply in range(g["our_color"], min(max_ply + 1, len(g["actions"])), 2):
                if ply < min_ply:
                    continue
                mv, nxt = values.get(ply), values.get(ply + 2)
                drop = bool(mv and nxt and nxt["search_value"] - mv["action_q"] < -0.3)
                rows.append(dict(deal=g["deal"], actions=g["actions"][:ply], score=float(g["score"]), ply=ply,
                                 drop=drop))
    return rows


def predictions(checkpoint: str, rows: list[dict], device: torch.device, batch: int = 512) -> np.ndarray:
    player = NetworkPlayer(load_model(checkpoint, device), device, "direct", 1, 2, 0)
    out = np.empty(len(rows))
    for start in range(0, len(rows), batch):
        observations = []
        for row in rows[start:start + batch]:
            with Game(row["deal"]) as game:
                for action in row["actions"]:
                    game.step(action)
                observations.append(game.observe())
        _, values = player.predict(observations, policy=False)
        out[start:start + len(observations)] = (np.asarray(values, dtype=np.float64) + 1) / 2  # expected score
    return out


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return dict(n=int(len(y)), log_loss=float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))),
                brier=float(np.mean((p - y) ** 2)), mean_pred=float(p.mean()), mean_score=float(y.mean()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", required=True, help="glob of game records")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--min-ply", type=int, default=10)
    parser.add_argument("--max-ply", type=int, default=90)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--deal-mod", type=int, default=0, help="keep only games with deal %% N == --deal-rest "
                        "(go_exploit_archive.py --holdout-mod N keeps deal %% N == 0 out of the archive)")
    parser.add_argument("--deal-rest", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    rows = rows_from(args.games, args.min_ply, args.max_ply, args.deal_mod, args.deal_rest)
    y = np.array([r["score"] for r in rows])
    ply = np.array([r["ply"] for r in rows])
    drop = np.array([r["drop"] for r in rows])
    result, preds = {}, {}
    for checkpoint in args.checkpoints:
        p = predictions(checkpoint, rows, device)
        preds[checkpoint] = p
        entry = dict(all=metrics(p, y), drop=metrics(p[drop], y[drop]) if drop.any() else None)
        for a, b in BANDS:
            band = (ply >= a) & (ply < b)
            entry[f"ply {a}-{b}"] = metrics(p[band], y[band]) if band.any() else None
        result[checkpoint] = entry
    base = args.checkpoints[0]
    pb = np.clip(preds[base], 1e-4, 1 - 1e-4)
    loss = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    for checkpoint in args.checkpoints[1:]:
        p = np.clip(preds[checkpoint], 1e-4, 1 - 1e-4)
        d = loss(p) - loss(pb)
        # rows of one game are correlated: standard error over games
        games = {}
        for row, value in zip(rows, d):
            games.setdefault(row["deal"], []).append(value)
        per_game = np.array([np.mean(v) for v in games.values()])
        result[checkpoint]["paired_vs_first"] = dict(
            mean_log_loss_diff=float(d.mean()), se_over_games=float(per_game.std(ddof=1) / math.sqrt(len(per_game))),
            drop_mean_diff=float(d[drop].mean()) if drop.any() else None, games=int(len(per_game)))
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
