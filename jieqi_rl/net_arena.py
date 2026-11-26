"""Paired matches between two PolicyValueNet checkpoints, each playing with its own search.

Every deal is played twice with colours swapped, all games at once: each side batches the roots of every game
where it is to move, so with the native search each wave is one network batch per side. Each player sees only
its own observations, and its search resamples what its mover cannot know.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .game import Game
from .jqe_arena import NetworkPlayer, load_model, summarize


@dataclass
class Match:
    deal: int
    our_color: int
    game: Game
    moves: list[int] = field(default_factory=list)
    score: float | None = None
    capped: bool = False


def run(args) -> dict:
    device = torch.device(args.device)
    players = [NetworkPlayer(load_model(path, device), device, args.mode, args.simulations, args.candidates,
                             args.seed + index, args.c_scale) for index, path in enumerate((args.a, args.b))]
    rng = random.Random(args.seed)
    matches = [Match(deal, color, Game(deal)) for deal in (rng.getrandbits(63) for _ in range(args.pairs))
               for color in (0, 1)]
    active, started = list(matches), time.monotonic()
    try:
        while active:
            for side, player in enumerate(players):
                # Side 0 is player A: it moves where the side to move is A's colour.
                turn = [match for match in active if match.game.outcome is None and len(match.moves) < args.max_plies
                        and (match.game.turn == match.our_color) == (side == 0)]
                if not turn:
                    continue
                for match, action in zip(turn, player.moves(turn), strict=True):
                    if action not in match.game.observe().legal_actions:
                        raise RuntimeError(f"player {'AB'[side]} chose an illegal move {action}")
                    match.game.step(action)
                    match.moves.append(action)
            for match in list(active):
                outcome = match.game.outcome
                if outcome is None and len(match.moves) < args.max_plies:
                    continue
                match.capped = outcome is None
                sign = 1 if match.our_color == 0 else -1
                match.score = 0.5 if outcome is None else (1 + sign * outcome) / 2
                match.game.close()
                active.remove(match)
    finally:
        for match in active:
            match.game.close()
    args.checkpoint, args.nodes = args.a, None
    report = summarize(matches, args, time.monotonic() - started)
    report.update(a=args.a, b=args.b)
    for key in ("jqe_nodes", "checkpoint"):
        report.pop(key, None)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="checkpoint whose score is reported")
    parser.add_argument("--b", required=True, help="reference checkpoint")
    parser.add_argument("--mode", choices=("direct", "sample", "fast"), default="fast")
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--c-scale", type=float, default=0.5)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--max-plies", type=int, default=600)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--out", type=Path)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    report = run(args)
    line = json.dumps(report)
    print(line, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
