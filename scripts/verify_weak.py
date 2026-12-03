"""Verify nominated weak spots with our own counterfactual games (R12-设计.md, section 4.5).

A candidate is a position s (deal or explicit setup plus the moves reaching it), the move we play there and an
alternative someone nominated (AB-JChess, a deeper search, a statistic). AB-JChess only nominates: this script
decides. For each of --worlds reshuffles of the pieces still face down at s (the same reshuffles for both moves, so
the comparison is paired), both moves are played and the game is finished by the current network with the official
search on every move for both sides (full search, --sims simulations, no Gumbel exploration, no temperature).
With --horizon H > 0 a game stops after H more moves and scores the last search's root value for the mover at s
(cheaper and less noisy than playing to the end; 0 plays every game out). The verdict compares the mover's mean score: "weak" when the alternative is better by more than --z standard
errors of the paired difference, "ours" when our move is, else "even".

python scripts/verify_weak.py --checkpoint CKPT --candidates IN.jsonl --out OUT.jsonl [--weak W.jsonl]
       [--worlds 64] [--sims 384] [--capacity 256] [--z 2]
IN rows: {"seed", "setup" (optional), "actions", "ours", "alt", "src" (optional)}; moves are action codes.
OUT rows: the candidate plus n, score_ours, score_alt, diff, se, verdict. Weak ones are appended to --weak.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path

import numpy as np
import torch

from jieqi_rl.fast_search import FastEngine, FastGame, SearchConfig, _library_path, _load_library
from jieqi_rl.game import Setup
from jieqi_rl.jqe_arena import load_model
from jieqi_rl.selfplay import encoded_search_predictions, reshuffled_setup, setup_from_truth


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weak", type=Path)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--sims", type=int, default=384)
    parser.add_argument("--candidates-per-root", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=256, help="games played at once")
    parser.add_argument("--max-plies", type=int, default=600)
    parser.add_argument("--horizon", type=int, default=16, help="moves played after the candidate move; 0 = to the end")
    parser.add_argument("--z", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    _load_library(_library_path())
    model = load_model(args.checkpoint, device, bf16_search=True)
    config = SearchConfig(simulations=args.sims, candidates=args.candidates_per_root, full_fraction=1.0,
                          gumbel_scale=0.0, c_scale=0.45, temperature=0.0, opening_plies=0, max_plies=args.max_plies,
                          stratified_reveals=True, tree_keys=1, fpu_reduction=0.2, batch_size=4096)
    rng = np.random.default_rng(args.seed)
    done = set()
    if args.out.exists():
        done = {json.dumps([r["seed"], r["actions"], r["ours"], r["alt"]]) for r in
                map(json.loads, args.out.read_text().splitlines())}
    candidates = [c for c in map(json.loads, args.candidates.read_text().splitlines())
                  if json.dumps([c["seed"], c["actions"], c["ours"], c["alt"]]) not in done]
    # One job per (candidate, world, move): the same reshuffled deal for both moves of a world.
    jobs = []
    for index, c in enumerate(candidates):
        base = setup_from_truth(c["setup"]) if c.get("setup") else Setup.from_seed(int(c["seed"]))
        with FastGame._replay(base, c["actions"]) as game:
            public, mover = game.public_board, game.turn
        for world in range(args.worlds):
            deal = reshuffled_setup(base, public, rng)
            for arm in ("ours", "alt"):
                jobs.append((index, world, arm, deal, [*c["actions"], int(c[arm])], mover))
    scores = {}
    with FastEngine(config, capacity=args.capacity, seed=args.seed, selfplay=True) as engine:
        pending, cursor, last = {}, 0, {}
        while cursor < len(jobs) or pending:
            while cursor < len(jobs) and len(pending) < args.capacity:
                index, world, arm, deal, prefix, mover = jobs[cursor]
                cursor += 1
                with FastGame._replay(deal, prefix) as game:
                    outcome = game.outcome
                    if outcome is not None:  # the move itself ended the game
                        scores[(index, world, arm)] = 0.5 + 0.5 * outcome * (1 if mover == 0 else -1)
                        continue
                    pending[engine.add_game_from(game, 0, prefix, extra_plies=args.horizon)] = (index, world, arm, mover)
            if not pending:
                continue
            batch = engine.request()
            if len(batch):
                engine.respond(*encoded_search_predictions(model, batch, device))
            positions, finished = engine.harvest()
            for position in positions:  # the latest root value of each game, for its mover
                last[position.game_id] = (position.root_value, position.ply % 2)
            for game in finished:
                index, world, arm, mover = pending.pop(game.game_id)
                if game.capped:
                    value, side = last.pop(game.game_id, (0.0, mover))
                    score = 0.5 + 0.5 * (value if side == mover else -value)
                else:
                    last.pop(game.game_id, None)
                    score = 0.5 + 0.5 * int(game.outcome) * (1 if mover == 0 else -1)  # outcome +1: Red wins
                scores[(index, world, arm)] = score
    with args.out.open("a", encoding="utf-8", newline="\n") as out, \
            (args.weak.open("a", encoding="utf-8", newline="\n") if args.weak else nullcontext()) as weak:
        for index, c in enumerate(candidates):
            diffs = [scores[(index, w, "alt")] - scores[(index, w, "ours")] for w in range(args.worlds)
                     if (index, w, "alt") in scores and (index, w, "ours") in scores]
            n = len(diffs)
            mean = float(np.mean(diffs)) if n else math.nan
            se = float(np.std(diffs, ddof=1) / math.sqrt(n)) if n > 1 else math.nan
            verdict = "weak" if mean > args.z * se else "ours" if mean < -args.z * se else "even"
            row = dict(c, n=n, score_ours=float(np.mean([scores[(index, w, "ours")] for w in range(args.worlds)])),
                       score_alt=float(np.mean([scores[(index, w, "alt")] for w in range(args.worlds)])),
                       diff=mean, se=se, verdict=verdict)
            out.write(json.dumps(row) + "\n")
            if verdict == "weak" and args.weak:
                weak.write(json.dumps(dict(seed=c["seed"], setup=c.get("setup", ""), actions=c["actions"],
                                           src="W:" + str(c.get("src", "")))) + "\n")
            print(json.dumps(dict(event="verdict", n=n, diff=round(mean, 3), se=round(se, 3), verdict=verdict,
                                  src=c.get("src"))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
