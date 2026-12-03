"""Does stratified revealing make a fixed net's search pick better moves? (external review 11-28, item 9)

Real positions from self-play shards are searched by one checkpoint, network fixed:
- a reference search (plain, many simulations, wide candidate set) gives Q_ref for its well-visited actions;
- low-budget searches (self-play settings, several seeds) run with stratified reveals off and on.
For each low-budget pick with a reference Q: regret = max Q_ref - Q_ref(pick). Also reported: how often the
pick is the reference best, how often two seeds agree, and the subset of roots with at least two flip candidates.

  python scripts/stratify_regret.py --checkpoint last.pt --shards DIR [--positions 300] [--seeds 8]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time
from itertools import combinations

import numpy as np
import torch

from jieqi_rl.fast_search import FastEngine, FastGame, SearchConfig, _library_path, _load_library
from jieqi_rl.jqe_arena import load_model
from jieqi_rl.selfplay import encoded_search_predictions


def positions(shard_dir: str, count: int, rng: random.Random) -> list[tuple[int, list[int]]]:
    paths = sorted(glob.glob(f"{shard_dir}/*/shard-*.npz"), key=os.path.getmtime)[-80:]
    picked = []
    for path in rng.sample(paths, min(len(paths), 40)):
        with np.load(path) as data:
            seeds, actions, offsets = data["game_seed"], data["game_actions"], data["game_action_offsets"]
            for game in rng.sample(range(len(seeds)), min(len(seeds), max(1, count // 40 + 1))):
                moves = actions[offsets[game]:offsets[game + 1]].tolist()
                if len(moves) < 12:
                    continue
                # Mostly openings and early middlegames, where reveals decide most.
                ply = rng.randrange(2, min(len(moves) - 1, 60))
                picked.append((int(seeds[game]), moves[:ply]))
    return picked[:count]


def search(model, device, games, config: SearchConfig, seed: int) -> list:
    with FastEngine(config, capacity=len(games), seed=seed, selfplay=False) as engine:
        ids = [engine.add_search(game) for game in games]
        while batch := engine.request():
            engine.respond(*encoded_search_predictions(model, batch, device))
        reports = {}
        while (report := engine.harvest_search()) is not None:
            reports[report.game_id] = report.result
    return [reports[game_id] for game_id in ids]


def flips(game: FastGame, actions) -> int:
    public = game.public_board
    return sum(public[action // 90] in "Xx" for action in actions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--shards", required=True)
    parser.add_argument("--positions", type=int, default=300)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--reference-simulations", type=int, default=4096)
    parser.add_argument("--reference-candidates", type=int, default=16)
    parser.add_argument("--min-reference-visits", type=int, default=64)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _load_library(_library_path())
    model = load_model(args.checkpoint, device)
    rng = random.Random(20261128)
    roots = positions(args.shards, args.positions, rng)
    games = []
    for seed, moves in roots:
        game = FastGame(seed)
        for move in moves:
            game.step(move)
        if game.outcome is None:
            games.append(game)
    started = time.monotonic()
    reference = search(model, device, games, SearchConfig(
        simulations=args.reference_simulations, candidates=args.reference_candidates, gumbel_scale=0.0,
        c_scale=0.45, batch_size=1024, stratified_reveals=False), seed=1)
    q_ref = []
    for result in reference:
        q_ref.append({action: q for action, q, visits in zip(result.actions, result.action_q, result.visits)
                      if visits >= args.min_reference_visits and q is not None})
    report = dict(positions=len(games), reference_seconds=round(time.monotonic() - started, 1),
                  checkpoint=args.checkpoint, arms={})
    flip_heavy = [flips(game, q.keys()) >= 2 for game, q in zip(games, q_ref)]
    for simulations, candidates in ((96, 8), (32, 4)):
        for stratified in (False, True):
            config = SearchConfig(simulations=simulations, candidates=candidates, gumbel_scale=0.35, c_scale=0.45,
                                  batch_size=1024, stratified_reveals=stratified)
            picks = [[result.selected_action for result in search(model, device, games, config, seed=100 + s)]
                     for s in range(args.seeds)]
            regrets, hits, covered, heavy_regrets = [], [], 0, []
            for index, q in enumerate(q_ref):
                if len(q) < 2:
                    continue
                best = max(q.values())
                for s in range(args.seeds):
                    action = picks[s][index]
                    if action not in q:
                        continue
                    covered += 1
                    regrets.append(best - q[action])
                    hits.append(q[action] == best)
                    if flip_heavy[index]:
                        heavy_regrets.append(best - q[action])
            agree = np.mean([picks[a][i] == picks[b][i] for i in range(len(games))
                             for a, b in combinations(range(args.seeds), 2)])
            arm = dict(regret=round(float(np.mean(regrets)), 5), regret_se=round(float(np.std(regrets) / np.sqrt(len(regrets))), 5),
                       best_hit=round(float(np.mean(hits)), 4), covered=covered,
                       flip_heavy_regret=round(float(np.mean(heavy_regrets)), 5) if heavy_regrets else None,
                       flip_heavy_n=len(heavy_regrets), seed_agreement=round(float(agree), 4))
            name = f"{simulations}/{candidates} {'stratified' if stratified else 'plain'}"
            report["arms"][name] = arm
            print(name, json.dumps(arm), flush=True)
    for game in games:
        game.close()
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
