"""Generate reproducible roots along searched games, with separate deals for each root."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import random
from pathlib import Path

import numpy as np
from jieqi_rl.fast_search import FastGame, SearchConfig
from scripts.panel_probe import evaluator
from scripts.stratify_regret import search


def generate(first, count, predict):
    # Select the requested ply BEFORE seeing either the deal or a search outcome.
    bands = [(4, 16), (20, 40), (48, 80)]
    quotas = [count // 3 + (k < count % 3) for k in range(3)]
    roots = []
    discarded = 0
    index = 0
    config = SearchConfig(simulations=192, candidates=8, c_scale=.45, gumbel_scale=0.,
                          stratified_reveals=True, stratified_captures=False, batch_size=256)
    for band, quota in zip(bands, quotas):
        accepted = 0
        while accepted < quota:
            n = min(12, quota - accepted)
            with ExitStack() as stack:
                active = []
                for _ in range(n):
                    seed = first + index
                    index += 1
                    target = random.Random(seed ^ 0x35c7a1c4).randint(*band)
                    active.append((stack.enter_context(FastGame(seed)), seed, target, []))
                ply = 0
                while active:
                    reports, _, _ = search([g for g, *_ in active], config, (first + index) * 101 + ply,
                                            predict)
                    continuing = []
                    for (game, seed, target, moves), r in zip(active, reports, strict=True):
                        game.step(r.selected_action)
                        moves.append(r.selected_action)
                        if game.outcome is not None:
                            discarded += 1
                        elif len(moves) == target:
                            if len(game.legal_actions) > 1:
                                roots.append([seed, moves])
                                accepted += 1
                            else:
                                discarded += 1
                        else:
                            continuing.append((game, seed, target, moves))
                    active = continuing
                    ply += 1
    return roots, discarded


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=int, default=175000)
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--checkpoint", help="frozen project checkpoint, or omit to use the material evaluator")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.first < 0 or a.count < 1:
        p.error("nonnegative first seed and positive count required")
    predict, digest = evaluator(a.checkpoint)
    roots, discarded = generate(a.first, a.count, predict)
    a.out.write_text(json.dumps(roots) + "\n")
    print(json.dumps(dict(roots=len(roots), excluded_terminal_or_forced=discarded, checkpoint_sha256=digest)))
