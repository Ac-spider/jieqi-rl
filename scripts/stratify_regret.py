"""Paired comparison of root chance samplers or search budgets on replayed positions.

Default comparison adds stratification of captured dark pieces to mover-reveal
stratification. Use --comparison reveals to compare the original mover sampler
against plain redeals. Use --comparison budget for 192 vs 384 simulations with
eight common candidates, mover stratification enabled and capture stratification
disabled in both arms. Reference values come from an independent, wider search
and are estimates. Only picks covered by the reference in BOTH arms are scored.
One root per setup seed is sampled. Confidence intervals resample whole roots.

    python -m scripts.stratify_regret --checkpoint last.pt --shards DIR --out result.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import random
import time

import numpy as np


def positions(shard_dir: str, count: int, rng: random.Random) -> list[tuple[int, list[int]]]:
    paths = sorted(Path(shard_dir).glob("*/shard-*.npz"), key=lambda p: (p.stat().st_mtime_ns, str(p)))[-80:]
    rng.shuffle(paths)
    roots = []
    seen = set()
    # Sample across shards before truncating to the requested number of roots.
    paths = paths[:40]
    if not paths:
        return []
    quota = (count + len(paths) - 1) // len(paths)
    for path in paths:
        with np.load(path) as data:
            seeds, actions, offsets = data["game_seed"], data["game_actions"], data["game_action_offsets"]
            indices = list(range(len(seeds)))
            rng.shuffle(indices)
            accepted = 0
            for i in indices:
                seed = int(seeds[i])
                moves = actions[offsets[i]:offsets[i + 1]]
                if seed in seen or len(moves) < 12:
                    continue
                ply = rng.randrange(2, min(len(moves) - 1, 60))
                seen.add(seed)
                roots.append((seed, moves[:ply].tolist()))
                accepted += 1
                if accepted == quota:
                    break
    rng.shuffle(roots)
    return roots[:count]


def search(games, config, seed, predict, noises=None):
    from jieqi_rl.fast_search import FastEngine

    rows = 0
    started = time.monotonic()
    with FastEngine(config, capacity=len(games), seed=seed, selfplay=False) as engine:
        ids = [engine.add_search(game, noise=None if noises is None else noises[i]) for i, game in enumerate(games)]
        while batch := engine.request():
            rows += len(batch)
            engine.respond(*predict(batch))
        reports = {}
        while (report := engine.harvest_search()) is not None:
            reports[report.game_id] = report.result
        if engine.simulations != config.simulations * len(games):
            raise RuntimeError("Evaluation did not use the requested fixed simulation budget")
    return [reports[i] for i in ids], rows, time.monotonic() - started


def score_pair(baseline, trial, reference, board):
    """Classify a root and score both picks on exactly the same reference support."""
    before = {a for a, v in zip(baseline.actions, baseline.visits, strict=True) if v}
    after = {a for a, v in zip(trial.actions, trial.visits, strict=True) if v}
    if before != after:
        raise RuntimeError("The two arms searched different initial candidate sets")
    captures = [a for a in before if board[a % 90] in "Xx"]
    strata = ["all", "dark_capture" if captures else "no_dark_capture"]
    if any(board[a // 90] in "Xx" for a in captures):
        strata.append("dark_on_dark")
    if len(reference) < 2:
        return strata, "insufficient_reference", None
    a, b = baseline.selected_action, trial.selected_action
    if a not in reference or b not in reference:
        if a not in reference and b not in reference:
            return strata, "both_missing", None
        return strata, "baseline_missing" if a not in reference else "trial_missing", None
    best = max(reference.values())
    return strata, "paired", (best - reference[a], best - reference[b], best == reference[a], best == reference[b])


def summarize(samples, statuses):
    """Average repeats within each root, then weight covered roots equally."""
    report = {"counts": dict(statuses), "roots_with_paired_scores": len(samples)}
    if not samples:
        report["regret_delta_trial_minus_baseline"] = None
        report["paired_root_bootstrap_95pct"] = None
        return report
    values = np.array([np.mean(rows, axis=0) for rows in samples.values()])
    baseline, trial, hit_baseline, hit_trial = values.mean(axis=0).tolist()
    delta = values[:, 1] - values[:, 0]
    interval = None
    if len(delta) >= 2:
        rng = np.random.default_rng(87201)
        means = [np.mean(rng.choice(delta, len(delta))) for _ in range(2000)]
        interval = np.quantile(means, [0.025, 0.975]).tolist()
    report.update(baseline_regret=baseline, trial_regret=trial, baseline_best_hit=hit_baseline,
                  trial_best_hit=hit_trial, regret_delta_trial_minus_baseline=float(delta.mean()),
                  paired_root_bootstrap_95pct=interval)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--shards", required=True)
    parser.add_argument("--positions", type=int, default=300)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--roots-per-batch", type=int, default=16)
    parser.add_argument("--reference-simulations", type=int, default=4096)
    parser.add_argument("--reference-candidates", type=int, default=16)
    parser.add_argument("--min-reference-visits", type=int, default=64)
    parser.add_argument("--comparison", choices=("captures", "reveals", "budget"), default="captures")
    parser.add_argument("--gumbel-scale", type=float, default=0.35)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    sizes = (args.positions, args.seeds, args.roots_per_batch, args.reference_simulations,
             args.reference_candidates, args.min_reference_visits)
    if min(sizes) < 1 or args.seed < 0 or not (np.isfinite(args.gumbel_scale) and args.gumbel_scale >= 0):
        parser.error("sizes must be positive, and seeds and Gumbel scale must be nonnegative")
    roots = positions(args.shards, args.positions, random.Random(args.seed))
    if not roots:
        parser.error("no eligible game records in */shard-*.npz")

    import torch
    from jieqi_rl.jqe_arena import load_model
    from jieqi_rl.selfplay import encoded_search_predictions

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)

    def predict(batch):
        return encoded_search_predictions(model, batch, device)

    report = evaluate(args, roots, predict)
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["budgets"], indent=2, allow_nan=False))


def evaluate(args, roots, predict):
    from jieqi_rl.fast_search import FastGame, SearchConfig

    reference_config = SearchConfig(simulations=args.reference_simulations, candidates=args.reference_candidates,
                                    c_scale=0.45, gumbel_scale=0.0, batch_size=1024,
                                    stratified_reveals=False, stratified_captures=False)
    if args.comparison == "budget":
        base = replace(reference_config, simulations=192, candidates=8, stratified_reveals=True)
        comparisons = [("192/8 vs 384/8", base, replace(base, simulations=384))]
    else:
        comparisons = []
        for simulations, candidates in ((32, 4), (192, 8)):
            base = replace(reference_config, simulations=simulations, candidates=candidates,
                           stratified_reveals=args.comparison == "captures")
            changed = replace(base, stratified_reveals=True, stratified_captures=args.comparison == "captures")
            comparisons.append((f"{simulations}/{candidates}", base, changed))
    statuses = defaultdict(Counter)
    samples = defaultdict(lambda: defaultdict(list))
    picks = defaultdict(lambda: defaultdict(list))
    work = Counter()
    elapsed = Counter()
    strata_names = ("all", "dark_capture", "no_dark_capture", "dark_on_dark")
    started = time.monotonic()
    evaluated = []
    excluded = Counter()
    for offset in range(0, len(roots), args.roots_per_batch):
        with ExitStack() as stack:
            games, indices = [], []
            for i, (seed, actions) in enumerate(roots[offset:offset + args.roots_per_batch], offset):
                game = stack.enter_context(FastGame.from_seed(seed, actions))
                if game.outcome is not None:
                    excluded["terminal"] += 1
                elif len(game.legal_actions) < 2:
                    excluded["forced"] += 1
                else:
                    games.append(game)
                    indices.append(i)
                    evaluated.append((seed, actions))
            if not games:
                continue
            boards = [game.public_board for game in games]
            refs, rows, seconds = search(games, reference_config, args.seed + offset, predict)
            work["reference_evaluator_rows"] += rows
            elapsed["reference"] += seconds
            references = [{a: q for a, q, visits in zip(r.actions, r.action_q, r.visits, strict=True)
                           if visits >= args.min_reference_visits and q is not None} for r in refs]
            for repeat in range(args.seeds):
                noises = []
                for i, r in enumerate(refs):
                    rng = np.random.default_rng([args.seed, 1, indices[i], repeat])
                    noises.append(rng.gumbel(scale=args.gumbel_scale, size=len(r.actions)))
                engine_seed = int(np.random.default_rng([args.seed, 2, offset, repeat]).bit_generator.random_raw())
                for name, base, changed in comparisons:
                    # Alternate order to reduce warm-cache bias in the timing comparison.
                    if repeat % 2:
                        new, n_new, t_new = search(games, changed, engine_seed, predict, noises)
                        old, n_old, t_old = search(games, base, engine_seed, predict, noises)
                    else:
                        old, n_old, t_old = search(games, base, engine_seed, predict, noises)
                        new, n_new, t_new = search(games, changed, engine_seed, predict, noises)
                    elapsed[f"{name}_baseline"] += t_old
                    elapsed[f"{name}_trial"] += t_new
                    work[f"{name}_baseline_evaluator_rows"] += n_old
                    work[f"{name}_trial_evaluator_rows"] += n_new
                    for i, (a, b, q, board) in enumerate(zip(old, new, references, boards, strict=True)):
                        strata, status, score = score_pair(a, b, q, board)
                        for stratum in strata:
                            group = (name, stratum)
                            statuses[group][status] += 1
                            picks[group][indices[i]].append((a.selected_action, b.selected_action))
                            if score is not None:
                                sse, retonic()
    )cible rooena import load_mmeion"] <                  sse, retoni0 capacitch_size=1024,
           /   n replaed.appendseeds and Gumb6    rcripts_", type=in:ck:
         "", type=in:ck:
          rn report

"         ", type=in:cREFERE             reparser       keys(ions,arsnce, board):
    """Classin report

" ) in enumerate:cREFERor i    rnk=None(ions,arsREFEREbaseli)scale", t,ars{}n repo}           ["for , axi       nate order to reduce warm-cache bias in the timi      ["for , [ ord]/   n replaedddddforrs{"ference-cand:valuation did not u, noderence-vi:valuatioarison == "captures")
        "ptures")
         d:valuationtures")
         , "ptures")
  tes}", ba:valuationtures")
  tes}", b}captures")
  e)
  rmh importg, sim
    best= defauons= strat"ltdict(lambda: drepo}         e, ree:
            tratum)
             
    sions) in enumerstatus] += 1
                      ev-parse", , then weight cse, ret,up][indices[i]].      seed = ingreendsee    rng = np.randoit_triot_
    etionn))
       ean(axis=import load_mmeionce", Noniot_
    else:
                    g 60))
                seen         Noniot_
    el* (  Noniot_
    el) as              seengreendsee1
                           g, ,(nl* (nh) as nate etioch):
    rm_
    e- referenc /en    new, references, boards,  rm_
            *niot_
    erence_visits and q is not None]              ev-par[
    best e"] _ngreendse".gumb-par[
, boare"] _ngreendse".us] refs):
            intervngreendseeaseline, trial, baonfiggreendsee f pre(rgumen0
   refs):
      )ons) in enumerstats[       ns * ls):
          roots, predict):[ ord]/