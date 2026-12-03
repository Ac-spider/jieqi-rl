"""Choose one fixed search budget for a target mean move time on the evaluation device."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import time_arena
from .fast_search import _library_path, _load_library
from .game import Game


@dataclass(frozen=True)
class Root:
    deal: int
    actions: tuple[int, ...]
    search_seed: int


def sample_roots(directory: Path, count: int, seed: int) -> list[Root]:
    """Sample distinct deals uniformly, then one noninitial, nonterminal ply per deal."""
    games = {}
    for path in sorted(directory.rglob("shard-*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            offsets = shard["game_action_offsets"].tolist()
            for deal, start, end in zip(shard["game_seed"].tolist(), offsets[:-1], offsets[1:], strict=True):
                if end - start >= 2:
                    games.setdefault(deal, (path, start, end))
    if len(games) < count:
        raise ValueError(f"need {count} distinct games with at least two plies in {directory}, found {len(games)}")
    rng = random.Random(seed)
    by_path = {}
    selected = rng.sample(list(games), count)
    for deal in selected:
        path, start, end = games[deal]
        stop = rng.randrange(start + 1, end)
        by_path.setdefault(path, []).append((deal, start, stop, rng.getrandbits(63)))
    roots = {}
    for path, entries in by_path.items():
        with np.load(path, allow_pickle=False) as shard:
            actions = shard["game_actions"]
            for deal, start, stop, search_seed in entries:
                roots[deal] = Root(deal, tuple(actions[start:stop].tolist()), search_seed)
    return [roots[deal] for deal in selected]


def measure(roots, pool, concurrency, search, simulations):
    """Time individual moves with exactly this many active search lanes, including the tail."""
    barrier = threading.Barrier(concurrency)
    finished = [threading.Event() for _ in range(concurrency)]

    def lane(index):
        assigned = roots[index::concurrency]
        rows = []
        barrier.wait()
        try:
            for root, game in assigned:
                start = time.perf_counter()
                result = search(game, simulations, root.search_seed)
                elapsed = (time.perf_counter() - start) * 1000
                rows.append(dict(deal=root.deal, ply=len(root.actions), ms=elapsed, actual_visits=result.simulations))
        finally:
            finished[index].set()
        # Otherwise short moves leave their GPU time to the last few measured roots.
        for root, game in itertools.cycle(assigned):
            if all(event.is_set() for event in finished):
                break
            search(game, simulations, root.search_seed)
        return rows

    return list(itertools.chain.from_iterable(pool.map(lane, range(concurrency))))


def summary(rows):
    ms = [row["ms"] for row in rows]
    visits = [row["actual_visits"] for row in rows]
    return dict(roots=len(rows), mean_ms=float(np.mean(ms)), p95_ms=float(np.percentile(ms, 95)),
                actual_visits_mean=float(np.mean(visits)), actual_visits_min=min(visits), actual_visits_max=max(visits))


def choose_budget(benchmark, initial, floor, target_ms):
    """Try proportional steps, then interpolate inside the measured bracket. Only select a tested budget."""
    budget = max(floor, initial)
    trials = {}
    for _ in range(8):
        stats = benchmark(budget)
        trials[budget] = stats
        elapsed = stats["mean_ms"]
        if abs(elapsed - target_ms) <= 0.02 * target_ms:
            break
        below = [n for n, row in trials.items() if row["mean_ms"] < target_ms]
        above = [n for n, row in trials.items() if row["mean_ms"] >= target_ms]
        if below and above:
            lo, hi = max(below), min(above)
            if hi <= lo + 1:
                break
            t0, t1 = trials[lo]["mean_ms"], trials[hi]["mean_ms"]
            budget = max(lo + 1, min(hi - 1, round(lo + (hi - lo) * (target_ms - t0) / (t1 - t0))))
        elif below:
            budget = max(budget + 1, min(4 * budget, round(budget * target_ms / elapsed)))
        else:
            budget = max(floor, min(budget - 1, round(budget * target_ms / elapsed)))
        if budget in trials:
            break
    selected = min(trials, key=lambda n: abs(trials[n]["mean_ms"] - target_ms))
    return selected, [dict(simulations=n, **row) for n, row in trials.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True, help="directory of held-out self-play shards")
    parser.add_argument("--target-ms", type=float, default=1000)
    parser.add_argument("--concurrency", type=int, default=1, help="simultaneous searches sharing this device")
    parser.add_argument("--roots", type=int, default=24, help="distinct deals used to select the fixed budget")
    parser.add_argument("--validation-roots", type=int, default=48, help="independent deals timed at the chosen budget")
    parser.add_argument("--initial-simulations", type=int, default=128)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--c-scale", type=float, default=0.5)
    parser.add_argument("--search-settings", type=Path, help="additional native settings JSON, as in time_arena")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", type=Path, help="also write the result JSON to this file")
    args = parser.parse_args(argv)
    if (not np.isfinite(args.target_ms) or args.target_ms <= 0 or min(args.initial_simulations, args.candidates) < 1
            or not 1 <= args.concurrency <= min(args.roots, args.validation_roots)):
        parser.error("time and budgets must be positive, and each root set must cover all concurrent searches")

    device = torch.device(args.device)
    config = time_arena.search_config(args.candidates, args.c_scale, settings=args.search_settings)
    roots = sample_roots(args.holdout, args.concurrency + args.roots + args.validation_roots, args.seed)
    with args.checkpoint.open("rb") as checkpoint:
        stat = os.fstat(checkpoint.fileno())
        model = time_arena.load_model(checkpoint, device, bf16_search=True)
    _load_library(_library_path())
    with ExitStack() as stack:
        prepared = []
        for root in roots:
            game = stack.enter_context(Game(root.deal))
            for action in root.actions:
                game.step(action)
            game.observe()  # The match obtains this observation before its move clock starts.
            prepared.append((root, game))
        evaluate = stack.enter_context(time_arena.move_evaluator(model, device, config.batch_size,
                                                                  cuda_graphs=args.cuda_graphs,
                                                                  concurrency=args.concurrency))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.concurrency))

        def search(game, simulations, seed):
            return time_arena.search_move(game, evaluate, config, simulations, seed)

        warm, split = args.concurrency, args.concurrency + args.roots
        measure(prepared[:warm], pool, args.concurrency, search, max(args.initial_simulations, args.candidates))

        def benchmark(budget):
            return summary(measure(prepared[warm:split], pool, args.concurrency, search, budget))

        fixed, trials = choose_budget(benchmark, args.initial_simulations, args.candidates, args.target_ms)
        validation = measure(prepared[split:], pool, args.concurrency, search, fixed)

    report = dict(fixed_simulations=fixed, target_ms=args.target_ms, concurrency=args.concurrency,
                  checkpoint=str(args.checkpoint.resolve()), checkpoint_bytes=stat.st_size,
                  checkpoint_mtime_ns=stat.st_mtime_ns, model_config=asdict(model.config), device=str(device),
                  device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  cuda_graphs=args.cuda_graphs and device.type == "cuda", search_config=asdict(config),
                  holdout=str(args.holdout.resolve()), seed=args.seed, warmup_roots=warm, trials=trials,
                  validation=dict(**summary(validation), moves=validation))
    output = json.dumps(report, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf8")
    print(output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
