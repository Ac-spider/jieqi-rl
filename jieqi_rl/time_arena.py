"""Paired matches at equal real thinking time: our network with native Gumbel search against a UCI engine.

The engine is told ``go movetime T``. Our search stops on a simulation count, not a clock, so each of our moves
gets a simulation budget steered so that our moving-average move time equals the engine's measured one, shared by
the games of this process, so it tracks this process's own concurrency (several games share one GPU). The real wall time of every move, both sides,
is recorded, so the time match can be checked from the output. Every deal is played twice with colours swapped.
Finished games are appended to ``--out`` as they end, and a rerun skips the games already there.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .az_search import RootBudget
from .evaluation import EngineConfig, PlayerFault, UCIEngine
from .fast_search import FastEngine, FastGame, SearchConfig, _library_path, _load_library
from .game import Game
from .jqe_arena import load_model
from .selfplay import _BatchEvaluator, encoded_search_predictions


class Budget:
    """Our simulation budget in this process, steered so our mean move time matches the engine's.

    Both means are moving averages over the recent moves of all games in this process. Steering on the means,
    not on each move's ratio, keeps the long tail of slow moves from pushing our mean above the engine's.
    """

    def __init__(self, initial: int, target_seconds: float, floor: int):
        self.value, self.floor = float(initial), floor
        self.ours, self.theirs = target_seconds, target_seconds
        self._lock = threading.Lock()

    def take(self) -> int:
        return max(self.floor, int(self.value))

    def update(self, seconds: float) -> None:
        with self._lock:
            self.ours = 0.95 * self.ours + 0.05 * seconds
            self.value = max(self.floor, self.value * (self.theirs / self.ours) ** 0.1)

    def engine(self, seconds: float) -> None:
        with self._lock:
            self.theirs = 0.95 * self.theirs + 0.05 * seconds


@contextmanager
def move_evaluator(model, device: torch.device, max_rows: int, *, cuda_graphs: bool):
    """Reuse small CUDA graphs across the search waves of every timed game on this GPU."""
    if cuda_graphs and device.type == "cuda":
        # Warmup, capture and replay must share the inference thread and its CUDA library handles.
        # Keep the true row count for small matrix multiplications and share graphs across legal widths.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="timed-inference") as worker:
            evaluator = worker.submit(_BatchEvaluator, device, max_rows, cuda_graphs=True, graph_row_multiple=1,
                                      graph_legal_multiple=64, graph_cache_size=16).result()
            yield lambda request: worker.submit(evaluator.evaluate, model, (request,)).result()[0]
    else:
        lock = threading.Lock()

        def eager(request):
            with lock:
                return encoded_search_predictions(model, request, device)

        yield eager


def play(deal: int, our_color: int, args, evaluate, rate: Budget, config: SearchConfig,
         engine_config: EngineConfig) -> dict:
    rng = random.Random(deal * 2 + our_color)
    our_seconds, their_seconds, simulations, actual_simulations = [], [], [], []
    fault = None
    engine = UCIEngine(engine_config, args.movetime_ms, args.grace_ms, 30.0)
    try:
        with Game(deal) as game:
            plies = 0
            while game.outcome is None and plies < args.max_plies:
                observation = game.observe()
                started = time.monotonic()
                if game.turn == our_color:
                    budget = rate.take()
                    mirror = FastGame.from_game(game)
                    try:
                        with FastEngine(config, capacity=1, seed=rng.getrandbits(63), selfplay=False) as search:
                            search.add_search(mirror, budget=RootBudget(budget, args.candidates, None))
                            while batch := search.request():
                                logits, values = evaluate(batch)
                                search.respond(logits, values)
                            result = search.harvest_search().result
                            action = result.selected_action
                    finally:
                        mirror.close()
                    elapsed = time.monotonic() - started
                    rate.update(elapsed)
                    our_seconds.append(elapsed)
                    simulations.append(budget)
                    actual_simulations.append(result.simulations)
                else:
                    try:
                        action = engine.action(observation)
                    except PlayerFault as error:
                        fault = f"{error.kind}: {error}"
                        break
                    their_seconds.append(time.monotonic() - started)
                    rate.engine(their_seconds[-1])
                if action not in observation.legal_actions:
                    raise RuntimeError(f"illegal move {action} by {'us' if game.turn == our_color else 'engine'}")
                game.step(action)
                plies += 1
            outcome = game.outcome
    finally:
        engine.close()
    if fault is not None:
        score = 1.0  # the engine forfeits a game it cannot finish; recorded so it can be excluded
    else:
        sign = 1 if our_color == 0 else -1
        score = 0.5 if outcome is None else (1 + sign * outcome) / 2
    return dict(deal=deal, our_color=our_color, score=score, plies=plies, capped=outcome is None and fault is None,
                fault=fault, our_ms=round(1000 * float(np.mean(our_seconds)), 1) if our_seconds else None,
                our_ms_p95=round(1000 * float(np.percentile(our_seconds, 95)), 1) if our_seconds else None,
                their_ms=round(1000 * float(np.mean(their_seconds)), 1) if their_seconds else None,
                sims=round(float(np.mean(simulations)), 1) if simulations else None,
                actual_sims=round(float(np.mean(actual_simulations)), 1) if actual_simulations else None)


def summarize(rows: list[dict]) -> dict:
    rows = [row for row in rows if row["fault"] is None]
    by_deal: dict[int, list[float]] = {}
    for row in rows:
        by_deal.setdefault(row["deal"], []).append(row["score"])
    pairs = [sum(scores) / 2 for scores in by_deal.values() if len(scores) == 2]
    mean = sum(pairs) / len(pairs) if pairs else None
    interval = None
    if len(set(pairs)) > 1:
        rng = random.Random(981655)
        replicates = sorted(sum(rng.choices(pairs, k=len(pairs))) / len(pairs) for _ in range(4000))
        interval = [replicates[100], replicates[3899]]

    def elo(score):
        return None if score is None or not 0 < score < 1 else round(-400 * math.log10(1 / score - 1), 1)

    def per_move(field, *, opponent=False):
        total, count = 0.0, 0
        for row in rows:
            value = row.get(field)
            if value is not None:
                our_moves = (row["plies"] + 1 - row["our_color"]) // 2
                moves = row["plies"] - our_moves if opponent else our_moves
                total += value * moves
                count += moves
        return total / count if count else None

    scores = [row["score"] for row in rows]
    return dict(pairs=len(pairs), games=len(rows), wins=scores.count(1.0), draws=scores.count(0.5),
                losses=scores.count(0.0), capped=sum(row["capped"] for row in rows),
                score=mean, score_95=interval, elo=elo(mean), elo_95=[elo(x) for x in interval] if interval else None,
                red_score=float(np.mean([r["score"] for r in rows if r["our_color"] == 0])) if rows else None,
                black_score=float(np.mean([r["score"] for r in rows if r["our_color"] == 1])) if rows else None,
                our_ms=per_move("our_ms"), their_ms=per_move("their_ms", opponent=True),
                sims=per_move("sims"), actual_sims=per_move("actual_sims"),
                mean_plies=float(np.mean([r["plies"] for r in rows])) if rows else None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--engine", required=True, help="engine config JSON (evaluation.EngineConfig)")
    parser.add_argument("--movetime-ms", type=int, default=1000)
    parser.add_argument("--grace-ms", type=int, default=1000)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=6, help="games at once in this process")
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--c-scale", type=float, default=0.5)
    parser.add_argument("--initial-simulations", type=int, default=128, help="our budget before any move is timed")
    parser.add_argument("--max-plies", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=True,
                        help="reuse CUDA graphs for small search batches on a GPU")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device, bf16_search=True)
    _load_library(_library_path())
    config = SearchConfig(simulations=args.candidates, candidates=args.candidates, gumbel_scale=0.0,
                          c_scale=args.c_scale, max_plies=args.max_plies)
    engine_config = EngineConfig.load(Path(args.engine))
    rng = random.Random(args.seed)
    deals = [rng.getrandbits(63) for _ in range(args.pairs)]
    done = set()
    if args.out.exists():
        done = {(row["deal"], row["our_color"]) for row in map(json.loads, args.out.read_text().splitlines())}
    schedule = [(deal, color) for deal in deals for color in (0, 1) if (deal, color) not in done]
    rate = Budget(args.initial_simulations, 0.9 * args.movetime_ms / 1000, args.candidates)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(event="start", games=len(schedule), skipped=len(done), movetime_ms=args.movetime_ms,
                          concurrency=args.concurrency)), flush=True)
    with (move_evaluator(model, device, config.batch_size, cuda_graphs=args.cuda_graphs) as evaluate,
          ThreadPoolExecutor(max_workers=args.concurrency) as pool, args.out.open("a") as out):
        futures = [pool.submit(play, deal, color, args, evaluate, rate, config, engine_config)
                   for deal, color in schedule]
        for future in as_completed(futures):
            row = future.result()
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps(dict(event="game", rate=round(rate.value, 1), **row)), flush=True)
    rows = [json.loads(line) for line in args.out.read_text().splitlines()]
    print(json.dumps(dict(event="summary", checkpoint=args.checkpoint, movetime_ms=args.movetime_ms,
                          **summarize([r for r in rows if (r["deal"], r["our_color"]) in
                                       {(d, c) for d in deals for c in (0, 1)}]))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
