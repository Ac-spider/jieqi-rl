"""Paired matches using native Gumbel search and a UCI engine with a fixed move time.

Pass ``--simulations N`` to give our network the same calibrated budget on every move.
Without that option a controller tracks the engine's moving-average time across concurrent games.
We record actual wall times and native root visits. Every deal is played twice with colours swapped.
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

from .az_search import RootBudget, SearchResult
from .evaluation import EngineConfig, PlayerFault, UCIEngine
from .fast_search import FastSearch, SearchConfig, _library_path, _load_library
from .game import Game
from .jqe_arena import load_model
from .model import encode_batch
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
def move_evaluator(model, device: torch.device, max_rows: int, *, cuda_graphs: bool, concurrency: int = 2):
    """Reuse small CUDA graphs across the search waves of every timed game on this GPU."""
    if cuda_graphs and device.type == "cuda":
        # Warmup, capture and replay must share the inference thread and its CUDA library handles.
        # Keep the true row count for small matrix multiplications and share graphs across legal widths.
        def make_evaluator():
            return _BatchEvaluator(device, max_rows, cuda_graphs=True, graph_row_multiple=1,
                                   graph_legal_multiple=64, graph_cache_size=16)

        if concurrency == 1:
            evaluator = None

            def predict(request):
                nonlocal evaluator
                if evaluator is None:
                    evaluator = make_evaluator()
                return evaluator.evaluate(model, (request,))[0]

            yield predict
        else:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="timed-inference") as worker:
                evaluator = worker.submit(make_evaluator).result()
                yield lambda request: worker.submit(evaluator.evaluate, model, (request,)).result()[0]
    else:
        lock = threading.Lock()

        def eager(request):
            with lock:
                return encoded_search_predictions(model, request, device)

        yield eager


def search_config(candidates: int, c_scale: float, max_plies: int = 600, settings: Path | None = None) -> SearchConfig:
    extra = {} if settings is None else json.loads(Path(settings).read_text(encoding="utf-8"))
    if not isinstance(extra, dict):
        raise ValueError("search settings must be a JSON object")
    return SearchConfig(simulations=candidates, candidates=candidates, gumbel_scale=0.0, max_simulations=None,
                        c_scale=c_scale, max_plies=max_plies, **extra)


def search_move(game: Game, evaluate, config: SearchConfig, simulations: int, seed: int) -> SearchResult:
    budget = RootBudget(simulations, config.candidates, simulations)
    return FastSearch(evaluate, config, seed=seed).evaluate(game, budget=budget)


def outcome_recorder(model, device: torch.device):
    lock = threading.Lock()

    @torch.inference_mode()
    def record(observations):
        probabilities = []
        with lock, torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for offset in range(0, len(observations), 64):
                batch = encode_batch(observations[offset:offset + 64], device)
                logits = model(batch, include_outcome=True, value_only=True)
                probabilities.extend(logits.float().softmax(dim=-1).cpu().tolist())
        return probabilities

    return record


def play(deal: int, our_color: int, args, evaluate, rate: Budget | None, config: SearchConfig,
         engine_config: EngineConfig, record_outcomes=None) -> dict:
    rng = random.Random(deal * 2 + our_color)
    our_seconds, their_seconds, simulations, actual_simulations = [], [], [], []
    fault = None
    actions, observations, move_values = [], [], []
    engine = UCIEngine(engine_config, args.movetime_ms, args.grace_ms, 30.0)
    try:
        with Game(deal) as game:
            plies = 0
            while game.outcome is None and plies < args.max_plies:
                observation = game.observe()
                started = time.monotonic()
                if game.turn == our_color:
                    budget = args.simulations if rate is None else rate.take()
                    result = search_move(game, evaluate, config, budget, rng.getrandbits(63))
                    action = result.selected_action
                    elapsed = time.monotonic() - started
                    if rate is not None:
                        rate.update(elapsed)
                    our_seconds.append(elapsed)
                    simulations.append(budget)
                    actual_simulations.append(result.simulations)
                    if record_outcomes is not None:
                        observations.append(observation)
                        action_q = getattr(result, "action_q", None)
                        q = action_q[result.actions.index(action)] if action_q is not None else None
                        move_values.append(dict(ply=plies, action=action, search_value=result.value, action_q=q))
                else:
                    try:
                        action = engine.action(observation)
                    except PlayerFault as error:
                        fault = f"{error.kind}: {error}"
                        break
                    their_seconds.append(time.monotonic() - started)
                    if rate is not None:
                        rate.engine(their_seconds[-1])
                if action not in observation.legal_actions:
                    raise RuntimeError(f"illegal move {action} by {'us' if game.turn == our_color else 'engine'}")
                game.step(action)
                if record_outcomes is not None:
                    actions.append(action)
                plies += 1
            outcome = game.outcome
    finally:
        engine.close()
    if fault is not None:
        score = 1.0  # the engine forfeits a game it cannot finish; recorded so it can be excluded
    else:
        sign = 1 if our_color == 0 else -1
        score = 0.5 if outcome is None else (1 + sign * outcome) / 2
    row = dict(deal=deal, our_color=our_color, fixed_simulations=args.simulations,
                score=score, plies=plies, capped=outcome is None and fault is None,
                fault=fault, our_ms=round(1000 * float(np.mean(our_seconds)), 1) if our_seconds else None,
                our_ms_p95=round(1000 * float(np.percentile(our_seconds, 95)), 1) if our_seconds else None,
                their_ms=round(1000 * float(np.mean(their_seconds)), 1) if their_seconds else None,
                sims=round(float(np.mean(simulations)), 1) if simulations else None,
                actual_sims=round(float(np.mean(actual_simulations)), 1) if actual_simulations else None)
    if record_outcomes is not None:
        # Evaluate saved mover observations outside the clocks and without influencing move selection.
        for estimate, (win, draw, loss) in zip(move_values, record_outcomes(observations), strict=True):
            estimate.update(p_win=win, p_draw=draw, p_loss=loss)
        row.update(actions=actions, move_values=move_values)
    return row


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
    parser.add_argument("--pair-offset", type=int, default=0, help="skip this many deals from the seed before scheduling pairs")
    parser.add_argument("--concurrency", type=int, default=6, help="games at once in this process")
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--c-scale", type=float, default=0.5)
    parser.add_argument("--search-settings", type=Path, help="JSON with additional native SearchConfig fields")
    budgets = parser.add_mutually_exclusive_group()
    budgets.add_argument("--simulations", type=int, help="fixed simulations per move from device calibration")
    budgets.add_argument("--initial-simulations", type=int, default=128, help="starting budget for adaptive timing")
    parser.add_argument("--max-plies", type=int, default=600)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=True,
                        help="reuse CUDA graphs for small search batches on a GPU")
    parser.add_argument("--batch-inference", action="store_true", help="combine inference requests from simultaneous fixed-budget games")
    parser.add_argument("--record-values", action="store_true",
                        help="save action history and mover-side WDL and search values for our moves")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.simulations is not None and args.simulations < args.candidates:
        parser.error("--simulations must be at least --candidates")
    if args.pair_offset < 0:
        parser.error("--pair-offset must be nonnegative")
    if args.batch_inference and (args.simulations is None or not args.cuda_graphs or args.concurrency < 2):
        parser.error("--batch-inference needs fixed simulations, CUDA graphs and at least two concurrent games")
    config = search_config(args.candidates, args.c_scale, args.max_plies, args.search_settings)
    previous = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    if any(row.get("fixed_simulations") != args.simulations for row in previous):
        parser.error("existing output uses a different search budget; use a separate --out")
    if any(("move_values" in row) != args.record_values for row in previous):
        parser.error("existing output uses a different value-recording setting; use a separate --out")

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device, bf16_search=True)
    record_outcomes = outcome_recorder(model, device) if args.record_values else None
    _load_library(_library_path())
    engine_config = EngineConfig.load(Path(args.engine))
    rng = random.Random(args.seed)
    for _ in range(args.pair_offset):
        rng.getrandbits(63)
    deals = [rng.getrandbits(63) for _ in range(args.pairs)]
    done = {(row["deal"], row["our_color"]) for row in previous}
    schedule = [(deal, color) for deal in deals for color in (0, 1) if (deal, color) not in done]
    rate = (Budget(args.initial_simulations, 0.9 * args.movetime_ms / 1000, args.candidates)
            if args.simulations is None else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(event="start", games=len(schedule), skipped=len(done), movetime_ms=args.movetime_ms,
                          concurrency=args.concurrency, fixed_simulations=args.simulations)), flush=True)
    if args.batch_inference:
        from .timed_batch import batched_move_evaluator

        evaluator = batched_move_evaluator(model, device, config.batch_size)
    else:
        evaluator = move_evaluator(model, device, config.batch_size, cuda_graphs=args.cuda_graphs,
                                   concurrency=args.concurrency)
    with (evaluator as evaluate,
          ThreadPoolExecutor(max_workers=args.concurrency) as pool, args.out.open("a") as out):
        futures = [pool.submit(play, deal, color, args, evaluate, rate, config, engine_config, record_outcomes)
                   for deal, color in schedule]
        for future in as_completed(futures):
            row = future.result()
            if args.batch_inference:
                row["batch_inference"] = True
            out.write(json.dumps(row) + "\n")
            out.flush()
            log = {key: value for key, value in row.items() if key not in ("actions", "move_values")}
            print(json.dumps(dict(event="game", rate=round(rate.value, 1) if rate else args.simulations, **log)), flush=True)
    rows = [json.loads(line) for line in args.out.read_text().splitlines()]
    print(json.dumps(dict(event="summary", checkpoint=args.checkpoint, movetime_ms=args.movetime_ms,
                          fixed_simulations=args.simulations,
                          **summarize([r for r in rows if (r["deal"], r["our_color"]) in
                                       {(d, c) for d in deals for c in (0, 1)}]))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
