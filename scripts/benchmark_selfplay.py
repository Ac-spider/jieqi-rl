"""Measure native self-play with a constant evaluator and a small CPU model.

Run from the repository root with ``python -m scripts.benchmark_selfplay``.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

import numpy as np
import torch

from jieqi_rl.fast_search import FastEngine, SearchConfig
from jieqi_rl.model import ModelConfig, PolicyValueNet
from jieqi_rl.selfplay import encoded_search_predictions


def measure_lane(config, games, seed, model):
    constant_logits = np.zeros((), dtype=np.float32)
    constant_value = np.zeros((), dtype=np.float32)
    positions = finished = 0
    with FastEngine(config, capacity=games, seed=seed) as engine:
        for offset in range(games):
            engine.add_game(seed + offset)
        while engine.active_games:
            batch = engine.request()
            if len(batch):
                if model is None:
                    width = batch.legal_actions.shape[1]
                    predictions = (np.broadcast_to(constant_logits, (len(batch), width)),
                                   np.broadcast_to(constant_value, (len(batch),)))
                else:
                    predictions = encoded_search_predictions(model, batch, "cpu")
                engine.respond(*predictions)
            rows, completed = engine.harvest()
            positions += len(rows)
            finished += len(completed)
        simulations = engine.simulations
    if finished != games:
        raise RuntimeError(f"expected {games} complete games, got {finished}")
    return simulations, positions, finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", choices=("both", "trivial", "small"), default="both")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--games-per-engine", type=int, default=16)
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--max-plies", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.threads, args.games_per_engine, args.simulations, args.candidates, args.max_plies) < 1:
        parser.error("threads, games, simulations, candidates and max plies must be positive")
    if args.seed < 0:
        parser.error("seed must be nonnegative")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    config = SearchConfig(simulations=args.simulations, candidates=args.candidates, max_plies=args.max_plies)
    modes = ("trivial", "small") if args.evaluator == "both" else (args.evaluator,)
    for mode in modes:
        model = PolicyValueNet(ModelConfig.small()).eval() if mode == "small" else None
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            futures = [pool.submit(measure_lane, config, args.games_per_engine,
                                   args.seed + lane * args.games_per_engine, model)
                       for lane in range(args.threads)]
            simulations, positions, games = map(sum, zip(*(future.result() for future in futures)))
        seconds = perf_counter() - start
        print(json.dumps(dict(
            evaluator=mode, threads=args.threads, games_per_engine=args.games_per_engine,
            simulations_per_root=args.simulations, candidates=args.candidates, max_plies=args.max_plies,
            games=games, positions=positions, simulations=simulations, seconds=round(seconds, 3),
            simulations_per_second=round(simulations / seconds, 1),
            simulations_per_second_per_thread=round(simulations / seconds / args.threads, 1),
        )), flush=True)


if __name__ == "__main__":
    main()
