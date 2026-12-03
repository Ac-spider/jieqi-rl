"""Paired matches between a PolicyValueNet player and jqe searching to a fixed node budget.

Every deal is played twice with colours swapped. Many games run at once: the network's moves are batched on
one device, and each game owns a jqe process that searches on a worker thread, so the arena is bound by the
CPU cores given to jqe. The network sees only its own side-to-move observation, and any search it runs
resamples what it cannot know through the live game's ``redeal``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .game import Game
from .jqe_data import Jqe
from .model import ModelConfig, PolicyValueNet, encode_batch, expected_outcome, load_policy_state


@dataclass
class Match:
    deal: int
    our_color: int
    game: Game
    engine: Jqe
    moves: list[int] = field(default_factory=list)
    score: float | None = None
    capped: bool = False


def load_model(path: str, device: torch.device, *, bf16_search: bool = False) -> PolicyValueNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = PolicyValueNet(ModelConfig(**checkpoint["model_config"]))
    load_policy_state(model, checkpoint["model"])
    model.to(device).eval()
    if bf16_search:
        model.prepare_bf16_search()
    return model


class NetworkPlayer:
    """Direct policy (argmax), sampled policy, or Gumbel search with the outcome head."""

    def __init__(self, model: PolicyValueNet, device: torch.device, mode: str, simulations: int,
                 candidates: int, seed: int, c_scale: float = 0.5, *, stratified_reveals: bool = False,
                 stratified_captures: bool = False, capture_revisits_only: bool = False, paired_private_histories: bool = False,
                 tree_keys: int = 0, fpu_reduction: float = -1.0, value_offset: float = 0.0,
                 reveal_expectation: int = 0, c_puct: float = 1.5) -> None:
        if mode != "fast" and (stratified_reveals or stratified_captures or capture_revisits_only or paired_private_histories
                                 or tree_keys or fpu_reduction >= 0 or value_offset or reveal_expectation):
            raise ValueError("stratified search requires native fast mode")
        self.model, self.device, self.mode = model, device, mode
        self.rng = random.Random(seed)
        self.search = None
        self.fast = None
        if mode == "fast":
            from .fast_search import SearchConfig, _library_path, _load_library
            from .selfplay import encoded_search_predictions
            _load_library(_library_path())  # load once here, not concurrently from the search threads
            self.fast = (SearchConfig(simulations=simulations, candidates=candidates, gumbel_scale=0.0, c_scale=c_scale,
                                      stratified_reveals=stratified_reveals, stratified_captures=stratified_captures,
                                      capture_revisits_only=capture_revisits_only, paired_private_histories=paired_private_histories,
                                      tree_keys=tree_keys, fpu_reduction=fpu_reduction, value_offset=value_offset,
                                      reveal_expectation=reveal_expectation, c_puct=c_puct),
                         lambda batch: encoded_search_predictions(self.model, batch, self.device), None)
        if mode == "gumbel":
            from .az_search import PUCTSearch
            self.search = PUCTSearch(self.predict, root_selection="gumbel", simulations=simulations,
                                     gumbel_candidates=candidates, gumbel_scale=0.0, batch_size=1024,
                                     prediction_cache_size=0, rng=random.Random(seed))

    @torch.inference_mode()
    def predict(self, observations, *, policy=True):
        batch = encode_batch(observations, self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            if not policy:
                wdl = self.model(batch, include_outcome=True, value_only=True)
                return None, expected_outcome(wdl).cpu().numpy()
            logits, _, wdl = self.model(batch, include_outcome=True, packed_policy=True)
        joined = torch.cat((logits.float(), expected_outcome(wdl)[:, None]), dim=1).cpu().numpy()
        return joined[:, :-1], joined[:, -1]

    def moves(self, matches: list[Match]) -> list[int]:
        if self.fast is not None:
            # Every pending root shares one native engine, so each search wave is one batched network call.
            # Each root mirrors its live game from the deal and moves, and resamples what its mover cannot see.
            from .fast_search import FastEngine, FastGame
            config, evaluator, _ = self.fast
            games = [FastGame.from_game(match.game) for match in matches]
            try:
                with FastEngine(config, capacity=len(games), seed=self.rng.getrandbits(63), selfplay=False) as engine:
                    ids = [engine.add_search(game) for game in games]
                    while batch := engine.request():
                        engine.respond(*evaluator(batch))
                    chosen = {}
                    while (report := engine.harvest_search()) is not None:
                        chosen[report.game_id] = report.result.selected_action
            finally:
                for game in games:
                    game.close()
            return [chosen[identifier] for identifier in ids]
        observations = [match.game.observe() for match in matches]
        if self.search is not None:
            roots = self.search.evaluate(observations, world_factories=[match.game.redeal for match in matches])
            return [root.selected_action for root in roots]
        logits, _ = self.predict(observations)
        chosen = []
        for observation, row in zip(observations, logits, strict=True):
            legal = row[:len(observation.legal_actions)].astype(np.float64)
            if self.mode == "sample":
                weights = np.exp(legal - legal.max())
                slot = self.rng.choices(range(len(legal)), weights=weights)[0]
            else:
                slot = int(legal.argmax())
            chosen.append(observation.legal_actions[slot])
        return chosen


def run(args) -> dict:
    device = torch.device(args.device)
    player = NetworkPlayer(load_model(args.checkpoint, device, bf16_search=True), device, args.mode, args.simulations,
                           args.candidates, args.seed, args.c_scale, stratified_reveals=args.stratified_reveals,
                           stratified_captures=args.stratified_captures, capture_revisits_only=args.capture_revisits_only,
                           paired_private_histories=args.paired_private_histories,
                           tree_keys=args.tree_keys, fpu_reduction=args.fpu_reduction,
                           value_offset=args.value_offset)
    rng = random.Random(args.seed)
    deals = [rng.getrandbits(63) for _ in range(args.pairs)]
    schedule = [(deal, color) for deal in deals for color in (0, 1)]
    engines = [Jqe([args.jqe_binary], args.jqe_net, args.hash) for _ in range(min(args.concurrency, len(schedule)))]
    pool = ThreadPoolExecutor(max_workers=len(engines))
    free = list(engines)
    active: list[Match] = []
    finished: list[Match] = []
    started = time.monotonic()

    def admit():
        while schedule and free:
            deal, color = schedule.pop(0)
            engine = free.pop()
            engine.new_game()
            active.append(Match(deal, color, Game(deal), engine))

    admit()
    try:
        while active:
            ours = [match for match in active if match.game.turn == match.our_color]
            theirs = [match for match in active if match.game.turn != match.our_color]
            futures = [pool.submit(match.engine.search, match.game.observe(), args.nodes) for match in theirs]
            chosen = player.moves(ours) if ours else []
            for match, action in zip(ours, chosen, strict=True):
                if action not in match.game.observe().legal_actions:
                    raise RuntimeError(f"the network chose an illegal move {action}")
                match.game.step(action)
                match.moves.append(action)
            for match, future in zip(theirs, futures, strict=True):
                label = future.result()
                if label.action not in match.game.observe().legal_actions:
                    raise RuntimeError(f"jqe chose an illegal move {label.action}")
                match.game.step(label.action)
                match.moves.append(label.action)
            for match in list(active):
                outcome = match.game.outcome
                if outcome is None and len(match.moves) < args.max_plies:
                    continue
                match.capped = outcome is None
                sign = 1 if match.our_color == 0 else -1
                match.score = 0.5 if outcome is None else (1 + sign * outcome) / 2
                match.game.close()
                active.remove(match)
                finished.append(match)
                free.append(match.engine)
            admit()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        for engine in engines:
            engine.close()
        for match in active:
            match.game.close()
    report = summarize(finished, args, time.monotonic() - started)
    report.update(tree_keys=args.tree_keys, fpu_reduction=args.fpu_reduction, value_offset=args.value_offset,
                  paired_private_histories=args.paired_private_histories, capture_revisits_only=args.capture_revisits_only, stratified_reveals=args.stratified_reveals, stratified_captures=args.stratified_captures,
                  candidates=args.candidates, c_scale=args.c_scale, seed=args.seed)
    return report


def summarize(finished: list[Match], args, seconds: float) -> dict:
    by_deal: dict[int, list[float]] = {}
    for match in finished:
        by_deal.setdefault(match.deal, []).append(match.score)
    pairs = [sum(scores) / 2 for scores in by_deal.values() if len(scores) == 2]
    scores = [match.score for match in finished]
    mean = sum(pairs) / len(pairs) if pairs else None
    interval = None
    if len(set(pairs)) > 1:
        rng = random.Random(981655)
        replicates = sorted(sum(rng.choices(pairs, k=len(pairs))) / len(pairs) for _ in range(4000))
        interval = [replicates[100], replicates[3899]]

    def elo(score):
        return None if score is None or not 0 < score < 1 else round(-400 * math.log10(1 / score - 1), 1)

    return dict(
        checkpoint=args.checkpoint, mode=args.mode, simulations=args.simulations if args.mode in ("gumbel", "fast") else None,
        jqe_nodes=args.nodes, pairs=len(pairs), games=len(scores),
        wins=scores.count(1.0), draws=scores.count(0.5), losses=scores.count(0.0),
        capped=sum(match.capped for match in finished),
        red_score=np.mean([m.score for m in finished if m.our_color == 0]).item() if finished else None,
        black_score=np.mean([m.score for m in finished if m.our_color == 1]).item() if finished else None,
        score=mean, score_95=interval, elo=elo(mean), elo_95=[elo(x) for x in interval] if interval else None,
        mean_plies=float(np.mean([len(m.moves) for m in finished])) if finished else None, seconds=round(seconds, 1),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=("direct", "sample", "gumbel", "fast"), default="direct",
                        help="fast is the native Gumbel search used by self-play")
    parser.add_argument("--c-scale", type=float, default=0.5)
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--stratified-reveals", action="store_true")
    parser.add_argument("--stratified-captures", action="store_true")
    parser.add_argument("--capture-revisits-only", action="store_true")
    parser.add_argument("--paired-private-histories", action="store_true")
    parser.add_argument("--tree-keys", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--fpu-reduction", type=float, default=-1.0)
    parser.add_argument("--value-offset", type=float, default=0.0)
    parser.add_argument("--jqe-binary", required=True)
    parser.add_argument("--jqe-net", required=True)
    parser.add_argument("--nodes", type=int, default=5000)
    parser.add_argument("--hash", type=int, default=32)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=8, help="games at once, one jqe process each")
    parser.add_argument("--max-plies", type=int, default=600)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--out", type=Path)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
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
