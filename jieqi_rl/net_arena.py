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


class HybridNet(torch.nn.Module):
    """One checkpoint's policy with another checkpoint's value heads, to tell which head changed strength."""

    def __init__(self, policy: torch.nn.Module, value: torch.nn.Module) -> None:
        super().__init__()
        self.policy_net, self.value_net = policy, value

    def forward(self, batch, *, include_outcome: bool = False, packed_policy: bool = False, value_only: bool = False):
        value = self.value_net(batch, include_outcome=include_outcome, value_only=True)
        if value_only:
            return value
        logits = self.policy_net(batch, packed_policy=packed_policy)[0]
        shaped = self.value_net(batch, value_only=True)
        return (logits, shaped, value) if include_outcome else (logits, shaped)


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
    models = [load_model(args.a, device, bf16_search=True), load_model(args.b, device, bf16_search=True)]
    if args.a_value:
        models[0] = HybridNet(models[0], load_model(args.a_value, device, bf16_search=True)).eval()
    budgets = (args.simulations, args.b_simulations if args.b_simulations is not None else args.simulations)
    widths = (args.candidates, args.b_candidates if args.b_candidates is not None else args.candidates)
    players = [NetworkPlayer(model, device, args.mode, budgets[index], widths[index], args.seed + index,
                             args.c_scale, stratified_reveals=args.stratified_reveals,
                             stratified_captures=(args.a_stratified_captures, args.b_stratified_captures)[index],
                             capture_revisits_only=(args.a_capture_revisits_only, args.b_capture_revisits_only)[index],
                             paired_private_histories=(args.a_paired_private_histories, args.b_paired_private_histories)[index],
                             tree_keys=(args.a_tree_keys, args.b_tree_keys)[index],
                             fpu_reduction=(args.a_fpu_reduction, args.b_fpu_reduction)[index],
                             value_offset=(args.a_value_offset, args.b_value_offset)[index],
                             reveal_expectation=(args.a_reveal_expectation, args.b_reveal_expectation)[index],
                             c_puct=(args.a_c_puct, args.b_c_puct)[index])
               for index, model in enumerate(models)]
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
    report.update(a=args.a, b=args.b, a_value=args.a_value, candidates=args.candidates,
                  c_scale=args.c_scale, seed=args.seed, b_simulations=budgets[1], stratified_reveals=args.stratified_reveals,
                  a_stratified_captures=args.a_stratified_captures, b_stratified_captures=args.b_stratified_captures,
                  a_capture_revisits_only=args.a_capture_revisits_only, b_capture_revisits_only=args.b_capture_revisits_only,
                  a_paired_private_histories=args.a_paired_private_histories,
                  b_paired_private_histories=args.b_paired_private_histories, b_candidates=widths[1],
                  a_tree_keys=args.a_tree_keys, b_tree_keys=args.b_tree_keys,
                  a_fpu_reduction=args.a_fpu_reduction, b_fpu_reduction=args.b_fpu_reduction,
                  a_value_offset=args.a_value_offset, b_value_offset=args.b_value_offset,
                  a_reveal_expectation=args.a_reveal_expectation, b_reveal_expectation=args.b_reveal_expectation,
                  a_c_puct=args.a_c_puct, b_c_puct=args.b_c_puct)
    for key in ("jqe_nodes", "checkpoint"):
        report.pop(key, None)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="checkpoint whose score is reported")
    parser.add_argument("--b", required=True, help="reference checkpoint")
    parser.add_argument("--a-value", help="take player A's value heads from this checkpoint instead")
    parser.add_argument("--mode", choices=("direct", "sample", "fast"), default="fast")
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--b-simulations", type=int, help="native simulation budget for B (default: same as A)")
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--b-candidates", type=int, help="native root candidate count for B (default: same as A)")
    parser.add_argument("--a-paired-private-histories", action="store_true")
    parser.add_argument("--b-paired-private-histories", action="store_true")
    parser.add_argument("--a-tree-keys", type=int, choices=(0, 1, 2), default=0,
                        help="0 mover views (original), 1 public opponent nodes, 2 root-relative views")
    parser.add_argument("--b-tree-keys", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--a-fpu-reduction", type=float, default=-1.0,
                        help="interior first-play urgency; negative keeps 0 for unvisited moves")
    parser.add_argument("--b-fpu-reduction", type=float, default=-1.0)
    parser.add_argument("--a-value-offset", type=float, default=0.0,
                        help="added to every network value from its mover's side inside the search")
    parser.add_argument("--b-value-offset", type=float, default=0.0)
    parser.add_argument("--a-reveal-expectation", type=int, default=0,
                        help="flips 1..N plies below the root: first visit backs up the mean over identities")
    parser.add_argument("--b-reveal-expectation", type=int, default=0)
    parser.add_argument("--a-c-puct", type=float, default=1.5, help="interior PUCT exploration constant")
    parser.add_argument("--b-c-puct", type=float, default=1.5)
    parser.add_argument("--a-capture-revisits-only", action="store_true")
    parser.add_argument("--b-capture-revisits-only", action="store_true")
    parser.add_argument("--c-scale", type=float, default=0.5)
    parser.add_argument("--stratified-reveals", action="store_true", help="enable mover reveal stratification for both players")
    parser.add_argument("--a-stratified-captures", action="store_true", help="enable dark capture stratification for A")
    parser.add_argument("--b-stratified-captures", action="store_true", help="enable dark capture stratification for B")
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--max-plies", type=int, default=600)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.b_simulations is not None and (args.mode != "fast" or args.b_simulations < 1):
        parser.error("--b-simulations requires fast mode and a positive budget")
    if args.b_candidates is not None and (args.mode != "fast" or args.b_candidates < 1):
        parser.error("--b-candidates requires fast mode and a positive width")
    return args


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
