"""Offline paired action ranking under a frozen Jieqi continuation policy."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from random import Random

from jieqi_rl.evaluation_metrics import percentile


@dataclass
class ActionPair:
    root: int
    slots: tuple[int, int]
    returns: list[list[int | None]]


def choose_action_pairs(observations, logits, *, pool_size: int, layouts: int, seed: int) -> list[ActionPair]:
    """Choose pairs by policy logits and random sampling before any oracle games."""
    if pool_size < 0 or pool_size == 1 or layouts < 1:
        raise ValueError("pool size must be zero or at least two, with at least one layout")
    rng = Random(seed)
    pairs = []
    for index, (view, priors) in enumerate(zip(observations, logits, strict=True)):
        count = len(view.legal_actions)
        if count < 2:
            continue
        if len(priors) < count:
            raise ValueError("policy logits must cover every legal slot")
        slots = list(range(count))
        if pool_size:
            slots.sort(key=lambda slot: (-priors[slot], view.legal_actions[slot]))
            slots = slots[:pool_size]
        first, second = rng.sample(slots, k=2)
        pairs.append(ActionPair(index, (first, second), [[None, None] for _ in range(layouts)]))
    return pairs


def paired_branches(roots, observations, pairs, branch, *, seed: int):
    """Supply two independent games built from each common sampled world seed."""
    rng = Random(seed)
    for pair in pairs:
        root, view = roots[pair.root], observations[pair.root]
        for outcomes in pair.returns:
            world_seed = rng.getrandbits(64)
            continuation_seed = rng.getrandbits(64)
            for member, slot in enumerate(pair.slots):
                action = view.legal_actions[slot]

                def make_branch(root=root, turn=view.turn, action=action, world_seed=world_seed,
                                continuation_seed=continuation_seed, outcomes=outcomes, member=member):
                    game = root.game.redeal(Random(world_seed))
                    try:
                        game.step(action)
                        return branch(game, Random(continuation_seed), turn,
                                      lambda value: outcomes.__setitem__(member, value))
                    except BaseException:
                        game.close()
                        raise

                yield make_branch


def _direction(value: float, tie: float) -> int:
    return int(value > tie) - int(value < -tie)


def _interval(values: list[float], *, samples: int, rng: Random) -> list[float] | None:
    if len(values) < 2 or samples == 0:
        return None
    n = len(values)
    estimates = [math.fsum(rng.choices(values, k=n)) / n for _ in range(samples)]
    return [percentile(estimates, 0.025), percentile(estimates, 0.975)]


def ranking_summary(
    pairs: Sequence[ActionPair], score_rows: Mapping[str, Sequence[Sequence[float | None]]],
    *, roots: int, seed: int, bootstrap: int = 2000, score_tie: float = 1e-8, oracle_tie: float = 0.0,
) -> dict:
    """Give equal weight to roots and keep capped branches outside the observed estimand."""
    if min(bootstrap, score_tie, oracle_tie) < 0:
        raise ValueError("bootstrap count and tie tolerances must be nonnegative")
    realized: list[tuple[ActionPair, list[int]]] = []
    outcome_counts = dict(paired_layouts=0, complete_layouts=0, tied_layouts=0, first_better=0, second_better=0,
                          first_capped=0, second_capped=0, both_capped=0)
    outcome_labels = {-1: "loss", 0: "draw", 1: "win"}
    wdl = {member: dict.fromkeys(outcome_labels.values(), 0) for member in ("first", "second")}
    for pair in pairs:
        deltas = []
        for first, second in pair.returns:
            outcome_counts["paired_layouts"] += 1
            outcome_counts["first_capped"] += first is None
            outcome_counts["second_capped"] += second is None
            outcome_counts["both_capped"] += first is None and second is None
            if first is not None and second is not None:
                delta = first - second
                deltas.append(delta)
                outcome_counts["complete_layouts"] += 1
                outcome_counts["tied_layouts"] += delta == 0
                outcome_counts["first_better"] += delta > 0
                outcome_counts["second_better"] += delta < 0
                wdl["first"][outcome_labels[first]] += 1
                wdl["second"][outcome_labels[second]] += 1
        realized.append((pair, deltas))

    def supports_pair(scores, pair):
        return all(scores[pair.root][slot] is not None and math.isfinite(scores[pair.root][slot])
                   for slot in pair.slots)

    def summarize(scores, roots_and_deltas):
        rng = Random(seed)
        directed, agrees = [], []
        coverage = dict(scored_roots=0, scored_roots_with_complete_layouts=0, score_tied_roots=0,
                        oracle_tied_roots=0, non_tied_roots=0)
        for pair, deltas in roots_and_deltas:
            if not supports_pair(scores, pair):
                continue
            first, second = (scores[pair.root][slot] for slot in pair.slots)
            coverage["scored_roots"] += 1
            if not deltas:
                continue
            coverage["scored_roots_with_complete_layouts"] += 1
            predicted = _direction(first - second, score_tie)
            delta = math.fsum(deltas) / len(deltas)
            observed = _direction(delta, oracle_tie)
            coverage["score_tied_roots"] += predicted == 0
            coverage["oracle_tied_roots"] += observed == 0
            if predicted:
                directed.append(predicted * delta)
                if observed:
                    agrees.append(float(predicted == observed))
        coverage["non_tied_roots"] = len(agrees)
        return dict(
            **coverage,
            score_coverage=coverage["scored_roots"] / len(roots_and_deltas) if roots_and_deltas else None,
            agreement=sum(agrees) / len(agrees) if agrees else None,
            agreement_ci95=_interval(agrees, samples=bootstrap, rng=rng),
            mean_preferred_minus_other_wdl=math.fsum(directed) / len(directed) if directed else None,
            mean_preferred_minus_other_wdl_ci95=_interval(directed, samples=bootstrap, rng=rng),
        )

    reports = {name: summarize(scores, realized) for name, scores in score_rows.items()}
    common = ([(pair, deltas) for pair, deltas in realized if all(
        supports_pair(scores, pair) for scores in score_rows.values()
    )] if len(score_rows) > 1 else [])
    return dict(
        roots=roots, roots_with_pair=len(pairs), roots_with_complete_layouts=sum(bool(values) for _, values in realized),
        **outcome_counts, wdl_when_both_complete=wdl, rankings=reports,
        rankings_on_common_support={name: summarize(scores, common) for name, scores in score_rows.items()}
        if len(score_rows) > 1 else None,
    )


def run_action_ranking(
    roots, chooser, play, branch, policy_logits: Callable, rankers: Mapping[str, Callable],
    *, layouts: int, pool_size: int, max_plies: int, batch_size: int, seed: int, bootstrap: int = 2000,
) -> dict:
    if min(max_plies, batch_size) < 1:
        raise ValueError("max_plies and batch_size must be positive")
    observations = [root.game.observe() for root in roots]
    rng = Random(seed)
    pair_seed, layout_seed, bootstrap_seed = (rng.getrandbits(64) for _ in range(3))
    priors = policy_logits(observations) if observations else []
    pairs = choose_action_pairs(observations, priors, pool_size=pool_size, layouts=layouts, seed=pair_seed)
    score_rows = {name: score(observations) if pairs else [] for name, score in rankers.items()}
    if pairs:
        play(paired_branches(roots, observations, pairs, branch, seed=layout_seed),
             chooser, batch_size=batch_size, max_plies=max_plies)
    return ranking_summary(pairs, score_rows, roots=len(observations), seed=bootstrap_seed, bootstrap=bootstrap)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-iteration", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction)
    parser.add_argument("--seed", type=int, default=2026112702)
    parser.add_argument("--roots-per-phase", type=int, default=8)
    parser.add_argument("--source-games-per-phase", type=int)
    parser.add_argument("--late-window", type=int, default=40)
    parser.add_argument("--layouts", type=int, default=24)
    parser.add_argument("--pair-pool", type=int, default=4, help="top policy moves; zero uses all legal moves")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--max-continuation-plies", type=int, default=512)
    parser.add_argument("--policy", choices=("sample", "greedy"), default="sample")
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--ranking", choices=("critic", "search", "both"), default="both")
    parser.add_argument("--search-simulations", type=int, default=48)
    parser.add_argument("--gumbel-candidates", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)
    if min(args.roots_per_phase, args.late_window, args.layouts, args.batch_size, args.max_continuation_plies,
           args.search_simulations, args.gumbel_candidates) < 1:
        parser.error("counts, windows and budgets must be positive")
    if args.pair_pool < 0 or args.pair_pool == 1 or args.bootstrap < 0:
        parser.error("pair-pool must be zero or at least two and bootstrap must be nonnegative")
    source_games = args.source_games_per_phase
    if source_games is not None and source_games < args.roots_per_phase:
        parser.error("source-games-per-phase must be at least roots-per-phase")

    from jieqi_rl.az_search import PUCTSearch
    from jieqi_rl.evaluation import write_report
    from scripts.evaluate_critic import Branch, Continuation, FrozenPolicy, play_branches, select_roots

    policy = FrozenPolicy(args.checkpoint, device=args.device,
                          bf16=(args.device.split(":", 1)[0] in {"cuda", "npu"} if args.bf16 is None else args.bf16),
                          checkpoint_iteration=args.checkpoint_iteration)
    source = Continuation(policy)
    continuation = Continuation(policy, mode=args.policy, temperature=args.temperature)

    def in_batches(predict, observations):
        rows = []
        for first in range(0, len(observations), args.batch_size):
            batch = observations[first:first + args.batch_size]
            values = predict(batch)
            rows.extend(values if values is not None else [tuple(None for _ in v.legal_actions) for v in batch])
        return rows

    rankers = {}
    if args.ranking in {"critic", "both"}:
        rankers["action_q"] = lambda views: in_batches(policy.action_q, views)
    if args.ranking in {"search", "both"}:
        search = PUCTSearch(
            policy.search_predictions, simulations=args.search_simulations, root_selection="gumbel",
            gumbel_candidates=args.gumbel_candidates, gumbel_scale=0, gumbel_c_scale=0.25,
            batch_size=args.batch_size, rng=Random(f"critic/action-ranking/search/{args.seed}"),
        )
        rankers["search_q"] = lambda views: [result.action_q for result in search.evaluate(views)]

    roots, support = select_roots(
        source, roots_per_phase=args.roots_per_phase, source_games_per_phase=source_games or args.roots_per_phase * 4,
        batch_size=args.batch_size, seed=args.seed, late_window=args.late_window,
    )
    with ExitStack() as stack:
        for group in roots.values():
            for root in group:
                stack.callback(root.game.close)
        seeds = Random(f"critic/action-ranking/oracle/{args.seed}")
        ranked = {
            phase: run_action_ranking(
                group, continuation, play_branches, Branch, lambda views: in_batches(policy.logits, views), rankers,
                layouts=args.layouts, pool_size=args.pair_pool, max_plies=args.max_continuation_plies,
                batch_size=args.batch_size, seed=seeds.getrandbits(64), bootstrap=args.bootstrap,
            )
            for phase, group in roots.items()
        }
    report = {
        "checkpoint": args.checkpoint.name, "checkpoint_iteration": policy.iteration,
        "settings": {name: value for name, value in vars(args).items() if name not in {"checkpoint", "out"}},
        "source_support": support, "phases": ranked,
        "estimand": "Completed pairs only, equal-weight roots. WDL is +1/0/-1 for the root mover.",
        "uncertainty": "Percentile bootstrap over roots with eligible measurements, conditional on frozen policies.",
    }
    write_report(args.out, report)
    print(json.dumps({"out": str(args.out), "phases": {phase: data["roots_with_pair"] for phase, data in ranked.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
