"""Evaluate frozen rules WDL with repeated, mover-conditioned Jieqi continuations."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import json
from math import fsum, isfinite, log
from pathlib import Path
from random import Random
import sys
from time import monotonic

import numpy as np
import torch

from jieqi_rl.az_search import PUCTSearch
from jieqi_rl.evaluation import write_report
from jieqi_rl.game import Game, Observation
from jieqi_rl.model import ModelConfig, PolicyValueNet, encode_batch, expected_outcome, load_policy_state


PHASE_STARTS = (("opening", 0), ("middle", 40), ("late", 120))
OUTCOMES = (1, 0, -1)


class FrozenPolicy:
    def __init__(self, checkpoint: Path, *, device: str, bf16: bool, checkpoint_iteration: int | None = None):
        if device.split(":", 1)[0] == "npu":
            import torch_npu  # noqa: F401
        self.device = torch.device(device)
        self.bf16 = bf16
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        iteration = payload.get("iteration")
        if iteration is not None and (type(iteration) is not int or iteration < 0):
            raise ValueError("Checkpoint iteration metadata must be a nonnegative integer")
        if checkpoint_iteration is not None and iteration is not None and checkpoint_iteration != iteration:
            raise ValueError("The requested iteration does not match checkpoint metadata")
        self.iteration = iteration if iteration is not None else checkpoint_iteration
        self.model = PolicyValueNet(ModelConfig(**payload["model_config"]))
        if not load_policy_state(self.model, payload["model"]):
            raise ValueError("Critic evaluation requires a trained rules-outcome head")
        self.has_action_q = any(name.startswith("action_q.") for name in payload["model"])
        self.model.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def logits(self, observations: Sequence[Observation]) -> np.ndarray:
        batch = encode_batch(observations, self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            logits, _ = self.model(batch, packed_policy=True)
        return logits.float().cpu().numpy()

    @torch.inference_mode()
    def wdl(self, observations: Sequence[Observation]) -> np.ndarray:
        batch = encode_batch(observations, self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            logits = self.model(batch, include_outcome=True, value_only=True)
        return logits.softmax(dim=-1).cpu().numpy()

    @torch.inference_mode()
    def action_q(self, observations: Sequence[Observation]) -> np.ndarray | None:
        if not self.has_action_q:
            return None
        batch = encode_batch(observations, self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            _, _, action_q = self.model(batch, packed_policy=True, include_action_q=True)
        return action_q.float().cpu().numpy()

    @torch.inference_mode()
    def search_predictions(
        self, observations: Sequence[Observation], *, policy: bool = True, action_q_bias: float = 0.,
    ):
        batch = encode_batch(observations, self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            if not policy:
                wdl = self.model(batch, include_outcome=True, value_only=True)
                return None, expected_outcome(wdl).cpu().numpy()
            if action_q_bias:
                if not self.has_action_q:
                    raise ValueError("Gumbel root action-Q bias requires a trained action-Q head")
                logits, _, wdl, action_q = self.model(batch, include_outcome=True, packed_policy=True,
                                                     include_action_q=True)
                logits = logits.float() + action_q_bias * action_q.float()
            else:
                logits, _, wdl = self.model(batch, include_outcome=True, packed_policy=True)
        result = torch.cat((logits.float(), expected_outcome(wdl)[:, None]), dim=1).cpu().numpy()
        return result[:, :-1], result[:, -1]


class Continuation:
    def __init__(
        self, policy: FrozenPolicy, *, mode: str = "sample", temperature: float = 1,
        simulations: int = 12, max_simulations: int | None = None, gumbel_candidates: int = 3,
        adaptive_margin: float = 0.12, gumbel_c_scale: float = 0.25, root_noise: float = 0,
        action_q_bias: float = 0.,
        tactical: bool = True, batch_size: int = 96, seed: int = 0,
    ):
        if mode not in {"sample", "greedy", "gumbel"} or not isfinite(temperature) or temperature <= 0:
            raise ValueError("Select sample, greedy or gumbel and a positive finite temperature")
        self.policy = policy
        self.mode = mode
        self.temperature = temperature
        self.tactical = tactical
        self.search = None
        if mode == "gumbel":
            if not isfinite(action_q_bias) or action_q_bias < 0 or action_q_bias and not policy.has_action_q:
                raise ValueError("Action-Q bias must be nonnegative and requires the optional trained head")

            def root_evaluator(observations, *, policy: bool = True):
                return self.policy.search_predictions(observations, policy=policy, action_q_bias=action_q_bias)

            self.search = PUCTSearch(
                policy.search_predictions, root_selection="gumbel", simulations=simulations,
                max_simulations=max_simulations, adaptive_margin=adaptive_margin, gumbel_candidates=gumbel_candidates,
                gumbel_c_scale=gumbel_c_scale, gumbel_scale=root_noise, batch_size=batch_size,
                root_evaluator=root_evaluator if action_q_bias else None,
                prediction_cache_size=4096, rng=Random(f"critic/search/{seed}"),
            )

    def select(self, games: Sequence[Game], rngs: Sequence[Random]) -> list[int]:
        observations = [game.observe() for game in games]
        if self.search is not None:
            results = self.search.evaluate(
                observations, world_factories=[game.redeal for game in games],
                tactical_factories=[game.tactical_outcomes for game in games] if self.tactical else None,
            )
            if any(result.selected_action is None for result in results):
                raise ValueError("Gumbel search did not select an action")
            return [int(result.selected_action) for result in results]
        logits = self.policy.logits(observations)
        actions = []
        for view, rng, row in zip(observations, rngs, logits, strict=True):
            legal = view.legal_actions
            values = row[:len(legal)]
            if not np.isfinite(values).all():
                raise ValueError("Frozen policy produced a nonfinite legal logit")
            if self.mode == "greedy":
                actions.append(legal[int(values.argmax())])
            else:
                weights = np.exp((values - values.max()) / self.temperature)
                actions.append(rng.choices(legal, weights=weights, k=1)[0])
        return actions


@dataclass(slots=True)
class Root:
    game: Game
    seed: int
    phase: str
    target_ply: int


def select_roots(
    choose: Continuation, *, roots_per_phase: int, source_games_per_phase: int,
    batch_size: int, seed: int, late_window: int,
) -> tuple[dict[str, list[Root]], dict[str, dict]]:
    """Make fixed source requests before observing play, and select by source order."""
    roots = {phase: [] for phase, _ in PHASE_STARTS}
    diagnostics = {}
    deal_seeds = set()
    starts = [ply for _, ply in PHASE_STARTS] + [120 + late_window]
    try:
        for (phase, lower), upper in zip(PHASE_STARTS, starts[1:], strict=True):
            seen = set()
            stats = Counter(source_games=0, reached_target=0, selected_roots=0, duplicate_roots=0)
            diagnostics[phase] = {"source_ply_min": lower, "source_ply_max": upper - 1, **stats}
            # Commit candidates in this order. A game can contribute at most its single preselected ply.
            requests = Random(f"critic/source/{seed}/{phase}")
            for first in range(0, source_games_per_phase, batch_size):
                if len(roots[phase]) == roots_per_phase:
                    break
                candidates = []
                try:
                    for index in range(first, min(first + batch_size, source_games_per_phase)):
                        deal = requests.getrandbits(64)
                        while deal in deal_seeds:
                            deal = requests.getrandbits(64)
                        deal_seeds.add(deal)
                        target = requests.randrange(lower, upper)
                        rng = Random(f"critic/source-policy/{seed}/{phase}/{index}")
                        candidates.append((Root(Game(deal), deal, phase, target), rng))
                    stats["source_games"] += len(candidates)
                    active = [(root, rng) for root, rng in candidates if root.target_ply > 0]
                    for step in range(1, upper):
                        if not active:
                            break
                        actions = choose.select([root.game for root, _ in active], [rng for _, rng in active])
                        for (root, _), action in zip(active, actions, strict=True):
                            root.game.step(action)
                        active = [(root, rng) for root, rng in active
                                  if root.game.outcome is None and step < root.target_ply]
                    kept = []
                    for root, _ in candidates:
                        if root.game.outcome is not None:
                            continue
                        view = root.game.observe()
                        if len(view.history) != root.target_ply:
                            raise ValueError("Source play did not reach its preselected position")
                        stats["reached_target"] += 1
                        if view in seen:
                            stats["duplicate_roots"] += 1
                        elif len(roots[phase]) < roots_per_phase:
                            seen.add(view)
                            roots[phase].append(root)
                            kept.append(root)
                    stats["selected_roots"] += len(kept)
                finally:
                    selected = {id(root) for root in roots[phase]}
                    for root, _ in candidates:
                        if id(root) not in selected:
                            root.game.close()
            diagnostics[phase].update(stats)
    except BaseException:
        for phase_roots in roots.values():
            for root in phase_roots:
                root.game.close()
        raise
    return roots, diagnostics


@dataclass(slots=True)
class Branch:
    game: Game
    rng: Random
    root_turn: int
    record: Callable[[int | None], None]
    plies: int = 0


def play_branches(
    pending: Iterable[Callable[[], Branch]], choose: Continuation, *, batch_size: int, max_plies: int,
) -> None:
    """Fill the batch with independent branches and count only rules adjudications."""
    jobs = iter(pending)
    active: list[Branch] = []
    exhausted = False
    try:
        while active or not exhausted:
            while len(active) < batch_size and not exhausted:
                prepare = next(jobs, None)
                if prepare is None:
                    exhausted = True
                else:
                    active.append(prepare())
            survivors = []
            for branch in active:
                outcome = branch.game.outcome
                if outcome is not None:
                    branch.record(outcome if branch.root_turn == 0 else -outcome)
                elif branch.plies < max_plies:
                    survivors.append(branch)
                    continue
                else:
                    branch.record(None)
                branch.game.close()
            active = survivors
            if not active:
                continue
            actions = choose.select([branch.game for branch in active], [branch.rng for branch in active])
            for branch, action in zip(active, actions, strict=True):
                branch.game.step(action)
                branch.plies += 1
    finally:
        for branch in active:
            branch.game.close()


@dataclass(slots=True)
class RootResult:
    phase: str
    source_seed: str
    ply: int
    turn: int
    predicted_wdl: tuple[float, float, float]
    counts: Counter
    in_check: bool = False

    def report(self) -> dict:
        complete = sum(self.counts[outcome] for outcome in OUTCOMES)
        empirical = [self.counts[outcome] / complete for outcome in OUTCOMES] if complete else None
        return {
            "phase": self.phase, "source_seed": self.source_seed, "ply": self.ply, "turn": self.turn,
            "in_check": self.in_check,
            "predicted_wdl": self.predicted_wdl, "empirical_wdl": empirical,
            "wdl_counts": [self.counts[outcome] for outcome in OUTCOMES],
            "repeats_completed": complete, "repeats_capped": self.counts[None],
        }


def summarize_roots(results: Sequence[RootResult], bins: int = 10) -> dict:
    """Equal-root averages on completed branches; K correction uses the per-root sample variance."""
    by_metric = {name: [] for name in (
        "projected_v_mae", "projected_v_bias", "finite_k_corrected_projected_v_squared_error",
        "mean_within_root_outcome_variance", "multiclass_brier", "nll", "empirical_wdl_kl", "top_class_accuracy",
    )}
    confidence_bins = [[] for _ in range(bins)]
    completed = capped = exact_k_roots = 0
    outcome_totals = [0, 0, 0]
    completed_counts = tuple(sum(result.counts[outcome] for result in results) for outcome in OUTCOMES)
    total_completed = sum(completed_counts)
    marginal_brier, marginal_nll = [], []
    for result in results:
        counts = [result.counts[outcome] for outcome in OUTCOMES]
        n = sum(counts)
        capped += result.counts[None]
        completed += n
        outcome_totals = [a + b for a, b in zip(outcome_totals, counts, strict=True)]
        if not n:
            continue
        exact_k_roots += result.counts[None] == 0
        predicted = result.predicted_wdl
        observed = [count / n for count in counts]
        # Fit the constant predictor on the other roots, with half a count per class.
        remaining = total_completed - n
        if remaining:
            marginal = [(total - count + 0.5) / (remaining + 1.5)
                        for total, count in zip(completed_counts, counts, strict=True)]
            marginal_brier.append(fsum(p * p - 2 * p * f for p, f in zip(marginal, observed, strict=True)) + 1)
            marginal_nll.append(-fsum(f * log(p) for p, f in zip(marginal, observed, strict=True)))
        empirical_v = observed[0] - observed[2]
        difference = predicted[0] - predicted[2] - empirical_v
        by_metric["projected_v_mae"].append(abs(difference))
        by_metric["projected_v_bias"].append(difference)
        if n >= 2:
            squared = fsum(count * (label - empirical_v) ** 2 for label, count in zip(OUTCOMES, counts, strict=True))
            variance = squared / (n - 1)
            by_metric["finite_k_corrected_projected_v_squared_error"].append(difference ** 2 - variance / n)
            by_metric["mean_within_root_outcome_variance"].append(variance)
        by_metric["multiclass_brier"].append(
            fsum(prob * prob for prob in predicted) + 1 - 2 * fsum(p * f for p, f in zip(predicted, observed, strict=True))
        )
        nll = -fsum(f * log(max(p, 1e-12)) for p, f in zip(predicted, observed, strict=True))
        entropy = -fsum(f * log(f) for f in observed if f)
        by_metric["nll"].append(nll)
        by_metric["empirical_wdl_kl"].append(nll - entropy)
        top_class = max(range(len(predicted)), key=predicted.__getitem__)
        confidence = predicted[top_class]
        by_metric["top_class_accuracy"].append(observed[top_class])
        confidence_bins[min(bins - 1, int(confidence * bins))].append((confidence, observed[top_class]))
    scored = len(by_metric["projected_v_mae"])
    reliability = []
    for index, rows in enumerate(confidence_bins):
        if rows:
            reliability.append({
                "lower": index / bins, "upper": (index + 1) / bins, "roots": len(rows),
                "confidence": fsum(p for p, _ in rows) / len(rows),
                "empirical_top_class_rate": fsum(f for _, f in rows) / len(rows),
            })
    return {
        "roots_selected": len(results), "roots_with_completed_outcomes": scored,
        "roots_with_all_repeats_completed": exact_k_roots,
        "roots_with_k_correction": len(by_metric["finite_k_corrected_projected_v_squared_error"]),
        "repeats_completed": completed, "repeats_capped": capped, "wdl_counts": outcome_totals,
        **{name: fsum(values) / len(values) if values else None for name, values in by_metric.items()},
        "leave_one_root_out_marginal": {
            "multiclass_brier": fsum(marginal_brier) / len(marginal_brier) if marginal_brier else None,
            "nll": fsum(marginal_nll) / len(marginal_nll) if marginal_nll else None,
        },
        "top_class_ece": fsum(
            row["roots"] * abs(row["confidence"] - row["empirical_top_class_rate"]) for row in reliability
        ) / scored if scored else None,
        "top_class_reliability": reliability,
    }


def evaluate(args: argparse.Namespace) -> dict:
    start = monotonic()
    policy = FrozenPolicy(
        args.checkpoint, device=args.device, bf16=args.bf16, checkpoint_iteration=args.checkpoint_iteration,
    )
    scorer_path = args.checkpoint.resolve()
    source_path = (args.source_checkpoint or scorer_path).resolve()
    continuation_path = (args.continuation_checkpoint or scorer_path).resolve()
    source_policy = policy if source_path == scorer_path else FrozenPolicy(
        source_path, device=args.device, bf16=args.bf16,
    )
    if continuation_path == source_path:
        continuation_policy = source_policy
    elif continuation_path == scorer_path:
        continuation_policy = policy
    else:
        continuation_policy = FrozenPolicy(continuation_path, device=args.device, bf16=args.bf16)
    source = Continuation(source_policy)
    continuation = Continuation(
        continuation_policy, mode=args.policy, temperature=args.temperature, simulations=args.simulations,
        max_simulations=args.max_simulations, gumbel_candidates=args.gumbel_candidates,
        adaptive_margin=args.adaptive_margin, gumbel_c_scale=args.gumbel_c_scale, root_noise=args.root_noise,
        tactical=args.tactical, action_q_bias=args.action_q_bias, batch_size=args.batch_size, seed=args.seed,
    )
    roots, source_support = select_roots(
        source, roots_per_phase=args.roots_per_phase, source_games_per_phase=args.source_games_per_phase,
        batch_size=args.batch_size, seed=args.seed, late_window=args.late_window,
    )
    root_seconds = monotonic() - start
    print(f"Roots ready after {root_seconds:.1f} s: {source_support}", file=sys.stderr, flush=True)
    selected = [root for group in roots.values() for root in group]
    try:
        results = []
        for first in range(0, len(selected), args.batch_size):
            chunk = selected[first:first + args.batch_size]
            predictions = policy.wdl([root.game.observe() for root in chunk])
            if not np.isfinite(predictions).all() or (predictions < 0).any() or (
                not np.allclose(predictions.sum(axis=1), 1.0)
            ):
                raise ValueError("Frozen critic produced invalid WDL probabilities")
            for root, predicted in zip(chunk, predictions, strict=True):
                results.append(RootResult(
                    root.phase, str(root.seed), root.target_ply, root.game.turn,
                    tuple(float(prob) for prob in predicted), Counter(), root.game.observe().in_check,
                ))

        def prepare(root: Root, result: RootResult, repeat: int) -> Branch:
            deal = Random(f"critic/redeal/{args.seed}/{root.seed}/{repeat}")
            moves = Random(f"critic/continuation/{args.seed}/{root.seed}/{repeat}")
            return Branch(root.game.redeal(deal), moves, result.turn, lambda outcome: result.counts.update([outcome]))

        # Spread each repeat across phase roots before starting the next repeat.
        jobs = (lambda root=root, result=result, repeat=repeat: prepare(root, result, repeat)
                for repeat in range(args.repeats) for root, result in zip(selected, results, strict=True))
        play_branches(jobs, continuation, batch_size=args.batch_size, max_plies=args.max_continuation_plies)
    finally:
        for root in selected:
            root.game.close()
    settings = {
        "checkpoint": args.checkpoint.name, "checkpoint_iteration": policy.iteration, "seed": args.seed,
        "device": args.device, "bf16": args.bf16, "roots_per_phase_requested": args.roots_per_phase,
        "source_games_per_phase_at_most": args.source_games_per_phase,
        "source_policy": {"mode": "sample", "temperature": 1, "checkpoint": source_path.name},
        "continuation_policy": {"mode": args.policy, "checkpoint": continuation_path.name},
        "batch_size": args.batch_size,
        "repeats_per_root_requested": args.repeats, "max_continuation_plies": args.max_continuation_plies,
        "late_ply_sample_window": args.late_window, "ece_bins": args.ece_bins,
        "outcome_order": ["win", "draw", "loss"], "outcome_perspective": "root side to move",
        "root_distribution": "frozen source policy, distinct deal seeds, preselected ply, conditional on reaching ply",
        "posterior": "uniform hidden-layout resampling consistent with the mover's observation",
        "metric_weighting": "equal root weight; only rule-terminal branches; K correction requires at least 2",
        "empirical_wdl_kl": "plug-in KL from rollout frequencies to predicted WDL; upward-biased at finite K",
        "danger_subgroup": "root side to move in check; can overlap every phase",
    }
    if args.policy == "sample":
        settings["continuation_policy"]["temperature"] = args.temperature
    if args.policy == "gumbel":
        settings["continuation_policy"].update(
            simulations=args.simulations, max_simulations=args.max_simulations or args.simulations,
            candidates=args.gumbel_candidates, adaptive_margin=args.adaptive_margin,
            gumbel_c_scale=args.gumbel_c_scale, root_noise=args.root_noise, tactical=args.tactical,
            action_q_bias=args.action_q_bias,
        )
    danger = [result for result in results if result.in_check]
    return {
        "settings": settings, "runtime_seconds": monotonic() - start, "source_runtime_seconds": root_seconds,
        "phases": {phase: {"source": source_support[phase],
                           **summarize_roots([result for result in results if result.phase == phase], args.ece_bins)}
                   for phase in roots},
        "subgroups": {"in_check": {"phase_roots": {phase: sum(root.phase == phase for root in danger)
                                                     for phase in roots},
                                    **summarize_roots(danger, args.ece_bins)}},
        "all": summarize_roots(results, args.ece_bins), "roots": [result.report() for result in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-iteration", type=int)
    parser.add_argument("--source-checkpoint", type=Path, help="freeze the policy generating evaluation roots")
    parser.add_argument("--continuation-checkpoint", type=Path, help="freeze both continuation players")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction)
    parser.add_argument("--seed", type=int, default=2026112701)
    parser.add_argument("--roots-per-phase", type=int, default=12)
    parser.add_argument("--source-games-per-phase", type=int, help="max candidates per phase; default 4x requested roots")
    parser.add_argument("--late-window", type=int, default=40, help="sample late root plies uniformly from 120 to 119+N")
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--max-continuation-plies", type=int, default=320)
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--policy", choices=("sample", "greedy", "gumbel"), default="sample")
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--simulations", type=int, default=12)
    parser.add_argument("--max-simulations", type=int)
    parser.add_argument("--gumbel-candidates", type=int, default=3)
    parser.add_argument("--adaptive-margin", type=float, default=0.12)
    parser.add_argument("--gumbel-c-scale", type=float, default=0.25)
    parser.add_argument("--action-q-bias", type=float, default=0)
    parser.add_argument("--root-noise", type=float, default=0)
    parser.add_argument("--tactical", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.bf16 is None:
        args.bf16 = args.device.split(":", 1)[0] in {"cuda", "npu"}
    if args.source_games_per_phase is None:
        args.source_games_per_phase = 4 * args.roots_per_phase
    if min(args.roots_per_phase, args.late_window, args.repeats, args.batch_size, args.max_continuation_plies,
           args.ece_bins) < 1 or args.source_games_per_phase < args.roots_per_phase:
        parser.error("require positive counts and enough source games for the requested roots")
    if args.checkpoint_iteration is not None and args.checkpoint_iteration < 0:
        parser.error("checkpoint iteration must be nonnegative")
    report = evaluate(args)
    write_report(args.out, report)
    print(json.dumps({key: report[key] for key in ("settings", "runtime_seconds", "phases", "subgroups", "all")}, indent=2))
    return 0 if report["all"]["roots_with_completed_outcomes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
