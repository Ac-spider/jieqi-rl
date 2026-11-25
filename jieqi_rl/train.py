"""Synchronous PPO with frozen league opponents, shaped advantages and DDP support."""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .diagnostics import POLICY_TOTALS, WDL_TOTALS, policy_rows, summarize_policy, summarize_wdl, wdl_totals
from .game import Game
from .league import Snapshot, choose_snapshots
from .model import ModelConfig, PolicyValueNet, collate, encode_observation, expected_outcome, load_policy_state
from .ppo import Decision, Sample, episode_samples, ppo_terms
from .reward import FULL_MATERIAL, RewardConfig, annealed, material_potential, true_material_lead
from .rollout_batch import RolloutBatch
from .search import Search

# Per-rank collection statistics, summed across ranks before they are reported.
ROLLOUT_PHASES = ("observe", "policy", "search", "move", "targets")
POLICY_PHASES = ("all", "opening", "middle", "late")
GAME_LENGTH_LIMIT = 2560
GAME_DIAGNOSTIC_COUNTS = ("material_lead_wins", "material_lead_draws", "material_lead_losses",
                          "draw_at_no_capture_limit", "draw_at_repeated_position")
STATS = (
    "learner_decisions", "plies", "red_wins", "draws", "black_wins",
    "self_play_games", "historical_opponent_games", "search_opponent_games",
    "search_opponent_wins", "search_opponent_draws", "search_opponent_losses",
    "utility_sum", "utility_squares", "residual_sum", "residual_squares", "draw_lead_sum",
) + tuple(f"rollout_seconds_{phase}" for phase in ROLLOUT_PHASES) + GAME_DIAGNOSTIC_COUNTS + tuple(
    f"policy/{phase}/{field}" for phase in POLICY_PHASES for field in POLICY_TOTALS
) + tuple(f"wdl/{field}" for field in WDL_TOTALS) + tuple(f"length/{plies}" for plies in range(GAME_LENGTH_LIMIT + 1))
DEFAULT_REWARD_SETTINGS = dict(shaping=1.0, draw_margin=1.0, draw_reward=0.0, material_iterations=100)
STRICT_REWARD_SETTINGS = dict(shaping=0.0, draw_margin=0.0, draw_reward=0.0, material_iterations=0)


@dataclass(frozen=True)
class Runtime:
    device: torch.device
    rank: int
    world_size: int
    bf16: bool

    def amp(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16) if self.bf16 else nullcontext()

    def sum(self, tensor):
        if self.world_size > 1:
            dist.all_reduce(tensor)
        return tensor

    def gather(self, values):
        if self.world_size == 1:
            return [values]
        local = torch.tensor(values, dtype=torch.float32, device=self.device)
        gathered = [torch.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(gathered, local)
        return torch.stack(gathered).tolist()

    def accelerator_memory(self):
        backend = getattr(torch, self.device.type, None)
        functions = ("reset_peak_memory_stats", "max_memory_allocated", "max_memory_reserved")
        if self.device.type != "cpu" and all(callable(getattr(backend, name, None)) for name in functions):
            return backend
        return None


def init_runtime(kind: str, bf16: bool) -> Runtime:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if kind == "npu":
        import torch_npu  # noqa: F401  Registers the NPU device and HCCL.

        torch.npu.set_device(local)
    elif kind == "cuda":
        torch.cuda.set_device(local)
    device = torch.device(kind) if kind == "cpu" else torch.device(kind, local)
    if world > 1:
        dist.init_process_group(backend={"cpu": "gloo", "cuda": "nccl", "npu": "hccl"}[kind])
    return Runtime(device, rank, world, bf16)


@dataclass
class Episode:
    game: Game
    opponent: int | None
    learner_color: int
    search: bool
    decisions: tuple[list[Decision], list[Decision]] = field(default_factory=lambda: ([], []))
    plies: int = 0

    @property
    def learner_turn(self) -> bool:
        return self.opponent is None or self.game.turn == self.learner_color


def atomic_save(payload, path: Path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def resolve_reward_settings(args, checkpoint):
    if checkpoint is None:
        inherited = DEFAULT_REWARD_SETTINGS
    else:
        inherited = STRICT_REWARD_SETTINGS | checkpoint.get("reward_settings", {})
    return {
        name: inherited[name] if getattr(args, name) is None else getattr(args, name)
        for name in DEFAULT_REWARD_SETTINGS
    }


def save_training_state(path, model, optimizer, iteration, pool, seed, reward_settings):
    atomic_save(dict(
        model_config=asdict(model.config), model=model.state_dict(), optimizer=optimizer.state_dict(),
        iteration=iteration, league=[asdict(item) for item in pool], seed=seed, reward_settings=reward_settings,
    ), path)


def restore_optimizer(optimizer, state, model, had_outcome):
    if not had_outcome:
        # Legacy weights kept their parameter order; the added outcome head has no Adam moments yet.
        current, = optimizer.state_dict()["param_groups"]
        old, = state["param_groups"]
        added = len(list(model.outcome.parameters()))
        params = current["params"]
        if old["params"] != params[:-added]:
            raise ValueError("The legacy optimizer parameter layout is incompatible")
        state = dict(state, param_groups=[dict(old, params=params)])
    optimizer.load_state_dict(state)


class Actor:
    def __init__(self, model, runtime: Runtime, batch_size: int):
        self.model = model.eval()
        self.runtime = runtime
        self.batch_size = batch_size
        self.policy_statistics = torch.zeros((len(POLICY_PHASES), len(POLICY_TOTALS)), device=runtime.device)

    def _chunks(self, observations):
        for start in range(0, len(observations), self.batch_size):
            group = observations[start : start + self.batch_size]
            rows = [encode_observation(observation) for observation in group]
            yield group, rows, collate(rows, self.runtime.device)

    @torch.inference_mode()
    def sample(self, observations, reward: RewardConfig = RewardConfig()) -> list[Decision]:
        """Sample the learner's moves, keeping what PPO needs to revisit each decision."""
        decisions = []
        for group, rows, batch in self._chunks(observations):
            with self.runtime.amp():
                logits, wdl, true_wdl = self.model(batch, packed_policy=True, include_outcome=True)
            policy = torch.distributions.Categorical(logits=logits.float(), validate_args=False)
            slots = policy.sample()
            actions = batch.legal_actions.gather(1, slots[:, None]).squeeze(1)
            per_move = policy_rows(policy, torch.isfinite(logits))
            elapsed_plies = batch.global_features[:, -1] * 128
            phases = (None, elapsed_plies < 40, (elapsed_plies >= 40) & (elapsed_plies < 120), elapsed_plies >= 120)
            for index, mask in enumerate(phases):
                selected = per_move if mask is None else per_move.masked_fill(~mask[:, None], 0)
                self.policy_statistics[index] += selected.sum(0)
            statistics = torch.cat((torch.stack((actions.float(), policy.log_prob(slots),
                                                  expected_outcome(wdl, reward.draw)), -1),
                                    true_wdl.float().log_softmax(-1)), -1)
            for observation, row, (action, log_prob, value, win, draw, loss) in zip(
                group, rows, statistics.tolist(), strict=True,
            ):
                decisions.append(Decision(row, int(action), log_prob, value, material_potential(observation),
                                          (win, draw, loss)))
        return decisions

    @torch.inference_mode()
    def act(self, observations) -> list[int]:
        """Sample moves for a frozen opponent."""
        actions = []
        for _, _, batch in self._chunks(observations):
            with self.runtime.amp():
                logits, _ = self.model(batch, packed_policy=True)
            slots = torch.distributions.Categorical(logits=logits.float(), validate_args=False).sample()
            actions.extend(batch.legal_actions.gather(1, slots[:, None]).squeeze(1).tolist())
        return actions

    @torch.inference_mode()
    def search_predictions(self, observations, *, policy=True):
        logits, values = [], []
        for _, _, batch in self._chunks(observations):
            with self.runtime.amp():
                if policy:
                    moves, _, wdl = self.model(batch, include_outcome=True, packed_policy=True)
                else:
                    wdl = self.model(batch, include_outcome=True, value_only=True)
            if policy:
                logits.append(moves.float().cpu().numpy())
            values.append(expected_outcome(wdl).cpu().numpy())
        if not policy:
            return None, np.concatenate(values)
        width = max(batch.shape[1] for batch in logits)
        joined = np.full((len(observations), width), -np.inf, dtype=np.float32)
        offset = 0
        for batch in logits:
            joined[offset : offset + len(batch), :batch.shape[1]] = batch
            offset += len(batch)
        return joined, np.concatenate(values)


def collect(model, config, pool, output, args, runtime, iteration, reward: RewardConfig):
    rng = random.Random(f"league/{args.seed}/{iteration}/{runtime.rank}")
    deal_rng = random.Random(f"deal/{args.seed}/{iteration}/{runtime.rank}")
    learner = Actor(model, runtime, args.inference_batch)
    opponents = {}
    outcome_snapshots = set()
    searchers = {}
    episodes = []
    scores = {snapshot.iteration: [0, 0, 0] for snapshot in pool}
    recent, older = choose_snapshots(pool, rng, args.prioritized) if pool else (None, None)
    search_fraction = args.search_fraction if iteration >= args.search_start else 0
    try:
        for _ in range(args.games_per_rank):
            draw = rng.random()
            search = False
            if draw < search_fraction:
                snapshot, search = recent, True
            elif draw < search_fraction + args.older_fraction:
                snapshot = older
            elif draw < search_fraction + args.older_fraction + args.recent_fraction:
                snapshot = recent
            else:
                snapshot = None
            if snapshot is not None and snapshot.iteration not in opponents:
                frozen = PolicyValueNet(config)
                payload = torch.load(output / snapshot.filename, map_location="cpu", weights_only=True)
                if load_policy_state(frozen, payload["model"]):
                    outcome_snapshots.add(snapshot.iteration)
                del payload
                opponents[snapshot.iteration] = Actor(frozen.to(runtime.device), runtime, args.inference_batch)
            episodes.append(Episode(
                Game(deal_rng.getrandbits(64)), snapshot.iteration if snapshot else None,
                rng.randrange(2), search and snapshot is not None and snapshot.iteration in outcome_snapshots,
            ))

        # The referee holds the GIL for most of a ply, so games advance in a plain loop.
        capacity = args.active_games_per_rank or args.games_per_rank
        pending = iter(episodes)
        active = list(islice(pending, capacity))
        stats = dict.fromkeys(STATS, 0.0)
        while active:
            started = time.monotonic()
            observations = [episode.game.observe() for episode in active]
            stats["rollout_seconds_observe"] += time.monotonic() - started
            learner_batch = []
            opponent_batches = defaultdict(list)
            for index, episode in enumerate(active):
                if episode.learner_turn:
                    learner_batch.append(index)
                else:
                    opponent_batches[episode.opponent, episode.search].append(index)
            actions = [None] * len(active)
            started = time.monotonic()
            decisions = learner.sample([observations[index] for index in learner_batch], reward)
            stats["rollout_seconds_policy"] += time.monotonic() - started
            for index, decision in zip(learner_batch, decisions, strict=True):
                actions[index] = decision.action
                active[index].decisions[observations[index].turn].append(decision)
            for (opponent, uses_search), indices in opponent_batches.items():
                actor = opponents[opponent]
                batch = [observations[index] for index in indices]
                started = time.monotonic()
                if uses_search:
                    if opponent not in searchers:
                        searchers[opponent] = Search(
                            compact_evaluator=actor.search_predictions, candidates=args.search_candidates,
                            worlds=args.search_worlds,
                            depth=args.search_depth, batch_size=args.inference_batch,
                            rng=random.Random(rng.getrandbits(64)), deterministic=False,
                        )
                    chosen = searchers[opponent].select(batch)
                    stats["rollout_seconds_search"] += time.monotonic() - started
                else:
                    chosen = actor.act(batch)
                    stats["rollout_seconds_policy"] += time.monotonic() - started
                for index, action in zip(indices, chosen, strict=True):
                    actions[index] = action
            started = time.monotonic()
            for episode, action in zip(active, actions, strict=True):
                episode.game.step(action)
                episode.plies += 1
            stats["rollout_seconds_move"] += time.monotonic() - started
            stats["plies"] += len(active)
            active = [episode for episode in active if episode.game.outcome is None]
            active.extend(islice(pending, capacity - len(active)))

        started = time.monotonic()
        samples = []
        for episode in episodes:
            result = episode.game.outcome
            lead = true_material_lead(episode.game.truth)  # Red's view, like the result.
            stats[("black_wins", "draws", "red_wins")[result + 1]] += 1
            stats[f"length/{min(episode.plies, GAME_LENGTH_LIMIT)}"] += 1
            if not result:
                stats["draw_lead_sum"] += abs(lead)
                terminal_view = episode.game.observe()
                stats["draw_at_no_capture_limit"] += terminal_view.no_capture_plies >= 80
                stats["draw_at_repeated_position"] += terminal_view.position_occurrences >= 3
            for color, decisions in enumerate(episode.decisions):
                actor_result, actor_lead = (result, lead) if color == 0 else (-result, -lead)
                target = reward.target(actor_result, actor_lead)
                samples.extend(episode_samples(decisions, target, args.gae_lambda, reward, result=actor_result))
                if any(decision.potential >= 9 / FULL_MATERIAL for decision in decisions):
                    stats[("material_lead_wins", "material_lead_draws", "material_lead_losses")[1 - actor_result]] += 1
            if episode.opponent is None:
                stats["self_play_games"] += 1
            elif episode.search:
                stats["search_opponent_games"] += 1
                learner_result = result if episode.learner_color == 0 else -result
                stats[("search_opponent_wins", "search_opponent_draws", "search_opponent_losses")[1 - learner_result]] += 1
            else:
                stats["historical_opponent_games"] += 1
                learner_result = result if episode.learner_color == 0 else -result
                scores[episode.opponent][1 - learner_result] += 1
        stats["learner_decisions"] = len(samples)
        outcome_log_probs = []
        outcome_classes = []
        utility_estimates = []
        for sample in samples:
            utility = reward.utility(sample.target)
            stats["utility_sum"] += utility
            stats["utility_squares"] += utility * utility
            residual = utility - sample.decision.value
            stats["residual_sum"] += residual
            stats["residual_squares"] += residual * residual
            if sample.decision.outcome_log_probs is not None:
                outcome_log_probs.append(sample.decision.outcome_log_probs)
                outcome_classes.append(1 - sample.result)
                utility_estimates.append(sample.decision.value)
        if outcome_log_probs:
            diagnostics = wdl_totals(np.asarray(outcome_log_probs), np.asarray(outcome_classes), np.asarray(utility_estimates))
            stats.update((f"wdl/{field}", value) for field, value in zip(WDL_TOTALS, diagnostics, strict=True))
        for phase, totals in zip(POLICY_PHASES, learner.policy_statistics.tolist(), strict=True):
            stats.update((f"policy/{phase}/{field}", value) for field, value in zip(POLICY_TOTALS, totals, strict=True))
        stats["rollout_seconds_targets"] += time.monotonic() - started
        return samples, scores, [stats[name] for name in STATS]
    finally:
        for episode in episodes:
            episode.game.close()


def optimize(network, optimizer, samples: list[Sample], args, runtime):
    network.train()
    device = runtime.device
    nonempty = runtime.sum(torch.tensor(int(bool(samples)), device=device, dtype=torch.int32))
    if nonempty.item() != runtime.world_size:
        raise RuntimeError("Each rank must collect at least one learner decision")
    packing_started = time.monotonic()
    rollout = RolloutBatch.from_samples(samples, device)
    action_slots = (rollout.inputs.legal_actions == rollout.actions[:, None]).float().argmax(1)
    rank_data = runtime.gather([time.monotonic() - packing_started, len(samples)])
    rank_sizes = [int(row[1]) for row in rank_data]
    advantages = rollout.advantages
    moments = torch.stack((advantages.sum(), advantages.square().sum(), advantages.new_tensor(len(samples))))
    total, squares, count = runtime.sum(moments).unbind()
    mean = total / count
    variance = (squares / count - mean.square()).clamp_min(0)
    advantages = (advantages - mean) / (variance + 1e-8).sqrt()
    # Every rank executes the same number of steps. Padding contributes no loss or statistics.
    global_counts = [sum(min(args.batch, max(0, size - start)) for size in rank_sizes)
                     for start in range(0, max(rank_sizes), args.batch)]
    metrics = np.zeros(6)
    optimized_samples = 0
    gradient_norm = 0.0
    peak_grad_norm = 0.0
    clipped_grad_steps = 0
    steps = 0
    stop = False
    for _ in range(args.epochs):
        order = torch.randperm(len(samples)).to(device)
        for index, global_count in enumerate(global_counts):
            start = index * args.batch
            indices = order[start : start + args.batch]
            real = len(indices)
            if not real:
                indices = order[:1]
            batch = rollout.index_select(indices)
            selected_advantages = advantages.index_select(0, indices)
            optimizer.zero_grad(set_to_none=True)
            with runtime.amp():
                logits, wdl, true_wdl = network(batch.inputs, include_outcome=True, packed_policy=True)
            slots = action_slots.index_select(0, indices)
            terms = ppo_terms(logits.float(), wdl.float(), slots, batch.log_probs, selected_advantages,
                              batch.targets, args.clip)
            outcome_loss = torch.nn.functional.cross_entropy(true_wdl.float(), batch.outcome_classes, reduction="none")
            terms = (*terms, outcome_loss)
            totals = torch.stack([term[:real].sum() for term in terms])
            policy, value, entropy = totals[:3].unbind()
            loss = (policy + args.value_weight * value + args.outcome_weight * totals[5] - args.entropy * entropy)
            loss = loss * (runtime.world_size / global_count)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(network.parameters(), args.grad_norm)
            reported = runtime.sum(torch.cat((totals.detach(), norm.float().reshape(1)))).tolist()
            if not all(np.isfinite(reported)):
                raise RuntimeError("Non-finite PPO statistics or gradients")
            optimizer.step()
            metrics += reported[:6]
            optimized_samples += global_count
            step_norm = reported[6] / runtime.world_size
            gradient_norm += step_norm
            peak_grad_norm = max(peak_grad_norm, step_norm)
            clipped_grad_steps += step_norm > args.grad_norm
            steps += 1
            if args.target_kl and reported[3] / global_count > args.target_kl:
                stop = True
                break
        if stop:
            break
    policy, value, entropy, kl, clipped, outcome = (metrics / optimized_samples).tolist()
    return dict(policy_loss=policy, value_loss=value, outcome_loss=outcome, entropy=entropy, kl=kl,
                clip_fraction=clipped, rollout_pack_seconds=max(row[0] for row in rank_data),
                grad_norm=gradient_norm / steps, grad_norm_max=peak_grad_norm,
                grad_clipped_fraction=clipped_grad_steps / steps,
                optimizer_steps=steps, optimizer_samples=optimized_samples)


def summarize(stats: dict, league: list[int]) -> dict:
    """Readable per-iteration figures from the statistics summed over all ranks."""
    count = stats["learner_decisions"]
    games = stats["red_wins"] + stats["draws"] + stats["black_wins"]
    mean = stats["utility_sum"] / count
    variance = stats["utility_squares"] / count - mean * mean
    residual_mean = stats["residual_sum"] / count
    residual_variance = max(0.0, stats["residual_squares"] / count - residual_mean * residual_mean)
    league_games = sum(league)
    summary = {name: int(stats[name]) for name in STATS[:11]}
    search_games = summary["search_opponent_games"]
    summary.update(
        games=int(games), mean_game_plies=stats["plies"] / games,
        # How lopsided drawn games were: the mean true material lead, in soldiers, when they ended.
        mean_draw_lead=stats["draw_lead_sum"] / stats["draws"] if stats["draws"] else None,
        # Share of the outcome variance the value head already accounted for when it acted.
        value_explained_variance=1 - residual_variance / variance if variance > 1e-8 else None,
        value_residual_mean=residual_mean,
        # The learner's score against frozen snapshots this iteration, excluding search opponents.
        league_score=(league[0] + 0.5 * league[1]) / league_games if league_games else None,
        historical_opponent_wins=league[0], historical_opponent_draws=league[1], historical_opponent_losses=league[2],
        search_opponent_score=(summary["search_opponent_wins"] + 0.5 * summary["search_opponent_draws"]) / search_games
        if search_games else None,
    )
    return summary


def summarize_timings(durations, plies, decisions):
    sampling, optimization, iteration = zip(*durations, strict=True)
    slowest_sampling = max(sampling)
    slowest_iteration = max(iteration)
    return dict(
        sampling_seconds=slowest_sampling,
        sampling_seconds_min=min(sampling),
        sampling_seconds_mean=sum(sampling) / len(sampling),
        optimizer_seconds=max(optimization),
        iteration_seconds=slowest_iteration,
        sampling_plies_per_second=plies / slowest_sampling,
        sampling_learner_decisions_per_second=decisions / slowest_sampling,
        plies_per_second=plies / slowest_iteration,
        learner_decisions_per_second=decisions / slowest_iteration,
    )


def summarize_games(stats):
    histogram = np.asarray([stats[f"length/{plies}"] for plies in range(GAME_LENGTH_LIMIT + 1)])
    cumulative = np.cumsum(histogram)
    return {
        **{name: int(stats[name]) for name in GAME_DIAGNOSTIC_COUNTS},
        "p50_game_plies": int(np.searchsorted(cumulative, cumulative[-1] * 0.50)),
        "p95_game_plies": int(np.searchsorted(cumulative, cumulative[-1] * 0.95)),
        "p99_game_plies": int(np.searchsorted(cumulative, cumulative[-1] * 0.99)),
    }


def train(args):
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    last = output / "last.pt"
    if not args.resume and (last.exists() or next(output.glob("snapshot-*.pt"), None)):
        raise FileExistsError(f"Run directory already has checkpoints: {output}; use --resume")
    runtime = init_runtime(args.device, args.bf16)
    try:
        checkpoint = torch.load(last, map_location="cpu", weights_only=True) if args.resume else None
        if checkpoint and checkpoint["seed"] != args.seed:
            raise ValueError("Use the same --seed when resuming")
        reward_settings = resolve_reward_settings(args, checkpoint)
        pool = [Snapshot(**item) for item in checkpoint["league"]] if checkpoint else []
        for snapshot in pool:
            if not (output / snapshot.filename).is_file():
                raise FileNotFoundError(output / snapshot.filename)
        if checkpoint:
            config = ModelConfig(**checkpoint["model_config"])
        elif args.reference_model:
            config = ModelConfig.reference()
        else:
            config = ModelConfig.small() if args.smoke_model else ModelConfig()
        torch.manual_seed(args.seed)
        model = PolicyValueNet(config)
        had_outcome = True
        if checkpoint:
            had_outcome = load_policy_state(model, checkpoint["model"])
        model.to(runtime.device)
        network = model
        if runtime.world_size > 1:
            ids = None if runtime.device.type == "cpu" else [runtime.device.index]
            network = DistributedDataParallel(model, device_ids=ids)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        first = 1
        if checkpoint:
            restore_optimizer(optimizer, checkpoint["optimizer"], model, had_outcome)
            for group in optimizer.param_groups:
                group["lr"] = args.lr
            first = checkpoint["iteration"] + 1
            del checkpoint
        elif runtime.rank == 0:
            # Commit an authoritative starting state before creating any league snapshots.
            save_training_state(last, model, optimizer, 0, [], args.seed, reward_settings)
        if runtime.world_size > 1:
            dist.barrier()
        memory_backend = runtime.accelerator_memory()
        for iteration in range(first, args.iterations + 1):
            started = time.monotonic()
            if memory_backend is not None:
                memory_backend.reset_peak_memory_stats(runtime.device)
            torch.manual_seed(random.Random(f"torch/{args.seed}/{iteration}/{runtime.rank}").getrandbits(63))
            reward = RewardConfig(
                reward_settings["draw_reward"],
                annealed(reward_settings["shaping"], iteration, reward_settings["material_iterations"]),
                annealed(reward_settings["draw_margin"], iteration, reward_settings["material_iterations"]),
            )
            samples, scores, stats = collect(model, config, pool, output, args, runtime, iteration, reward)
            sampled = time.monotonic()
            stats = runtime.sum(torch.tensor(stats, dtype=torch.float32, device=runtime.device)).tolist()
            league = [0, 0, 0]
            if pool:
                table = torch.tensor([scores[item.iteration] for item in pool], device=runtime.device, dtype=torch.int32)
                for item, results in zip(pool, runtime.sum(table).tolist(), strict=True):
                    item.record(*results)
                    league = [total + result for total, result in zip(league, results)]
            optimization_started = time.monotonic()
            metrics = optimize(network, optimizer, samples, args, runtime)
            optimization_seconds = time.monotonic() - optimization_started
            checkpoint_started = time.monotonic()
            if iteration % args.snapshot_every == 0:
                pool.append(Snapshot(iteration))
                pool = pool[-args.pool_size:]
                if runtime.rank == 0:
                    weights = {name: parameter.detach().cpu() for name, parameter in model.state_dict().items()}
                    atomic_save(dict(model_config=asdict(config), model=weights), output / pool[-1].filename)
            if runtime.rank == 0:
                save_training_state(last, model, optimizer, iteration, pool, args.seed, reward_settings)
                checkpoint_seconds = time.monotonic() - checkpoint_started
            local_measurements = [sampled - started, optimization_seconds, time.monotonic() - started]
            if memory_backend is not None:
                local_measurements += [memory_backend.max_memory_allocated(runtime.device) / 2**20,
                                       memory_backend.max_memory_reserved(runtime.device) / 2**20]
            measurements = runtime.gather(local_measurements)
            if runtime.rank == 0:
                stats_by_name = dict(zip(STATS, stats, strict=True))
                memory = {} if memory_backend is None else dict(
                    accelerator_peak_allocated_mib_by_rank=[item[3] for item in measurements],
                    accelerator_peak_reserved_mib_by_rank=[item[4] for item in measurements],
                )
                line = json.dumps(dict(
                    iteration=iteration, **summarize(stats_by_name, league),
                    shaping=reward.shaping, draw_margin=reward.draw_margin, draw_reward=reward.draw,
                    reward_settings=reward_settings,
                    game_diagnostics=summarize_games(stats_by_name),
                    policy_diagnostics={phase: summarize_policy([stats_by_name[f"policy/{phase}/{field}"]
                                                                  for field in POLICY_TOTALS])
                                        for phase in POLICY_PHASES},
                    rules_wdl_diagnostics=summarize_wdl([stats_by_name[f"wdl/{field}"] for field in WDL_TOTALS]),
                    optimizer_sample_fraction=min(1., metrics.get("optimizer_samples", 0) /
                                                  stats_by_name["learner_decisions"]),
                    checkpoint_seconds=checkpoint_seconds,
                    rollout_phase_mean_seconds={phase: stats_by_name[f"rollout_seconds_{phase}"] / runtime.world_size
                                                for phase in ROLLOUT_PHASES},
                    collection_settings=dict(
                        ranks=runtime.world_size, games_per_rank=args.games_per_rank,
                        active_games_per_rank=args.active_games_per_rank or args.games_per_rank,
                        inference_batch_per_rank=args.inference_batch, device=args.device, bf16=args.bf16,
                    ),
                    optimizer_settings=dict(
                        lr=args.lr, batch_per_rank=args.batch, nominal_global_batch=args.batch * runtime.world_size,
                        epochs=args.epochs, clip=args.clip, target_kl=args.target_kl, grad_norm=args.grad_norm,
                        entropy=args.entropy, value_weight=args.value_weight, outcome_weight=args.outcome_weight,
                        gae_lambda=args.gae_lambda,
                    ),
                    **summarize_timings([item[:3] for item in measurements], stats_by_name["plies"],
                                        stats_by_name["learner_decisions"]),
                    **memory, **metrics,
                ))
                with open(output / "metrics.jsonl", "a", encoding="utf-8") as log:
                    log.write(line + "\n")
                print(line, flush=True)
            if runtime.world_size > 1:
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "npu"), default="cpu")
    for switch in ("bf16", "resume", "smoke-model", "reference-model", "prioritized"):
        parser.add_argument(f"--{switch}", action="store_true")
    parser.add_argument("--active-games-per-rank", type=int,
                        help="refill active slots until the rank's fixed game quota has been admitted")
    for name, default in dict(iterations=100, seed=0, games_per_rank=64, inference_batch=64,
                              batch=64, epochs=3, snapshot_every=10, pool_size=16, search_start=21,
                              search_candidates=4, search_worlds=8, search_depth=1).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    for name, default in dict(lr=1e-4, clip=0.2, gae_lambda=0.98, entropy=0.01, value_weight=0.5,
                              outcome_weight=0.25,
                              grad_norm=1.0, target_kl=0.03, recent_fraction=0.3, older_fraction=0.1,
                              search_fraction=0.1).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=default)
    parser.add_argument("--material-iterations", type=int)
    for switch in ("draw-reward", "shaping", "draw-margin"):
        parser.add_argument(f"--{switch}", type=float)
    args = parser.parse_args(argv)
    if args.smoke_model and args.reference_model:
        parser.error("Select at most one alternate model size")
    integer_settings = (args.iterations, args.games_per_rank, args.inference_batch, args.batch,
                        args.epochs, args.snapshot_every, args.pool_size, args.search_start,
                        args.search_candidates, args.search_worlds)
    if min(integer_settings) < 1 or args.search_depth < 0 or not 0 <= args.seed < 2**63:
        parser.error("Iteration, batch, pool and search counts must be positive, depth nonnegative, and seed in [0, 2**63)")
    if args.active_games_per_rank is not None and not 1 <= args.active_games_per_rank <= args.games_per_rank:
        parser.error("Active games per rank must be between one and games per rank")
    fractions = (args.recent_fraction, args.older_fraction, args.search_fraction)
    if not all(0 <= fraction <= 1 for fraction in fractions) or sum(fractions) > 1:
        parser.error("Opponent fractions must be nonnegative and sum to at most one")
    if not (args.lr > 0 and 0 < args.clip < 1 and 0 <= args.gae_lambda <= 1 and args.grad_norm > 0
            and args.target_kl >= 0 and args.entropy >= 0 and args.value_weight >= 0 and args.outcome_weight > 0):
        parser.error("Invalid PPO hyperparameters")
    reward = resolve_reward_settings(args, checkpoint=None)
    if not (-1 <= reward["draw_reward"] <= 1 and reward["shaping"] >= 0 and 0 <= reward["draw_margin"] <= 1
            and reward["material_iterations"] >= 0):
        parser.error("The draw reward must lie in [-1, 1], the draw margin in [0, 1]; "
                     "shaping weight and material iterations must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
