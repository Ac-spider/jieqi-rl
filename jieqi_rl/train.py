"""Distributed Jieqi self-play with PPO or AlphaZero-style search training."""

import argparse
import json
import math
import os
import random
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .az_search import PUCTSearch, RootBudget
from .critic_labels import CriticTrace, visible_material
from .diagnostics import POLICY_TOTALS, WDL_TOTALS, policy_rows, summarize_policy, summarize_wdl, wdl_totals
from .game import Game
from .league import Snapshot, choose_snapshots
from .model import ACTIONS, ModelConfig, PolicyValueNet, collate, encode_observation, expected_outcome, load_policy_state
from .parallel_search import ParallelPUCTSearch
from .ppo import Decision, Sample, action_q_loss, alphazero_terms, episode_samples, ppo_terms, search_policy_loss
from .reward import FULL_MATERIAL, RewardConfig, annealed, material_potential, true_material_lead
from .rollout_batch import AlphaZeroRollout, RolloutBatch, alphazero_episode_samples
from .search import Search
from .search_targets import SearchTargetSampler

# Per-rank collection statistics, summed across ranks before they are reported.
ROLLOUT_PHASES = ("observe", "policy", "search", "search_targets", "move", "targets")
POLICY_PHASES = ("all", "opening", "middle", "late")
GAME_LENGTH_LIMIT = 2560
GAME_DIAGNOSTIC_COUNTS = ("material_lead_wins", "material_lead_draws", "material_lead_losses",
                          "draw_at_no_capture_limit", "draw_at_repeated_position")
SEARCH_TARGET_STATS = ("search_target_roots", "search_target_labels", "search_target_confidence_sum",
                       "search_target_margin_sum")
AZ_STATS = ("az_root_count", "az_root_entropy", "az_root_top_share", "az_visited_moves", "az_value_shift",
            "az_target_entropy", "az_target_top_share", "az_simulations", "az_forced_roots", "az_proven_roots",
            "az_network_batches", "az_network_rows", "az_cache_hits", "az_reanalyzed", "az_historical_policy")
GUMBEL_STATS = (
    "roots", "candidates", "legal_actions", "initial_worlds", "finalist_roots", "finalist_worlds",
    "finalist_delta", "finalist_spread_roots", "finalist_delta_std", "finalist_world_wins", "finalist_world_losses",
    "cutoff_split_checks", "cutoff_split_reversals",
)
ACTOR_STATS = ("external_actor_shards", "external_actor_games", "external_actor_decisions")
STATS = (
    "learner_decisions", "plies", "red_wins", "draws", "black_wins",
    "self_play_games", "historical_opponent_games", "search_opponent_games",
    "search_opponent_wins", "search_opponent_draws", "search_opponent_losses",
    "utility_sum", "utility_squares", "residual_sum", "residual_squares", "draw_lead_sum",
) + tuple(f"rollout_seconds_{phase}" for phase in ROLLOUT_PHASES) + GAME_DIAGNOSTIC_COUNTS + SEARCH_TARGET_STATS + AZ_STATS + ACTOR_STATS + tuple(
    f"policy/{phase}/{field}" for phase in POLICY_PHASES for field in POLICY_TOTALS
) + tuple(f"wdl/{field}" for field in WDL_TOTALS) + tuple(f"length/{plies}" for plies in range(GAME_LENGTH_LIMIT + 1)) + tuple(
    f"gumbel/{name}" for name in GUMBEL_STATS
) + (
    # Appended last: shards from older actors carry a prefix of this tuple.
    "az_full_roots", "value_labeled_decisions", "resigned_games", "resign_check_games", "resign_false_positives",
)
MIN_SHARD_STATS = STATS.index("az_full_roots")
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
    critic_trace: CriticTrace | None = None
    critic_decision_plies: tuple[list[int], list[int]] = field(default_factory=lambda: ([], []))
    resign_allowed: bool = False
    resigned: int | None = None  # Color that resigned.
    would_resign: int | None = None  # First color that crossed the threshold in a no-resign check game.
    low_value_streak: list[int] = field(default_factory=lambda: [0, 0])

    @property
    def learner_turn(self) -> bool:
        return self.opponent is None or self.game.turn == self.learner_color

    @property
    def result(self) -> int | None:
        """Red's rules outcome, or the loss of the color that resigned."""
        if self.resigned is not None:
            return -1 if self.resigned == 0 else 1
        return self.game.outcome


def atomic_save(payload, path: Path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def resolve_reward_settings(args, checkpoint):
    if getattr(args, "algorithm", "ppo") == "alphazero":
        return STRICT_REWARD_SETTINGS.copy()
    if checkpoint is None:
        inherited = DEFAULT_REWARD_SETTINGS
    else:
        inherited = STRICT_REWARD_SETTINGS | checkpoint.get("reward_settings", {})
    return {
        name: inherited[name] if getattr(args, name) is None else getattr(args, name)
        for name in DEFAULT_REWARD_SETTINGS
    }


def save_training_state(path, model, optimizer, iteration, pool, seed, reward_settings, algorithm="ppo",
                        az_root_selection="puct"):
    atomic_save(dict(
        model_config=asdict(model.config), model=model.state_dict(), optimizer=optimizer.state_dict(),
        iteration=iteration, league=[asdict(item) for item in pool], seed=seed, reward_settings=reward_settings,
        algorithm=algorithm, az_root_selection=az_root_selection if algorithm == "alphazero" else None,
    ), path)


def restore_optimizer(
    optimizer, state, model, had_outcome, *, had_action_q=True, had_critic_aux=True, mapped_checkpoint=False,
):
    missing = tuple(prefix for prefix, present in (
        ("outcome.", had_outcome), ("action_q.", had_action_q), ("critic_aux.", had_critic_aux),
    ) if not present)
    if missing and any(name.startswith(missing) for name, _ in model.named_parameters()):
        # Map old position IDs to the retained named parameters, even if a new
        # head was inserted before another head that already has moments.
        current, = optimizer.state_dict()["param_groups"]
        old, = state["param_groups"]
        param_group, = optimizer.param_groups
        names = {id(parameter): name for name, parameter in model.named_parameters()}
        retained = [
            key for key, parameter in zip(current["params"], param_group["params"], strict=True)
            if not names[id(parameter)].startswith(missing)
        ]
        if len(old["params"]) != len(retained) or not set(state["state"]).issubset(old["params"]):
            raise ValueError("The legacy optimizer parameter layout is incompatible")
        known_ids = dict(zip(old["params"], retained, strict=True))
        state = dict(state, state={known_ids[key]: entry for key, entry in state["state"].items()},
                     param_groups=[dict(old, params=current["params"])])
    optimizer.load_state_dict(state)
    if mapped_checkpoint:
        # AdamW can keep its step counter on the CPU even for a device model.
        # Release every mapped optimizer tensor before replacing last.pt.
        for entry in optimizer.state.values():
            for name, value in entry.items():
                if torch.is_tensor(value) and value.device.type == "cpu":
                    entry[name] = value.clone()


def sample_legal_slots(logits, legal):
    """Draw from the categorical policy by maximizing Gumbel-perturbed legal logits."""
    limits = torch.finfo(logits.dtype)
    uniform = torch.rand_like(logits).clamp_(limits.tiny, 1 - limits.eps)
    scores = (logits - (-uniform.log()).log()).masked_fill(~legal, -torch.inf)
    best, slots = scores.max(dim=1)
    valid = best.isfinite() & (logits.isfinite() | ~legal).all(dim=1)
    # Carry failed rows through the same host transfer as successful samples.
    return slots, slots.masked_fill(~valid, -1)


def action_at_slot(row, slot):
    if not 0 <= slot < len(row.legal_actions):
        raise FloatingPointError(f"invalid packed policy sample: slot {slot}, {len(row.legal_actions)} legal moves")
    return int(row.legal_actions[slot])


class Actor:
    def __init__(self, model, runtime: Runtime, batch_size: int):
        self.model = model.eval()
        self.runtime = runtime
        self.batch_size = batch_size
        self.policy_statistics = torch.zeros((len(POLICY_PHASES), len(POLICY_TOTALS)), device=runtime.device)
        self.root_outcomes = []

    def _chunks(self, observations):
        for start in range(0, len(observations), self.batch_size):
            group = observations[start : start + self.batch_size]
            rows = [encode_observation(observation) for observation in group]
            yield group, rows, collate(rows, self.runtime.device)

    def _record_policy(self, logits, legal, elapsed_plies):
        policy = torch.distributions.Categorical(logits=logits, validate_args=False)
        per_move = policy_rows(policy, legal)
        phases = (None, elapsed_plies < 40, (elapsed_plies >= 40) & (elapsed_plies < 120), elapsed_plies >= 120)
        for index, mask in enumerate(phases):
            selected = per_move if mask is None else per_move.masked_fill(~mask[:, None], 0)
            self.policy_statistics[index] += selected.sum(0)
        return policy

    @torch.inference_mode()
    def sample(self, observations, reward: RewardConfig = RewardConfig()) -> list[Decision]:
        """Sample the learner's moves, keeping what PPO needs to revisit each decision."""
        decisions = []
        for group, rows, batch in self._chunks(observations):
            with self.runtime.amp():
                logits, wdl, true_wdl = self.model(batch, packed_policy=True, include_outcome=True)
            logits = logits.float()
            legal = batch.legal_actions < ACTIONS
            slots, checked_slots = sample_legal_slots(logits, legal)
            policy = self._record_policy(logits, legal, batch.global_features[:, -1] * 128)
            statistics = torch.cat((torch.stack((checked_slots.float(), policy.log_prob(slots),
                                                  expected_outcome(wdl, reward.draw)), -1),
                                    true_wdl.float().log_softmax(-1)), -1)
            for observation, row, (slot, log_prob, value, win, draw, loss) in zip(
                group, rows, statistics.tolist(), strict=True,
            ):
                decisions.append(Decision(row, action_at_slot(row, int(slot)), log_prob, value, material_potential(observation),
                                          (win, draw, loss)))
        return decisions

    @torch.inference_mode()
    def act(self, observations) -> list[int]:
        """Sample moves for a frozen opponent."""
        actions = []
        for _, rows, batch in self._chunks(observations):
            with self.runtime.amp():
                logits, _ = self.model(batch, packed_policy=True)
            _, checked_slots = sample_legal_slots(logits.float(), batch.legal_actions < ACTIONS)
            actions.extend(action_at_slot(row, slot) for row, slot in zip(rows, checked_slots.tolist(), strict=True))
        return actions

    @torch.inference_mode()
    def search_predictions(self, observations, *, policy=True, record_root=False, action_q_bias=0.):
        rows = [encode_observation(view) for view in observations]
        return self.encoded_search_predictions(rows, policy=policy, record_root=record_root, action_q_bias=action_q_bias)

    @torch.inference_mode()
    def encoded_search_predictions(self, rows, *, policy=True, record_root=False, action_q_bias=0.):
        logits, values = [], []
        for start in range(0, len(rows), self.batch_size):
            batch = collate(rows[start : start + self.batch_size], self.runtime.device)
            with self.runtime.amp():
                if policy and action_q_bias and self.model.action_q is not None:
                    moves, _, wdl, q = self.model(batch, include_outcome=True, packed_policy=True, include_action_q=True)
                    moves = moves.float() + action_q_bias * q.float()
                elif policy:
                    moves, _, wdl = self.model(batch, include_outcome=True, packed_policy=True)
                else:
                    wdl = self.model(batch, include_outcome=True, value_only=True)
            value = expected_outcome(wdl)
            if not policy:
                values.append(value.cpu().numpy())
                continue
            moves = moves.float()
            predictions = [moves, value[:, None]]
            if record_root:
                self._record_policy(moves, batch.legal_actions < ACTIONS, batch.global_features[:, -1] * 128)
                predictions.append(wdl.float().log_softmax(-1))
            # One device synchronization for the packed policy, value and optional root diagnostics.
            packed = torch.cat(predictions, dim=1).cpu().numpy()
            width = moves.shape[1]
            logits.append(packed[:, :width])
            values.append(packed[:, width])
            if record_root:
                self.root_outcomes.extend(map(tuple, packed[:, width + 1:].tolist()))
        if not policy:
            return None, np.concatenate(values)
        width = max(batch.shape[1] for batch in logits)
        joined = np.full((len(rows), width), -np.inf, dtype=np.float32)
        offset = 0
        for batch in logits:
            joined[offset : offset + len(batch), :batch.shape[1]] = batch
            offset += len(batch)
        return joined, np.concatenate(values)

    def root_predictions(self, observations, *, policy=True, action_q_bias=0.):
        return self.search_predictions(observations, policy=policy, record_root=True, action_q_bias=action_q_bias)


@dataclass(frozen=True)
class FrozenOpponent:
    actor: Actor
    has_rules_value: bool


class OpponentCache:
    """Keep frozen snapshot actors resident between rounds on this rank."""

    def __init__(self, capacity, config, output, runtime, batch_size):
        self.capacity = capacity
        self.config = config
        self.output = output
        self.runtime = runtime
        self.batch_size = batch_size
        self._entries = OrderedDict()

    def for_round(self, snapshots):
        required = {snapshot.iteration: snapshot for snapshot in snapshots}
        missing = sum(iteration not in self._entries for iteration in required)
        limit = max(self.capacity, len(required))
        for iteration in tuple(self._entries):
            if len(self._entries) + missing <= limit:
                break
            if iteration not in required:
                del self._entries[iteration]

        opponents = {}
        for iteration, snapshot in required.items():
            entry = self._entries.get(iteration)
            if entry is None:
                # A cache miss must leave the same policy-sampling RNG as a hit.
                with torch.random.fork_rng(devices=[]):
                    frozen = PolicyValueNet(self.config)
                    # League snapshots are immutable torch.save ZIP files. load_state_dict
                    # copies the mapped CPU weights into model parameters before transfer.
                    payload = torch.load(self.output / snapshot.filename, map_location="cpu",
                                         weights_only=True, mmap=True)
                    has_rules_value = load_policy_state(frozen, payload["model"])
                    del payload
                entry = FrozenOpponent(Actor(frozen.requires_grad_(False).to(self.runtime.device),
                                             self.runtime, self.batch_size),
                                       has_rules_value)
            opponents[iteration] = entry
            if self.capacity:
                self._entries[iteration] = entry
                self._entries.move_to_end(iteration)
        return opponents

    def finish_round(self):
        # A round may require two opponents even if the requested retention is one.
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)


def puct_search(actor, args, rng, *, learner=False, reanalysis=False):
    def root_predictions(views, *, policy=True):
        return actor.search_predictions(views, policy=policy, record_root=learner,
                                        action_q_bias=args.az_q_bias)

    search = PUCTSearch(
        actor.search_predictions, simulations=args.az_reanalysis_simulations if reanalysis else args.az_simulations,
        max_simulations=None if reanalysis else args.az_max_simulations,
        adaptive_margin=args.az_adaptive_margin, prediction_cache_size=args.az_prediction_cache_size,
        paired_diagnostics=learner and not reanalysis,
        c_puct=args.az_c_puct,
        batch_size=args.inference_batch, dirichlet_alpha=args.az_dirichlet_alpha,
        dirichlet_fraction=args.az_dirichlet_fraction if learner else 0., rng=rng,
        root_evaluator=root_predictions if learner or args.az_q_bias else None,
        root_selection=args.az_root_selection,
        gumbel_candidates=args.az_reanalysis_candidates if reanalysis else args.az_gumbel_candidates,
        gumbel_scale=args.az_gumbel_scale if learner else 0., gumbel_c_scale=args.az_gumbel_c_scale,
    )
    workers = getattr(args, "search_cpu_workers", 1)
    if not learner or reanalysis or workers == 1:
        return search

    def encoded_predictions(rows, *, policy=True, record_root=False):
        return actor.encoded_search_predictions(rows, policy=policy, record_root=record_root,
                                                action_q_bias=args.az_q_bias if record_root else 0.)

    return ParallelPUCTSearch(search, encoded_predictions, workers=workers, seed=rng.getrandbits(64))


def collect(model, config, pool, output, args, runtime, iteration, reward: RewardConfig, *, opponent_cache=None,
            reanalysis_pool=None):
    rng = random.Random(f"league/{args.seed}/{iteration}/{runtime.rank}")
    deal_rng = random.Random(f"deal/{args.seed}/{iteration}/{runtime.rank}")
    learner = Actor(model, runtime, args.inference_batch)
    az = getattr(args, "algorithm", "ppo") == "alphazero"
    az_rollout = None
    search_policy = None
    if az:
        prefix = f"{args.seed}/{iteration}/{runtime.rank}"
        search_policy = puct_search(learner, args, random.Random(f"puct/{prefix}"), learner=True)
        full_fraction = getattr(args, "az_full_search_fraction", 1.0)
        az_rollout = AlphaZeroRollout(
            search_policy, track_action_q=args.az_q_weight > 0,
            opening_plies=args.az_opening_plies, temperature=args.az_temperature,
            rng=random.Random(f"az-moves/{prefix}"), full_fraction=full_fraction,
            fast_budget=None if full_fraction >= 1 else RootBudget(
                args.az_fast_simulations, args.az_fast_candidates, args.az_fast_simulations),
        )
    resign_threshold = getattr(args, "az_resign_threshold", None) if az else None
    resign_rng = random.Random(f"resign/{args.seed}/{iteration}/{runtime.rank}")
    if opponent_cache is None:
        opponent_cache = OpponentCache(0, config, output, runtime, args.inference_batch)
    searchers = {}
    episodes = []
    scores = {snapshot.iteration: [0, 0, 0] for snapshot in pool}
    recent, older = choose_snapshots(pool, rng, args.prioritized) if pool else (None, None)
    search_fraction = args.search_fraction if iteration >= args.search_start else 0
    teacher = (SearchTargetSampler(args, iteration, runtime.rank)
               if not az and args.search_targets_per_rank and iteration >= args.search_start else None)
    try:
        plans = []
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
            plans.append((snapshot, deal_rng.getrandbits(64), rng.randrange(2), search))
        opponents = opponent_cache.for_round(snapshot for snapshot, *_ in plans if snapshot is not None)
        for snapshot, seed, learner_color, search in plans:
            opponent = snapshot.iteration if snapshot is not None else None
            use_search = search and opponent is not None and opponents[opponent].has_rules_value
            trace = CriticTrace() if az and config.critic_aux else None
            # Self-play only. A held-out share never resigns, to measure false positives.
            resign_allowed = (resign_threshold is not None and opponent is None
                              and resign_rng.random() >= args.az_resign_check_fraction)
            episodes.append(Episode(Game(seed), opponent, learner_color, use_search, critic_trace=trace,
                                    resign_allowed=resign_allowed))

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
            views = [observations[index] for index in learner_batch]
            if az_rollout is None:
                decisions = learner.sample(views, reward)
                stats["rollout_seconds_policy"] += time.monotonic() - started
            else:
                games = [active[index].game for index in learner_batch]
                decisions, root_visits = az_rollout.sample_with_visits(
                    views, world_factories=[game.redeal for game in games],
                    tactical_factories=[game.tactical_outcomes for game in games] if args.az_tactical else None,
                )
                decisions = [replace(decision, outcome_log_probs=outcome, potential=material_potential(view))
                             for decision, outcome, view in zip(decisions, learner.root_outcomes, views, strict=True)]
                learner.root_outcomes.clear()
                stats["az_network_batches"] += search_policy.last_network_batches
                stats["az_network_rows"] += search_policy.last_network_rows
                stats["az_cache_hits"] += search_policy.last_cache_hits
                for quality in search_policy.last_quality:
                    accumulate_gumbel_quality(stats, quality)
                for decision, visits, view, episode_index in zip(decisions, root_visits, views, learner_batch, strict=True):
                    total = sum(visits)
                    weights = [count / total for count in visits if count]
                    target = decision.search_target.probabilities
                    stats["az_root_count"] += 1
                    stats["az_simulations"] += total
                    if not total:
                        stats["az_forced_roots" if len(view.legal_actions) == 1 else "az_proven_roots"] += 1
                    stats["az_root_entropy"] -= sum(weight * math.log(weight) for weight in weights)
                    stats["az_root_top_share"] += max(weights, default=0.)
                    stats["az_visited_moves"] += len(weights)
                    stats["az_target_entropy"] -= sum(weight * math.log(weight) for weight in target if weight)
                    stats["az_target_top_share"] += max(target)
                    stats["az_full_roots"] += decision.full_search
                    if (reanalysis_pool is not None and total and decision.full_search
                            and active[episode_index].opponent is None):
                        reanalysis_pool.consider(view, decision, visits)
                stats["rollout_seconds_search"] += time.monotonic() - started
            for index, decision in zip(learner_batch, decisions, strict=True):
                actions[index] = decision.action
                observation = observations[index]
                episode = active[index]
                episode.decisions[observation.turn].append(decision)
                if resign_threshold is not None and episode.opponent is None:
                    mover = observation.turn
                    streak = episode.low_value_streak
                    streak[mover] = streak[mover] + 1 if decision.value < resign_threshold else 0
                    if streak[mover] >= args.az_resign_plies:
                        if episode.resign_allowed:
                            episode.resigned = mover
                        elif episode.would_resign is None:
                            episode.would_resign = mover
                if episode.critic_trace is not None:
                    episode.critic_decision_plies[observation.turn].append(episode.plies)
                if teacher is not None:
                    teacher.consider(observation, decision)
            for (opponent, uses_search), indices in opponent_batches.items():
                actor = opponents[opponent].actor
                batch = [observations[index] for index in indices]
                started = time.monotonic()
                if uses_search:
                    if opponent not in searchers:
                        search_rng = random.Random(rng.getrandbits(64))
                        searchers[opponent] = puct_search(actor, args, search_rng) if az else Search(
                            compact_evaluator=actor.search_predictions, candidates=args.search_candidates,
                            worlds=args.search_worlds, depth=args.search_depth, batch_size=args.inference_batch,
                            rng=search_rng, deterministic=False,
                        )
                    searcher = searchers[opponent]
                    if az:
                        games = [active[index].game for index in indices]
                        roots = searcher.evaluate(batch, world_factories=[game.redeal for game in games],
                                                  tactical_factories=[game.tactical_outcomes for game in games]
                                                  if args.az_tactical else None)
                        chosen = [root.selected_action if root.selected_action is not None else
                                  root.actions[max(range(len(root.visits)), key=root.visits.__getitem__)]
                                  for root in roots]
                    else:
                        chosen = searcher.select(batch)
                    stats["rollout_seconds_search"] += time.monotonic() - started
                else:
                    chosen = actor.act(batch)
                    stats["rollout_seconds_policy"] += time.monotonic() - started
                for index, action in zip(indices, chosen, strict=True):
                    actions[index] = action
            started = time.monotonic()
            for episode, observation, action in zip(active, observations, actions, strict=True):
                if episode.resigned is not None:
                    continue
                if episode.critic_trace is not None:
                    episode.critic_trace.record(visible_material(observation.board), captured=observation.board[action % 90])
                episode.game.step(action)
                episode.plies += 1
            stats["rollout_seconds_move"] += time.monotonic() - started
            stats["plies"] += len(active)
            active = [episode for episode in active if episode.result is None]
            active.extend(islice(pending, capacity - len(active)))

        if teacher is not None:
            started = time.monotonic()
            stats.update(zip(SEARCH_TARGET_STATS, teacher.annotate(learner.search_predictions, args), strict=True))
            stats["rollout_seconds_search_targets"] = time.monotonic() - started
        started = time.monotonic()
        samples = []
        for episode in episodes:
            result = episode.result
            lead = true_material_lead(episode.game.truth)  # Red's view, like the result.
            if episode.resigned is not None:
                stats["resigned_games"] += 1
            if episode.would_resign is not None:
                stats["resign_check_games"] += 1
                stats["resign_false_positives"] += (result if episode.would_resign == 0 else -result) >= 0
            value_label = episode.opponent is None or not getattr(args, "az_self_play_values", False)
            stats[("black_wins", "draws", "red_wins")[result + 1]] += 1
            stats[f"length/{min(episode.plies, GAME_LENGTH_LIMIT)}"] += 1
            if episode.critic_trace is not None or not result:
                terminal_view = episode.game.observe()
                if episode.critic_trace is not None:
                    episode.critic_trace.record(visible_material(terminal_view.board))
            if not result:
                stats["draw_lead_sum"] += abs(lead)
                stats["draw_at_no_capture_limit"] += terminal_view.no_capture_plies >= 80
                stats["draw_at_repeated_position"] += terminal_view.position_occurrences >= 3
            for color, decisions in enumerate(episode.decisions):
                actor_result, actor_lead = (result, lead) if color == 0 else (-result, -lead)
                if az:
                    # A resignation is not a rules terminal, so its short-horizon events are unknown.
                    critic_aux = None if episode.critic_trace is None or episode.resigned is not None else [
                        episode.critic_trace.targets(ply, color, result)
                        for ply in episode.critic_decision_plies[color]
                    ]
                    samples.extend(alphazero_episode_samples(decisions, actor_result, critic_aux=critic_aux,
                                                             value_label=value_label))
                    stats["value_labeled_decisions"] += len(decisions) if value_label else 0
                else:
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
            if az:
                win, _, loss = sample.decision.outcome_log_probs
                stats["az_value_shift"] += abs(sample.decision.value - math.exp(win) + math.exp(loss))
        if outcome_log_probs:
            diagnostics = wdl_totals(np.asarray(outcome_log_probs), np.asarray(outcome_classes), np.asarray(utility_estimates))
            stats.update((f"wdl/{field}", value) for field, value in zip(WDL_TOTALS, diagnostics, strict=True))
        for phase, totals in zip(POLICY_PHASES, learner.policy_statistics.tolist(), strict=True):
            stats.update((f"policy/{phase}/{field}", value) for field, value in zip(POLICY_TOTALS, totals, strict=True))
        if reanalysis_pool is not None:
            reanalysis = puct_search(learner, args, random.Random(f"reanalyze/{prefix}"), reanalysis=True)
            revised = reanalysis_pool.reanalyze(reanalysis, track_action_q=args.az_q_weight > 0)
            stats["az_reanalyzed"] = revised.replaced
            stats["az_historical_policy"] = len(revised.historical)
            samples.extend(Sample(decision, 0., (0., 1., 0.), 0, policy_only=True) for decision in revised.historical)
        stats["rollout_seconds_targets"] += time.monotonic() - started
        return samples, scores, [stats[name] for name in STATS]
    finally:
        if isinstance(search_policy, ParallelPUCTSearch):
            search_policy.close()
        for episode in episodes:
            episode.game.close()
        opponent_cache.finish_round()


def balanced_optimizer_batches(rank_sizes, batch_size):
    """Return local slice bounds on each rank and the real global count per step."""
    steps = (max(rank_sizes) + batch_size - 1) // batch_size
    # Spread the remainder across the whole epoch. No rank exceeds its batch cap.
    bounds = [[(index * size + steps - 1) // steps for index in range(steps + 1)] for size in rank_sizes]
    global_counts = [sum(rank[index + 1] - rank[index] for rank in bounds) for index in range(steps)]
    return bounds, global_counts


def _critic_mask(mask, excluded):
    return mask if excluded is None else mask & ~excluded[:, None]


def _value_excluded(batch):
    """Rows whose realized outcomes are not self-play labels: reanalysis and frozen-opponent games."""
    no_value = getattr(batch, "no_value", None)
    if batch.policy_only is None:
        return no_value
    return batch.policy_only if no_value is None else batch.policy_only | no_value


def critic_aux_statistics(rollout):
    """Count valid per-output targets on current trajectories only."""
    tactical_counts = rollout.advantages.new_zeros(3)
    tactical_positives = rollout.advantages.new_zeros(3)
    material_counts = rollout.advantages.new_zeros(2)
    if rollout.tactical_mask is not None:
        mask = _critic_mask(rollout.tactical_mask, _value_excluded(rollout))
        tactical_counts = mask.sum(dim=0)
        tactical_positives = rollout.tactical_targets.masked_fill(~mask, 0.).sum(dim=0)
    if rollout.material_mask is not None:
        material_counts = _critic_mask(rollout.material_mask, _value_excluded(rollout)).sum(dim=0)
    return torch.cat((tactical_counts, tactical_positives, material_counts)).tolist()


def critic_aux_loss(prediction, targets, valid, excluded, real, *, tactical):
    """Summed masked auxiliary loss, connected even if this rank has no targets."""
    if targets is None:
        return prediction[:, :0].float().sum()
    mask = _critic_mask(valid[:real], None if excluded is None else excluded[:real])
    prediction = prediction[:real].float().masked_fill(~mask, 0.)
    targets = targets[:real].float().masked_fill(~mask, 0.)
    if tactical:
        errors = torch.nn.functional.binary_cross_entropy_with_logits(prediction, targets, reduction="none")
    else:
        errors = torch.nn.functional.smooth_l1_loss(prediction, targets, reduction="none")
    return errors.masked_fill(~mask, 0.).sum()


@dataclass
class LinearWarmup:
    """Move the learning rate linearly from the checkpoint's rate to the requested rate."""

    start: float
    target: float
    steps: int
    taken: int = 0

    def apply(self, optimizer) -> float:
        self.taken += 1
        fraction = 1.0 if self.steps <= 0 else min(1.0, self.taken / self.steps)
        lr = self.start + (self.target - self.start) * fraction
        for group in optimizer.param_groups:
            group["lr"] = lr
        return lr


def optimize(network, optimizer, samples: list[Sample], args, runtime, *, warmup: LinearWarmup | None = None):
    network.train()
    az = getattr(args, "algorithm", "ppo") == "alphazero"
    device = runtime.device
    nonempty = runtime.sum(torch.tensor(int(bool(samples)), device=device, dtype=torch.int32))
    if nonempty.item() != runtime.world_size:
        raise RuntimeError("Each rank must collect at least one learner decision")
    packing_started = time.monotonic()
    rollout = RolloutBatch.from_samples(samples, device)
    labeled = sum(row.decision.search_target is not None for row in samples) if rollout.search_targets is not None else 0
    tactical_weight = getattr(args, "az_tactical_weight", 0.)
    material_weight = getattr(args, "az_material_weight", 0.)
    use_aux = az and (tactical_weight > 0 or material_weight > 0)
    local_aux = critic_aux_statistics(rollout) if use_aux else []
    fast_rows = 0 if rollout.no_policy is None else int(rollout.no_policy.sum())
    opponent_rows = 0 if rollout.no_value is None else int(rollout.no_value.sum())
    rank_data = runtime.gather([time.monotonic() - packing_started, len(samples), labeled, fast_rows, opponent_rows,
                                *local_aux])
    rank_sizes = [int(row[1]) for row in rank_data]
    total_rows = sum(rank_sizes)
    label_fraction = sum(row[2] for row in rank_data) / total_rows
    # Each head is normalized by its own global label density, as the auxiliary heads are,
    # so fast-search and opponent rows do not shrink the policy or value gradients.
    policy_density = max(0.05, 1 - sum(row[3] for row in rank_data) / total_rows)
    value_density = max(0.05, 1 - sum(row[4] for row in rank_data) / total_rows)
    if use_aux:
        global_aux = np.asarray([row[5:] for row in rank_data]).sum(axis=0)
        tactical_counts, tactical_positives, material_counts = np.split(global_aux, (3, 6))
        tactical_fraction = float(tactical_counts.sum()) / total_rows
        material_fraction = float(material_counts.sum()) / total_rows
    if az:
        if label_fraction != 1:
            raise ValueError("Every AlphaZero training position requires root visit counts")
    else:
        action_slots = (rollout.inputs.legal_actions == rollout.actions[:, None]).float().argmax(1)
        advantages = rollout.advantages
        moments = torch.stack((advantages.sum(), advantages.square().sum(), advantages.new_tensor(len(samples))))
        total, squares, count = runtime.sum(moments).unbind()
        mean = total / count
        variance = (squares / count - mean.square()).clamp_min(0)
        advantages = (advantages - mean) / (variance + 1e-8).sqrt()
    # Every rank executes the same number of steps. Padding contributes no loss or statistics.
    bounds_by_rank, global_counts = balanced_optimizer_batches(rank_sizes, args.batch)
    bounds = bounds_by_rank[runtime.rank]
    metrics = np.zeros(6)
    search_loss_sum = 0.0
    optimized_labels = 0
    q_loss_sum = 0.
    q_sample_count = 0
    tactical_loss_sum = 0.
    material_loss_sum = 0.
    use_q = az and args.az_q_weight > 0
    optimized_samples = 0
    gradient_norm = 0.0
    peak_grad_norm = 0.0
    peak_grad_batch = 0
    min_optimizer_batch = max(global_counts)
    clipped_grad_steps = 0
    steps = 0
    stop = False
    for _ in range(args.epochs):
        order = torch.randperm(len(samples)).to(device)
        for index, global_count in enumerate(global_counts):
            indices = order[bounds[index] : bounds[index + 1]]
            real = len(indices)
            if not real:
                indices = order[:1]
            batch = rollout.index_select(indices)
            optimizer.zero_grad(set_to_none=True)
            with runtime.amp():
                flags = {"include_action_q": True} if use_q else {}
                if use_aux:
                    flags["include_critic_aux"] = True
                outputs = network(batch.inputs, include_outcome=True, packed_policy=True, **flags)
            logits, wdl, true_wdl = outputs[:3]
            logits = logits.float()
            targets = batch.search_targets
            zero = logits.new_zeros(())
            auxiliary, batch_labels = zero, zero
            q_loss, q_count = zero, zero
            tactical_loss, material_loss = zero, zero
            if az:
                policy_ce, outcome_ce, target_kl = alphazero_terms(
                    logits, true_wdl.float(), targets.slots, targets.probabilities, batch.outcome_classes,
                    include_target_kl=True,
                )
                policy_ce, target_kl, outcome_ce = policy_ce[:real], target_kl[:real], outcome_ce[:real]
                fast = None if batch.no_policy is None else batch.no_policy[:real]
                if fast is not None:
                    policy_ce = policy_ce.masked_fill(fast, 0.)
                    target_kl = target_kl.masked_fill(fast, 0.)
                excluded = _value_excluded(batch)
                if excluded is not None:
                    outcome_ce = outcome_ce.masked_fill(excluded[:real], 0.)
                policy = policy_ce.sum()
                outcome = outcome_ce.sum()
                target_kl_sum = target_kl.sum()
                if batch.policy_only is not None:
                    historical = batch.policy_only[:real]
                    policy = policy - 0.75 * policy_ce.masked_fill(~historical, 0.).sum()
                    target_kl_sum = target_kl_sum - 0.75 * target_kl.masked_fill(~historical, 0.).sum()
                if use_q:
                    q_predictions = outputs[3].float()
                    q_targets = batch.action_q_targets
                    if q_targets is None:
                        q_loss = q_predictions[:, :0].sum()
                    else:
                        q_ce = action_q_loss(q_predictions, q_targets.slots, q_targets.values, q_targets.visits,
                                             min_visits=2)[:real]
                        annotation = (q_targets.visits[:real] >= 2).any(dim=1)
                        if batch.policy_only is not None:
                            q_ce = q_ce.masked_fill(historical, 0.)
                            annotation = annotation & ~historical
                        if fast is not None:
                            q_ce = q_ce.masked_fill(fast, 0.)
                            annotation = annotation & ~fast
                        q_loss = q_ce.sum()
                        q_count = annotation.sum().to(logits.dtype)
                loss = ((policy + args.az_q_weight * q_loss) / policy_density
                        + args.az_outcome_weight * outcome / value_density)
                totals = torch.stack((policy, zero, zero, target_kl_sum, zero, outcome))
                auxiliary = policy
                batch_labels = logits.new_tensor(real)
            else:
                slots = action_slots.index_select(0, indices)
                selected_advantages = advantages.index_select(0, indices)
                terms = ppo_terms(logits, wdl.float(), slots, batch.log_probs, selected_advantages, batch.targets, args.clip)
                outcome_loss = torch.nn.functional.cross_entropy(true_wdl.float(), batch.outcome_classes, reduction="none")
                totals = torch.stack([term[:real].sum() for term in (*terms, outcome_loss)])
                policy, value, entropy = totals[:3].unbind()
                loss = policy + args.value_weight * value + args.outcome_weight * totals[5] - args.entropy * entropy
            loss = loss * (runtime.world_size / global_count)
            if use_aux:
                tactical_prediction, material_prediction = outputs[-2:]
                tactical_loss = critic_aux_loss(
                    tactical_prediction, batch.tactical_targets, batch.tactical_mask, _value_excluded(batch),
                    real, tactical=True,
                )
                material_loss = critic_aux_loss(
                    material_prediction, batch.material_targets, batch.material_mask, _value_excluded(batch),
                    real, tactical=False,
                )
                # Use each head's global label density to keep sparse updates
                # proportionate. The floor avoids magnifying a one-label batch.
                loss = loss + runtime.world_size * (
                    tactical_weight * tactical_loss / max(1., global_count * tactical_fraction)
                    + material_weight * material_loss / max(1., global_count * material_fraction)
                )
            if not az and targets is not None:
                per_target = search_policy_loss(logits, targets.slots, targets.probabilities, targets.confidence)
                auxiliary = per_target[:real].sum()
                batch_labels = (targets.confidence[:real] > 0).sum().to(totals.dtype)
                # Scale by expected labels per global minibatch, with a floor for sparse rounds.
                loss = loss + args.search_target_weight * auxiliary * (
                    runtime.world_size / max(1., global_count * label_fraction)
                )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(network.parameters(), args.grad_norm)
            diagnostics = torch.stack((norm.float(), auxiliary.detach(), batch_labels, q_loss.detach(), q_count,
                                       tactical_loss.detach(), material_loss.detach()))
            reported = runtime.sum(torch.cat((totals.detach(), diagnostics))).tolist()
            if not all(np.isfinite(reported)):
                raise RuntimeError("Non-finite training statistics or gradients")
            if warmup is not None:
                warmup.apply(optimizer)
            optimizer.step()
            metrics += reported[:6]
            optimized_samples += global_count
            min_optimizer_batch = min(min_optimizer_batch, global_count)
            step_norm = reported[6] / runtime.world_size
            search_loss_sum += reported[7]
            optimized_labels += int(reported[8])
            q_loss_sum += reported[9]
            q_sample_count += int(reported[10])
            tactical_loss_sum += reported[11]
            material_loss_sum += reported[12]
            gradient_norm += step_norm
            if step_norm > peak_grad_norm:
                peak_grad_norm = step_norm
                peak_grad_batch = global_count
            clipped_grad_steps += step_norm > args.grad_norm
            steps += 1
            if not az and args.target_kl and reported[3] / global_count > args.target_kl:
                stop = True
                break
        if stop:
            break
    policy, value, entropy, kl, clipped, outcome = (metrics / optimized_samples).tolist()
    label_metrics = {}
    if az:
        # Report losses per labeled row rather than per optimized row.
        policy, kl, outcome = policy / policy_density, kl / policy_density, outcome / value_density
        label_metrics = dict(policy_label_fraction=policy_density, value_label_fraction=value_density)
    critic_metrics = {}
    if use_aux:
        # AlphaZero consumes every row in every configured epoch.
        tactical_total = int(tactical_counts.sum()) * args.epochs
        material_total = int(material_counts.sum()) * args.epochs
        critic_metrics = dict(
            critic_tactical_loss=tactical_loss_sum / tactical_total if tactical_total else None,
            critic_material_loss=material_loss_sum / material_total if material_total else None,
            critic_tactical_labels=tactical_total, critic_material_labels=material_total,
            critic_tactical_labels_by_output=(tactical_counts * args.epochs).astype(int).tolist(),
            critic_material_labels_by_output=(material_counts * args.epochs).astype(int).tolist(),
            critic_tactical_positive_rates=[
                float(positives / count) if count else None
                for positives, count in zip(tactical_positives, tactical_counts, strict=True)
            ],
        )
    return dict(policy_loss=policy, value_loss=None if az else value, outcome_loss=outcome,
                entropy=None if az else entropy, kl=None if az else kl, clip_fraction=None if az else clipped,
                az_target_kl=kl if az else None,
                rollout_pack_seconds=max(row[0] for row in rank_data),
                grad_norm=gradient_norm / steps, grad_norm_max=peak_grad_norm,
                peak_grad_batch=peak_grad_batch, min_optimizer_batch=min_optimizer_batch,
                grad_clipped_fraction=clipped_grad_steps / steps,
                search_policy_loss=search_loss_sum / optimized_labels if optimized_labels else None,
                search_optimizer_labels=optimized_labels,
                action_q_loss=q_loss_sum / q_sample_count if q_sample_count else None,
                action_q_rows=q_sample_count, learning_rate=optimizer.param_groups[0]["lr"],
                optimizer_steps=steps, optimizer_samples=optimized_samples, **label_metrics, **critic_metrics)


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


def summarize_search_targets(stats):
    accepted = int(stats["search_target_labels"])
    return dict(
        selected=int(stats["search_target_roots"]),
        accepted=accepted,
        mean_confidence=stats["search_target_confidence_sum"] / accepted if accepted else None,
        mean_margin=stats["search_target_margin_sum"] / accepted if accepted else None,
    )


def accumulate_gumbel_quality(stats, quality):
    stats["gumbel/roots"] += 1
    for name in ("candidates", "legal_actions", "initial_worlds", "finalist_worlds", "finalist_world_wins",
                 "finalist_world_losses", "cutoff_split_checks", "cutoff_split_reversals"):
        stats[f"gumbel/{name}"] += getattr(quality, name)
    if quality.finalist_delta is not None:
        stats["gumbel/finalist_roots"] += 1
        stats["gumbel/finalist_delta"] += quality.finalist_delta
    if quality.finalist_delta_std is not None:
        stats["gumbel/finalist_spread_roots"] += 1
        stats["gumbel/finalist_delta_std"] += quality.finalist_delta_std


def gumbel_quality_summary(stats):
    sums = {name: stats[f"gumbel/{name}"] for name in GUMBEL_STATS}
    if not sums["roots"]:
        return None

    def ratio(total, count):
        return sums[total] / sums[count] if sums[count] else None

    counts = ("roots", "finalist_roots", "finalist_worlds", "finalist_world_wins", "finalist_world_losses",
              "cutoff_split_checks", "cutoff_split_reversals")
    return dict(
        **{name: int(sums[name]) for name in counts},
        mean_candidates=ratio("candidates", "roots"),
        legal_candidate_coverage=ratio("candidates", "legal_actions"),
        mean_initial_paired_worlds=ratio("initial_worlds", "roots"),
        mean_finalist_paired_worlds=ratio("finalist_worlds", "finalist_roots"),
        mean_winner_paired_delta=ratio("finalist_delta", "finalist_roots"),
        mean_winner_paired_delta_std=ratio("finalist_delta_std", "finalist_spread_roots"),
        cutoff_split_reversal_rate=ratio("cutoff_split_reversals", "cutoff_split_checks"),
    )


def _replay_round(path: Path, rank: int) -> int | None:
    parts = path.name.removesuffix(".npz").split("-")
    if len(parts) != 4 or parts[0] != "iteration" or parts[2] != "shard" or not (parts[1] + parts[3]).isdigit():
        return None
    return int(parts[1]) if int(parts[3]) == rank else None


def restore_replay(replay: deque, directory: Path, first: int, rank: int) -> int:
    """Reload committed rounds before ``first``; drop rounds written by an uncommitted attempt."""
    from .actor_shards import load_shard

    rounds = []
    for path in sorted(directory.glob("iteration-*-shard-*.npz")) if directory.is_dir() else []:
        iteration = _replay_round(path, rank)
        if iteration is None:
            continue
        if iteration >= first:
            path.unlink(missing_ok=True)
        elif iteration >= first - replay.maxlen:
            rounds.append(iteration)
    for iteration in sorted(rounds):
        replay.append(load_shard(directory, iteration, rank)[0])
    return sum(len(cohort) for cohort in replay)


def persist_replay(directory: Path, iteration: int, rank: int, samples: list[Sample], keep: int) -> None:
    """Write this round before its checkpoint commits, keeping the newest ``keep`` rounds."""
    from .actor_shards import prune_actor_shards, publish_shard

    rows = [row for row in samples if not row.policy_only]
    if rows:
        publish_shard(directory, iteration, rank, rows, {}, [0.0])
    if iteration - keep >= 0:
        prune_actor_shards(directory, iteration - keep)


def include_actor_shards(path, iteration, samples, scores, stats, runtime):
    from .actor_shards import load_shard, ready_shards

    # Freeze membership on rank zero so every complete shard is assigned exactly once.
    selections = [ready_shards(path, iteration) if runtime.rank == 0 else None]
    if runtime.world_size > 1:
        dist.broadcast_object_list(selections, src=0, device=runtime.device)
    for shard_id in selections[0][runtime.rank::runtime.world_size]:
        external, opponents, counts = load_shard(path, iteration, shard_id)
        if set(opponents) != set(scores) or not MIN_SHARD_STATS <= len(counts) <= len(STATS):
            raise ValueError(f"Actor shard {shard_id} has incompatible league or rollout statistics")
        counts = list(counts) + [0.0] * (len(STATS) - len(counts))
        samples.extend(external)
        for opponent, results in opponents.items():
            for index, value in enumerate(results):
                scores[opponent][index] += value
        for index, (key, value) in enumerate(zip(STATS, counts, strict=True)):
            if not key.startswith("rollout_seconds_") and key not in ACTOR_STATS:
                stats[index] += value
        stats[STATS.index("external_actor_shards")] += 1
        stats[STATS.index("external_actor_games")] += sum(counts[STATS.index(key)] for key in ("red_wins", "draws", "black_wins"))
        stats[STATS.index("external_actor_decisions")] += len(external)


def train(args):
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    actor_shards = output / "actor-shards" if args.use_actor_shards else None
    last = output / "last.pt"
    if not args.resume and (last.exists() or next(output.glob("snapshot-*.pt"), None)):
        raise FileExistsError(f"Run directory already has checkpoints: {output}; use --resume")
    runtime = init_runtime(args.device, args.bf16)
    try:
        checkpoint = (torch.load(last, map_location="cpu", weights_only=True, mmap=args.checkpoint_mmap)
                      if args.resume else None)
        if checkpoint and checkpoint["seed"] != args.seed:
            raise ValueError("Use the same --seed when resuming")
        previous_algorithm = checkpoint.get("algorithm", "ppo") if checkpoint else args.algorithm
        switching = previous_algorithm != args.algorithm
        if switching and not (previous_algorithm == "ppo" and args.algorithm == "alphazero" and args.warm_start_ppo):
            raise ValueError(f"Checkpoint uses {previous_algorithm}, requested {args.algorithm}")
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
        if args.critic_aux and not config.critic_aux:
            config = replace(config, critic_aux=True)
        if config.critic_aux and not args.critic_aux:
            raise ValueError("A trainable auxiliary critic checkpoint requires --critic-aux")
        if args.az_q_width and config.action_q_width not in (0, args.az_q_width):
            raise ValueError("Resume with the checkpoint's action Q width")
        if args.az_q_width and not config.action_q_width:
            config = replace(config, action_q_width=args.az_q_width)
        if config.action_q_width and (args.algorithm != "alphazero" or not args.az_q_weight):
            raise ValueError("A trainable Q checkpoint requires a positive AlphaZero Q loss weight")
        torch.manual_seed(args.seed)
        model = PolicyValueNet(config)
        had_outcome = True
        if checkpoint:
            had_outcome = load_policy_state(model, checkpoint["model"])
            had_action_q = any(name.startswith("action_q.") for name in checkpoint["model"])
            had_critic_aux = any(name.startswith("critic_aux.") for name in checkpoint["model"])
        if args.algorithm == "alphazero":
            model.value.requires_grad_(False)
        model.to(runtime.device)
        network = model
        if runtime.world_size > 1:
            ids = None if runtime.device.type == "cpu" else [runtime.device.index]
            network = DistributedDataParallel(model, device_ids=ids)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        first = 1
        warmup = None
        if checkpoint:
            if not switching:
                restore_optimizer(optimizer, checkpoint["optimizer"], model, had_outcome, had_action_q=had_action_q,
                                  had_critic_aux=had_critic_aux,
                                  mapped_checkpoint=args.checkpoint_mmap)
                saved_lr = optimizer.param_groups[0]["lr"]
                # A changed rate on restored Adam moments ramps from the saved rate,
                # and a restart during the ramp resumes from the rate last committed.
                if args.lr_warmup_steps and saved_lr != args.lr:
                    warmup = LinearWarmup(saved_lr, args.lr, args.lr_warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = args.lr if warmup is None else warmup.start
            first = checkpoint["iteration"] + 1
            del checkpoint
        elif runtime.rank == 0:
            # Commit an authoritative starting state before creating any league snapshots.
            save_training_state(last, model, optimizer, 0, [], args.seed, reward_settings, args.algorithm, args.az_root_selection)
        if runtime.world_size > 1:
            dist.barrier()
        memory_backend = runtime.accelerator_memory()
        opponent_cache = OpponentCache(args.opponent_cache_size, config, output, runtime, args.inference_batch)
        # Search targets stay valid for later updates, so AlphaZero replays the
        # previous rounds held on this rank. The window refills after a restart.
        replay: deque[list[Sample]] = deque(maxlen=args.az_replay_iterations - 1)
        replay_dir = (output / "replay" / f"rank-{runtime.rank:03d}"
                      if getattr(args, "az_replay_persist", False) and replay.maxlen else None)
        restored_replay = restore_replay(replay, replay_dir, first, runtime.rank) if replay_dir is not None else 0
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
            reanalysis_pool = None
            if args.az_reanalysis_per_rank:
                from .reanalysis import ReanalysisPool

                reanalysis_pool = ReanalysisPool(
                    args.az_reanalysis_per_rank,
                    seed=random.Random(f"reanalyze/{args.seed}/{iteration}/{runtime.rank}").getrandbits(64),
                    checkpoint=iteration - 1, path=output / "reanalysis" / f"rank-{runtime.rank}.json",
                    provenance=f"{args.seed}/{config.width}/{config.layers}/{runtime.rank}",
                )
            samples, scores, stats = collect(
                model, config, pool, output, args, runtime, iteration, reward, opponent_cache=opponent_cache,
                reanalysis_pool=reanalysis_pool,
            )
            if actor_shards is not None:
                include_actor_shards(actor_shards, iteration, samples, scores, stats, runtime)
            sampled = time.monotonic()
            stats = runtime.sum(torch.tensor(stats, dtype=torch.float32, device=runtime.device)).tolist()
            league = [0, 0, 0]
            if pool:
                table = torch.tensor([scores[item.iteration] for item in pool], device=runtime.device, dtype=torch.int32)
                for item, results in zip(pool, runtime.sum(table).tolist(), strict=True):
                    item.record(*results)
                    league = [total + result for total, result in zip(league, results)]
            optimization_started = time.monotonic()
            window = len(replay) + 1
            # Replayed rows teach the policy only. A game's positions share one outcome label, so
            # reusing them lets the value head memorize finished games (seen live: fresh NLL 0.89 -> 1.56).
            replayed = [replace(row, value_label=False) for cohort in replay for row in cohort]
            metrics = optimize(network, optimizer, samples + replayed, args, runtime, warmup=warmup)
            replay.append(samples)
            replay_samples = runtime.sum(torch.tensor(len(replayed), device=runtime.device))
            metrics.update(replay_samples=int(replay_samples), replay_window_iterations=window)
            if replay_dir is not None:
                save_started = time.monotonic()
                persist_replay(replay_dir, iteration, runtime.rank, samples, replay.maxlen)
                metrics.update(replay_save_seconds=time.monotonic() - save_started,
                               replay_restored_samples=restored_replay if iteration == first else 0)
            optimization_seconds = time.monotonic() - optimization_started
            checkpoint_started = time.monotonic()
            if iteration % args.snapshot_every == 0:
                pool.append(Snapshot(iteration))
                pool = pool[-args.pool_size:]
                if runtime.rank == 0:
                    weights = {name: parameter.detach().cpu() for name, parameter in model.state_dict().items()}
                    atomic_save(dict(model_config=asdict(config), model=weights), output / pool[-1].filename)
            if runtime.rank == 0:
                save_training_state(last, model, optimizer, iteration, pool, args.seed, reward_settings,
                                    args.algorithm, args.az_root_selection)
                if actor_shards is not None and iteration >= 2:
                    from .actor_shards import prune_actor_shards

                    prune_actor_shards(actor_shards, iteration - 2)
                checkpoint_seconds = time.monotonic() - checkpoint_started
            local_measurements = [sampled - started, optimization_seconds, time.monotonic() - started]
            if memory_backend is not None:
                local_measurements += [memory_backend.max_memory_allocated(runtime.device) / 2**20,
                                       memory_backend.max_memory_reserved(runtime.device) / 2**20]
            measurements = runtime.gather(local_measurements)
            if runtime.rank == 0:
                stats_by_name = dict(zip(STATS, stats, strict=True))
                roots = int(stats_by_name["az_root_count"])
                forced = int(stats_by_name["az_forced_roots"])
                proven = int(stats_by_name["az_proven_roots"])
                searched = roots - forced - proven
                alphazero = None if not roots else dict(
                    root_selection=args.az_root_selection,
                    searched_decisions=searched, forced_decisions=forced, proved_decisions=proven,
                    simulations_per_root=stats_by_name["az_simulations"] / max(1, searched),
                    base_simulations=args.az_simulations, max_simulations=args.az_max_simulations or args.az_simulations,
                    learner_simulations=int(stats_by_name["az_simulations"]),
                    network_batches=int(stats_by_name["az_network_batches"]),
                    network_positions=int(stats_by_name["az_network_rows"]), cache_hits=int(stats_by_name["az_cache_hits"]),
                    reanalyzed=int(stats_by_name["az_reanalyzed"]), historical_policy=int(stats_by_name["az_historical_policy"]),
                    reanalysis_candidates=args.az_reanalysis_candidates if args.az_reanalysis_per_rank else None,
                    reanalysis_simulations=args.az_reanalysis_simulations if args.az_reanalysis_per_rank else None,
                    action_q_weight=args.az_q_weight, action_q_bias=args.az_q_bias,
                    mean_visit_entropy=stats_by_name["az_root_entropy"] / max(1, searched),
                    mean_top_visit_share=stats_by_name["az_root_top_share"] / max(1, searched),
                    mean_visited_moves=stats_by_name["az_visited_moves"] / max(1, searched),
                    mean_target_entropy=stats_by_name["az_target_entropy"] / roots,
                    mean_target_top_share=stats_by_name["az_target_top_share"] / roots,
                    mean_prior_to_search_value_gap=stats_by_name["az_value_shift"] / roots,
                    c_puct=args.az_c_puct, dirichlet_fraction=args.az_dirichlet_fraction,
                    dirichlet_alpha=args.az_dirichlet_alpha, opening_plies=args.az_opening_plies,
                    opening_temperature=args.az_temperature, outcome_weight=args.az_outcome_weight,
                    gumbel_candidates=args.az_gumbel_candidates if args.az_root_selection == "gumbel" else None,
                    gumbel_scale=args.az_gumbel_scale if args.az_root_selection == "gumbel" else None,
                    gumbel_c_scale=args.az_gumbel_c_scale if args.az_root_selection == "gumbel" else None,
                    paired_layout_quality=gumbel_quality_summary(stats_by_name),
                    warm_started_from_ppo=switching and iteration == first,
                    full_search_fraction=stats_by_name["az_full_roots"] / roots,
                    value_labeled_fraction=stats_by_name["value_labeled_decisions"] / max(1, stats_by_name["learner_decisions"]),
                    resigned_games=int(stats_by_name["resigned_games"]),
                    resign_check_games=int(stats_by_name["resign_check_games"]),
                    resign_false_positives=int(stats_by_name["resign_false_positives"]),
                    resign_false_positive_rate=(stats_by_name["resign_false_positives"] / stats_by_name["resign_check_games"]
                                                if stats_by_name["resign_check_games"] else None),
                )
                memory = {} if memory_backend is None else dict(
                    accelerator_peak_allocated_mib_by_rank=[item[3] for item in measurements],
                    accelerator_peak_reserved_mib_by_rank=[item[4] for item in measurements],
                )
                line = json.dumps(dict(
                    iteration=iteration, algorithm=args.algorithm, alphazero=alphazero, **summarize(stats_by_name, league),
                    **{field: int(stats_by_name[field]) for field in ACTOR_STATS},
                    shaping=reward.shaping, draw_margin=reward.draw_margin, draw_reward=reward.draw,
                    reward_settings=reward_settings,
                    game_diagnostics=summarize_games(stats_by_name),
                    search_target_diagnostics=summarize_search_targets(stats_by_name),
                    policy_diagnostics={phase: summarize_policy([stats_by_name[f"policy/{phase}/{field}"]
                                                                  for field in POLICY_TOTALS])
                                        for phase in POLICY_PHASES},
                    rules_wdl_diagnostics={key: value for key, value in summarize_wdl(
                        [stats_by_name[f"wdl/{field}"] for field in WDL_TOTALS]
                    ).items() if not roots or not key.startswith("shaped_true_value_")},
                    optimizer_sample_fraction=min(1., metrics.get("optimizer_samples", 0) /
                                                  stats_by_name["learner_decisions"]),
                    checkpoint_seconds=checkpoint_seconds,
                    rollout_phase_mean_seconds={phase: stats_by_name[f"rollout_seconds_{phase}"] / runtime.world_size
                                                for phase in ROLLOUT_PHASES},
                    collection_settings=dict(
                        ranks=runtime.world_size, games_per_rank=args.games_per_rank,
                        active_games_per_rank=args.active_games_per_rank or args.games_per_rank,
                        inference_batch_per_rank=args.inference_batch, device=args.device, bf16=args.bf16,
                        search_cpu_workers_per_rank=args.search_cpu_workers,
                        opponent_cache_size=args.opponent_cache_size,
                        search_targets_per_rank=args.search_targets_per_rank, search_start=args.search_start,
                        search_candidates=args.search_candidates, search_worlds=args.search_worlds,
                        search_depth=args.search_depth, search_target_temperature=args.search_target_temperature,
                    ),
                    optimizer_settings=dict(
                        lr=args.lr, lr_warmup_steps=args.lr_warmup_steps, replay_iterations=args.az_replay_iterations,
                        batch_per_rank=args.batch, nominal_global_batch=args.batch * runtime.world_size,
                        epochs=args.epochs, clip=args.clip, target_kl=args.target_kl, grad_norm=args.grad_norm,
                        entropy=args.entropy, value_weight=args.value_weight, outcome_weight=args.outcome_weight,
                        gae_lambda=args.gae_lambda, search_target_weight=args.search_target_weight,
                        critic_tactical_weight=args.az_tactical_weight, critic_material_weight=args.az_material_weight,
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
            if reanalysis_pool is not None:
                reanalysis_pool.save(iteration)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def parse_training_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "npu"), default="cpu")
    parser.add_argument("--algorithm", choices=("ppo", "alphazero"), default="ppo")
    parser.add_argument("--use-actor-shards", action="store_true", help="consume completed same-version actor cohorts")
    parser.add_argument("--az-upgrade", action="store_true",
                        help="use exact tactics, adaptive Gumbel budgets, an action Q head and recent reanalysis")
    parser.add_argument("--critic-aux", action="store_true",
                        help="learn realized tactical events and visible material changes from self-play")
    parser.add_argument("--warm-start-ppo", action="store_true",
                        help="allow AlphaZero to resume from PPO weights with a fresh optimizer")
    parser.add_argument("--az-simulations", type=int, default=32)
    parser.add_argument("--az-opening-plies", type=int, default=30)
    parser.add_argument("--az-root-selection", choices=("puct", "gumbel"), default="puct")
    parser.add_argument("--az-gumbel-candidates", type=int, default=4)
    parser.add_argument("--az-max-simulations", type=int, help="adaptive simulation cap with --az-upgrade")
    parser.add_argument("--az-reanalysis-candidates", type=int, help="candidate count for reanalysis")
    parser.add_argument("--az-reanalysis-simulations", type=int, help="simulation budget for reanalysis")
    for name, default in dict(az_c_puct=1.5, az_dirichlet_alpha=0.3, az_dirichlet_fraction=0.25,
                              az_temperature=1.0, az_outcome_weight=1.0, az_gumbel_scale=1.0,
                              az_gumbel_c_scale=0.25).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=default)
    for switch in ("bf16", "resume", "smoke-model", "reference-model", "prioritized"):
        parser.add_argument(f"--{switch}", action="store_true")
    parser.add_argument("--active-games-per-rank", type=int,
                        help="refill active slots until the rank's fixed game quota has been admitted")
    parser.add_argument("--search-cpu-workers", type=int, default=1,
                        help="CPU processes per GPU for learner Gumbel search (1 uses in-process search)")
    parser.add_argument("--az-replay-iterations", type=int, default=1,
                        help="AlphaZero rounds per update window, the current round plus earlier ones held per rank")
    parser.add_argument("--lr-warmup-steps", type=int, default=0,
                        help="optimizer steps to ramp from a resumed checkpoint's learning rate to --lr")
    parser.add_argument("--az-replay-persist", action="store_true",
                        help="store each rank's replay rounds in the run directory so a restart keeps the window")
    parser.add_argument("--az-full-search-fraction", type=float, default=1.0,
                        help="share of learner moves searched with the full budget and used as policy labels")
    parser.add_argument("--az-fast-simulations", type=int, default=16,
                        help="Gumbel simulations for the remaining, value-only moves")
    parser.add_argument("--az-fast-candidates", type=int, default=4)
    parser.add_argument("--az-self-play-values", action="store_true",
                        help="train outcome and critic heads only on self-play games")
    parser.add_argument("--az-resign-threshold", type=float,
                        help="self-play resignation below this root value for --az-resign-plies own moves")
    parser.add_argument("--az-resign-plies", type=int, default=3)
    parser.add_argument("--az-resign-check-fraction", type=float, default=0.1,
                        help="self-play games that never resign, used to measure false resignations")
    parser.add_argument("--opponent-cache-size", type=int, default=0,
                        help="number of frozen snapshot actors retained on each rank between rounds")
    parser.add_argument("--checkpoint-mmap", action="store_true",
                        help="memory-map CPU checkpoint tensors while restoring last.pt with --resume")
    parser.add_argument("--search-targets-per-rank", type=int, default=0,
                        help="maximum learner positions per rank and round labeled by search after --search-start")
    parser.add_argument("--search-target-temperature", type=float, default=0.1,
                        help="temperature for turning mean search scores into a candidate distribution")
    parser.add_argument("--search-target-weight", type=float, default=0.05,
                        help="weight of the confidence-weighted search policy loss")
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
    if args.critic_aux and args.algorithm != "alphazero":
        parser.error("--critic-aux requires --algorithm alphazero")
    if args.search_cpu_workers < 1 or (args.search_cpu_workers > 1 and
            (args.algorithm != "alphazero" or args.az_root_selection != "gumbel")):
        parser.error("Parallel search requires a positive worker count and Gumbel AlphaZero")
    if args.az_replay_iterations < 1 or (args.az_replay_iterations > 1 and args.algorithm != "alphazero"):
        parser.error("Replay needs a positive window, and windows beyond one round require AlphaZero")
    if args.lr_warmup_steps < 0:
        parser.error("Learning rate warmup steps must be nonnegative")
    if not (math.isfinite(args.az_full_search_fraction) and 0 < args.az_full_search_fraction <= 1):
        parser.error("The full-search fraction must lie in (0, 1]")
    if args.az_full_search_fraction < 1 and (
            args.algorithm != "alphazero" or args.az_root_selection != "gumbel"
            or not 1 <= args.az_fast_candidates <= args.az_fast_simulations):
        parser.error("Playout cap randomization requires Gumbel AlphaZero and 1 <= fast candidates <= fast simulations")
    if (args.az_self_play_values or args.az_replay_persist) and args.algorithm != "alphazero":
        parser.error("Self-play value labels and persistent replay require AlphaZero")
    if args.az_resign_threshold is not None and (
            args.algorithm != "alphazero" or not -1 < args.az_resign_threshold < 0 or args.az_resign_plies < 1
            or not 0 <= args.az_resign_check_fraction < 1):
        parser.error("Resignation needs AlphaZero, a threshold in (-1, 0), positive plies and a check fraction in [0, 1)")
    args.az_tactical_weight = 0.05 if args.critic_aux else 0.
    args.az_material_weight = 0.05 if args.critic_aux else 0.
    args.az_tactical = args.az_upgrade
    if not args.az_upgrade and any(value is not None for value in (
        args.az_max_simulations, args.az_reanalysis_candidates, args.az_reanalysis_simulations,
    )):
        parser.error("Adaptive budget and reanalysis settings require --az-upgrade")
    if args.az_upgrade and args.az_max_simulations is None:
        args.az_max_simulations = 24
    args.az_adaptive_margin = 0.12
    args.az_prediction_cache_size = 1024 if args.az_upgrade else 0
    args.az_q_width = 64 if args.az_upgrade else 0
    args.az_q_weight = 0.10 if args.az_upgrade else 0.
    args.az_q_bias = 0.15 if args.az_upgrade else 0.
    args.az_reanalysis_per_rank = 24 if args.az_upgrade else 0
    if args.az_reanalysis_simulations is None:
        args.az_reanalysis_simulations = 48
    if args.az_reanalysis_candidates is None:
        args.az_reanalysis_candidates = min(args.az_gumbel_candidates, args.az_reanalysis_simulations)
    if args.az_upgrade and (args.algorithm != "alphazero" or args.az_root_selection != "gumbel"
                            or args.az_simulations > args.az_max_simulations
                            or args.az_reanalysis_simulations <= args.az_max_simulations
                            or not 1 <= args.az_reanalysis_candidates <= args.az_reanalysis_simulations):
        parser.error("--az-upgrade requires Gumbel AlphaZero, base <= cap < reanalysis, and valid reanalysis candidates")
    if args.warm_start_ppo and (args.algorithm != "alphazero" or not args.resume):
        parser.error("--warm-start-ppo requires --algorithm alphazero --resume")
    if args.use_actor_shards and args.algorithm != "alphazero":
        parser.error("External actor shards require AlphaZero policy and outcome targets")
    if args.algorithm == "alphazero":
        if args.search_targets_per_rank or any(getattr(args, name) not in (None, 0) for name in STRICT_REWARD_SETTINGS):
            parser.error("AlphaZero uses tree visit counts and rules outcomes, so disable PPO search labels and shaping")
        positive = (args.az_c_puct, args.az_dirichlet_alpha, args.az_temperature, args.az_outcome_weight)
        if (args.az_simulations < 2 or args.az_opening_plies < 0
                or not all(math.isfinite(value) and value > 0 for value in positive)
                or not 0 <= args.az_dirichlet_fraction <= 1):
            parser.error("Invalid AlphaZero search or loss settings")
        if args.az_root_selection == "gumbel" and (
            not 1 <= args.az_gumbel_candidates <= args.az_simulations
            or not math.isfinite(args.az_gumbel_scale) or args.az_gumbel_scale < 0
            or not math.isfinite(args.az_gumbel_c_scale) or args.az_gumbel_c_scale <= 0
        ):
            parser.error("Invalid Gumbel root candidate count or scaling")
    if args.smoke_model and args.reference_model:
        parser.error("Select at most one alternate model size")
    integer_settings = (args.iterations, args.games_per_rank, args.inference_batch, args.batch,
                        args.epochs, args.snapshot_every, args.pool_size, args.search_start,
                        args.search_candidates, args.search_worlds)
    if min(integer_settings) < 1 or args.search_depth < 0 or not 0 <= args.seed < 2**63:
        parser.error("Iteration, batch, pool and search counts must be positive, depth nonnegative, and seed in [0, 2**63)")
    if args.active_games_per_rank is not None and not 1 <= args.active_games_per_rank <= args.games_per_rank:
        parser.error("Active games per rank must be between one and games per rank")
    if args.opponent_cache_size < 0:
        parser.error("Opponent cache size must be nonnegative")
    if args.search_targets_per_rank < 0:
        parser.error("Search targets per rank must be nonnegative")
    if not math.isfinite(args.search_target_temperature) or args.search_target_temperature <= 0:
        parser.error("Search target temperature must be finite and positive")
    if not math.isfinite(args.search_target_weight) or args.search_target_weight < 0:
        parser.error("Search target weight must be finite and nonnegative")
    if args.search_targets_per_rank and (args.search_candidates < 2 or args.search_worlds < 2
                                         or not args.search_target_weight):
        parser.error("Search targets require at least two candidates, two worlds and a positive weight")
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
    return args


def main(argv=None):
    train(parse_training_args(argv))


if __name__ == "__main__":
    main()
