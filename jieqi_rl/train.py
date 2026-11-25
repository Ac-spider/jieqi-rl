"""Synchronous outcome-only PPO with frozen league opponents and DDP support."""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .game import Game
from .league import Snapshot, choose_snapshots
from .model import ModelConfig, PolicyValueNet, encode_batch, expected_outcome
from .ppo import Decision, Sample, ppo_terms, terminal_samples
from .search import Search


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

    @property
    def learner_turn(self) -> bool:
        return self.opponent is None or self.game.turn == self.learner_color


def atomic_save(payload, path: Path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_training_state(path, model, optimizer, iteration, pool, seed):
    atomic_save(dict(
        model_config=asdict(model.config), model=model.state_dict(), optimizer=optimizer.state_dict(),
        iteration=iteration, league=[asdict(item) for item in pool], seed=seed,
    ), path)


class Actor:
    def __init__(self, model, runtime: Runtime, batch_size: int):
        self.model = model.eval()
        self.runtime = runtime
        self.batch_size = batch_size

    def _predict(self, observations):
        inputs = encode_batch(observations, self.runtime.device)
        with self.runtime.amp():
            logits, wdl = self.model(inputs)
        return logits.float(), expected_outcome(wdl)

    @torch.inference_mode()
    def sample(self, observations, record: bool = True):
        decisions = []
        for start in range(0, len(observations), self.batch_size):
            group = observations[start : start + self.batch_size]
            logits, values = self._predict(group)
            policy = torch.distributions.Categorical(logits=logits, validate_args=False)
            actions = policy.sample()
            chosen = actions.tolist()
            if record:
                log_probs = policy.log_prob(actions).tolist()
                decisions.extend(Decision(*items) for items in zip(group, chosen, log_probs, values.tolist()))
            else:
                decisions.extend(chosen)
        return decisions

    @torch.inference_mode()
    def search_predictions(self, observations):
        logits, values = [], []
        for start in range(0, len(observations), self.batch_size):
            policy, value = self._predict(observations[start : start + self.batch_size])
            logits.append(policy.cpu().numpy())
            values.append(value.cpu().numpy())
        return np.concatenate(logits), np.concatenate(values)


def parallel_phase(executor, operation, items):
    futures = [executor.submit(operation, item) for item in items]
    # Do not release any native game handles until peers in this phase have stopped using them.
    wait(futures)
    return [future.result() for future in futures]


def collect(model, config, pool, output, args, runtime, iteration, executor):
    rng = random.Random(f"league/{args.seed}/{iteration}/{runtime.rank}")
    deal_rng = random.Random(f"deal/{args.seed}/{iteration}/{runtime.rank}")
    learner = Actor(model, runtime, args.inference_batch)
    opponents = {}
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
                frozen.load_state_dict(payload["model"])
                del payload
                opponents[snapshot.iteration] = Actor(frozen.to(runtime.device), runtime, args.inference_batch)
            episodes.append(Episode(
                Game(deal_rng.getrandbits(64)), snapshot.iteration if snapshot else None,
                rng.randrange(2), search and snapshot is not None,
            ))

        def advance(item):
            episode, action = item
            episode.game.step(action)

        active = episodes.copy()
        total_plies = 0
        while active:
            observations = parallel_phase(executor, lambda episode: episode.game.observe(), active)
            learner_batch = []
            opponent_batches = defaultdict(list)
            for index, episode in enumerate(active):
                if episode.learner_turn:
                    learner_batch.append(index)
                else:
                    opponent_batches[episode.opponent, episode.search].append(index)
            actions = [None] * len(active)
            learner_observations = [observations[index] for index in learner_batch]
            for index, decision in zip(learner_batch, learner.sample(learner_observations), strict=True):
                actions[index] = decision.action
                active[index].decisions[decision.observation.turn].append(decision)
            for (opponent, uses_search), indices in opponent_batches.items():
                actor = opponents[opponent]
                batch = [observations[index] for index in indices]
                if uses_search:
                    if opponent not in searchers:
                        searchers[opponent] = Search(
                            actor.search_predictions, candidates=args.search_candidates, worlds=args.search_worlds,
                            depth=args.search_depth, batch_size=args.inference_batch,
                            rng=random.Random(rng.getrandbits(64)), deterministic=False,
                        )
                    chosen = searchers[opponent].select(batch)
                else:
                    chosen = actor.sample(batch, record=False)
                for index, action in zip(indices, chosen, strict=True):
                    actions[index] = action
            parallel_phase(executor, advance, zip(active, actions, strict=True))
            total_plies += len(active)
            active = [episode for episode in active if episode.game.outcome is None]

        samples = []
        draws = 0
        for episode in episodes:
            result = episode.game.outcome
            draws += result == 0
            for color, decisions in enumerate(episode.decisions):
                samples.extend(terminal_samples(decisions, result if color == 0 else -result, args.gae_lambda))
            if episode.opponent is not None and not episode.search:
                learner_result = result if episode.learner_color == 0 else -result
                scores[episode.opponent][1 - learner_result] += 1
        matchup_counts = [
            sum(episode.opponent is None for episode in episodes),
            sum(episode.opponent is not None and not episode.search for episode in episodes),
            sum(episode.search for episode in episodes),
        ]
        return samples, scores, [len(samples), total_plies, draws, *matchup_counts]
    finally:
        for episode in episodes:
            episode.game.close()


def optimize(network, optimizer, samples: list[Sample], args, runtime):
    network.train()
    device = runtime.device
    advantages = torch.tensor([row.advantage for row in samples], device=device)
    moments = torch.stack((advantages.sum(), advantages.square().sum(), advantages.new_tensor(len(samples))))
    total, squares, count = runtime.sum(moments).unbind()
    if count.item() == 0:
        raise RuntimeError("No learner decisions were collected")
    mean = total / count
    variance = (squares / count - mean.square()).clamp_min(0)
    advantages = (advantages - mean) / (variance + 1e-8).sqrt()
    # Every rank executes the same number of steps. Padding contributes no loss or statistics.
    nonempty = runtime.sum(torch.tensor(int(bool(samples)), device=device, dtype=torch.int32))
    if nonempty.item() != runtime.world_size:
        raise RuntimeError("Each rank must collect at least one learner decision")
    local_batches = (len(samples) + args.batch - 1) // args.batch
    batches = torch.tensor(local_batches, device=device, dtype=torch.int32)
    if runtime.world_size > 1:
        dist.all_reduce(batches, op=dist.ReduceOp.MAX)
    batch_count = batches.item()
    metrics = torch.zeros(5, device=device)
    steps = 0
    stop = False
    for _ in range(args.epochs):
        order = torch.randperm(len(samples)).tolist()
        for start in range(0, batch_count * args.batch, args.batch):
            indices = order[start : start + args.batch]
            real = len(indices)
            if not real:
                indices = [0]
            batch = [samples[index] for index in indices]
            observations = [row.decision.observation for row in batch]
            actions = torch.tensor([row.decision.action for row in batch], device=device)
            old = torch.tensor([row.decision.log_prob for row in batch], device=device)
            result = torch.tensor([row.result for row in batch], device=device)
            selected_advantages = advantages[torch.tensor(indices, device=device)]
            inputs = encode_batch(observations, device)
            optimizer.zero_grad(set_to_none=True)
            with runtime.amp():
                logits, wdl = network(inputs)
            terms = ppo_terms(logits.float(), wdl.float(), actions, old, selected_advantages, result, args.clip)
            totals = torch.stack([term[:real].sum() for term in terms])
            reported = runtime.sum(torch.cat((totals.detach(), totals.new_tensor([real]))))
            if not torch.isfinite(reported).all().item():
                raise RuntimeError("Non-finite PPO statistics")
            policy, value, entropy, kl = totals.unbind()
            loss = (policy + args.value_weight * value - args.entropy * entropy) * runtime.world_size / reported[4]
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(network.parameters(), args.grad_norm)
            finite = runtime.sum(torch.isfinite(norm).to(torch.int32))
            if finite.item() != runtime.world_size:
                raise RuntimeError("Non-finite gradients")
            optimizer.step()
            metrics += reported
            steps += 1
            if args.target_kl and (reported[3] / reported[4]).item() > args.target_kl:
                stop = True
                break
        if stop:
            break
    policy, value, entropy, kl = (metrics[:4] / metrics[4]).tolist()
    return dict(policy_loss=policy, value_loss=value, entropy=entropy, kl=kl, optimizer_steps=steps)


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
        pool = [Snapshot(**item) for item in checkpoint["league"]] if checkpoint else []
        for snapshot in pool:
            if not (output / snapshot.filename).is_file():
                raise FileNotFoundError(output / snapshot.filename)
        if checkpoint:
            config = ModelConfig(**checkpoint["model_config"])
        else:
            config = ModelConfig.small() if args.smoke_model else ModelConfig()
        torch.manual_seed(args.seed)
        model = PolicyValueNet(config)
        if checkpoint:
            model.load_state_dict(checkpoint["model"])
        model.to(runtime.device)
        network = model
        if runtime.world_size > 1:
            ids = None if runtime.device.type == "cpu" else [runtime.device.index]
            network = DistributedDataParallel(model, device_ids=ids)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        first = 1
        if checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = args.lr
            first = checkpoint["iteration"] + 1
            del checkpoint
        elif runtime.rank == 0:
            # Commit an authoritative starting state before creating any league snapshots.
            save_training_state(last, model, optimizer, 0, [], args.seed)
        if runtime.world_size > 1:
            dist.barrier()
        with ThreadPoolExecutor(args.workers) as executor:
            for iteration in range(first, args.iterations + 1):
                started = time.monotonic()
                torch.manual_seed(random.Random(f"torch/{args.seed}/{iteration}/{runtime.rank}").getrandbits(63))
                samples, scores, counts = collect(model, config, pool, output, args, runtime, iteration, executor)
                sampled = time.monotonic()
                totals = runtime.sum(torch.tensor(counts, dtype=torch.int32, device=runtime.device))
                if pool:
                    table = torch.tensor([scores[item.iteration] for item in pool], device=runtime.device, dtype=torch.int32)
                    for item, (wins, ties, losses) in zip(pool, runtime.sum(table).tolist(), strict=True):
                        item.wins += wins
                        item.draws += ties
                        item.losses += losses
                metrics = optimize(network, optimizer, samples, args, runtime)
                if iteration % args.snapshot_every == 0:
                    pool.append(Snapshot(iteration))
                    pool = pool[-args.pool_size:]
                    if runtime.rank == 0:
                        atomic_save(dict(model_config=asdict(config), model=model.state_dict()), output / pool[-1].filename)
                if runtime.rank == 0:
                    save_training_state(last, model, optimizer, iteration, pool, args.seed)
                    decisions, plies, draws, self_play, historical, searched = totals.tolist()
                    print(json.dumps(dict(
                        iteration=iteration, learner_decisions=decisions, plies=plies, draws=draws,
                        self_play_games=self_play, historical_opponent_games=historical, search_opponent_games=searched,
                        games=args.games_per_rank * runtime.world_size, sampling_seconds=sampled - started,
                        iteration_seconds=time.monotonic() - started, **metrics,
                    )), flush=True)
                if runtime.world_size > 1:
                    dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "npu"), default="cpu")
    for switch in ("bf16", "resume", "smoke-model", "prioritized"):
        parser.add_argument(f"--{switch}", action="store_true")
    for name, default in dict(iterations=100, seed=0, workers=4, games_per_rank=64, inference_batch=64,
                              batch=64, epochs=3, snapshot_every=10, pool_size=16, search_start=21,
                              search_candidates=4, search_worlds=8, search_depth=1).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    for name, default in dict(lr=1e-4, clip=0.2, gae_lambda=0.98, entropy=0.01, value_weight=0.5,
                              grad_norm=1.0, target_kl=0.03, recent_fraction=0.3, older_fraction=0.1,
                              search_fraction=0.1).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=default)
    args = parser.parse_args(argv)
    integer_settings = (args.iterations, args.workers, args.games_per_rank, args.inference_batch, args.batch,
                        args.epochs, args.snapshot_every, args.pool_size, args.search_start,
                        args.search_candidates, args.search_worlds)
    if min(integer_settings) < 1 or args.search_depth < 0 or not 0 <= args.seed < 2**63:
        parser.error("Iteration, worker, batch, pool and search counts must be positive, depth nonnegative, and seed in [0, 2**63)")
    fractions = (args.recent_fraction, args.older_fraction, args.search_fraction)
    if not all(0 <= fraction <= 1 for fraction in fractions) or sum(fractions) > 1:
        parser.error("Opponent fractions must be nonnegative and sum to at most one")
    if not (args.lr > 0 and 0 < args.clip < 1 and 0 <= args.gae_lambda <= 1 and args.grad_norm > 0
            and args.target_kl >= 0 and args.entropy >= 0 and args.value_weight >= 0):
        parser.error("Invalid PPO hyperparameters")
    train(args)


if __name__ == "__main__":
    main()
