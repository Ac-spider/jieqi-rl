"""AlphaZero-style learner over recent self-play shards, anchored by jqe distillation data.

Every optimizer step trains on one batch per rank built from two streams:
- self-play (``selfplay`` shards): the search's improved policy on fully searched positions, and a value target
  mixing the game result with the root search value;
- jqe (``jqe_data`` shards): jqe's move and its blended score/result target, exactly as in distillation.

Self-play shards are sampled uniformly from the newest ``--window-shards`` files, so the window slides as the
workers write. A throttle keeps the learner from reusing each generated self-play position more than
``--reuse`` times on average, and rank 0 publishes ``last.pt`` (weights and config) every ``--publish-every``
steps for the workers to reload.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from . import distill
from .model import ACTIONS, ModelConfig, PolicyValueNet, load_policy_state

SELFPLAY_FORMAT = "selfplay-1"
_SELFPLAY_PER_POSITION = ("board", "global_features", "black_to_move", "result", "full", "root_value", "selected",
                          "ply", "capped")


def load_selfplay(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    meta = json.loads(str(arrays.pop("meta")))
    if meta.get("format") != SELFPLAY_FORMAT:
        raise ValueError(f"{path}: unsupported self-play format {meta.get('format')}")
    # A game stopped by the ply cap has no rules result: its positions learn from the search value alone.
    arrays["capped"] = arrays["game_capped"][arrays["game"]]
    return arrays


def concat_selfplay(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    joined = {key: np.concatenate([part[key] for part in parts]) for key in _SELFPLAY_PER_POSITION}
    for name in ("history", "legal"):
        offsets, base = [np.zeros(1, np.int64)], 0
        for part in parts:
            offsets.append(part[f"{name}_offsets"][1:] + base)
            base += len(part[name])
        joined[name] = np.concatenate([part[name] for part in parts])
        joined[f"{name}_offsets"] = np.concatenate(offsets)
    joined["policy"] = np.concatenate([part["policy"] for part in parts])
    return joined


def selfplay_batch(arrays: dict[str, np.ndarray], rows: np.ndarray, result_weight: float,
                   value_weight: float = 1.0) -> dict[str, torch.Tensor]:
    """The distillation layout plus a soft policy target, its row weight and a result/root-value WDL target."""
    # Reuse the jqe collation for inputs by pointing "move" at the played move (always legal).
    shim = dict(arrays, move=arrays["selected"], score=np.zeros_like(arrays["selected"]),
                bound=np.zeros(len(arrays["selected"]), np.int8))
    batch = distill.build_batch(shim, rows, score_weight=0.0)
    legal = batch["legal_actions"]
    width = legal.shape[1]
    start = arrays["legal_offsets"][rows]
    length = arrays["legal_offsets"][rows + 1] - start
    slots = np.arange(width)
    present = slots[None, :] < length[:, None]
    target = np.where(present, arrays["policy"][np.where(present, start[:, None] + slots[None, :], 0)], 0)
    target = target.astype(np.float32)
    sums = target.sum(axis=1, keepdims=True)
    full = arrays["full"][rows] & (sums[:, 0] > 0)
    batch["policy_target"] = torch.from_numpy(np.where(full[:, None], target / np.maximum(sums, 1e-12), 0))
    batch["policy_weight"] = torch.from_numpy(full.astype(np.float32))
    result = arrays["result"][rows].astype(np.int64)
    outcome = np.zeros((len(rows), 3), np.float32)
    outcome[np.arange(len(rows)), 1 - result] = 1.0
    value = np.clip(arrays["root_value"][rows].astype(np.float32), -1, 1)
    searched = np.stack(((1 + value) / 2, np.zeros_like(value), (1 - value) / 2), axis=1)
    weight = np.where(arrays["capped"][rows], 0.0, result_weight).astype(np.float32)[:, None]
    batch["wdl"] = torch.from_numpy(weight * outcome + (1 - weight) * searched)
    batch["target"] = torch.from_numpy(target.argmax(axis=1))
    batch["value_weight"] = torch.full((len(rows),), float(value_weight))
    return batch


def merge(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Stack two batches, padding the legal-move width with ACTIONS and zero policy mass."""
    width = max(first["legal_actions"].shape[1], second["legal_actions"].shape[1])

    def pad(batch, key, value):
        tensor = batch[key]
        extra = width - tensor.shape[1]
        return torch.nn.functional.pad(tensor, (0, extra), value=value) if extra else tensor

    merged = {}
    for key in first:
        if key == "legal_actions":
            merged[key] = torch.cat((pad(first, key, ACTIONS), pad(second, key, ACTIONS)))
        elif key == "policy_target":
            merged[key] = torch.cat((pad(first, key, 0.0), pad(second, key, 0.0)))
        else:
            merged[key] = torch.cat((first[key], second[key]))
    return merged


class JqeStream(distill.ShardStream):
    def __iter__(self):
        for batch in super().__iter__():
            # ShardStream already built the jqe batch; add its one-hot target.
            one_hot = torch.zeros(batch["legal_actions"].shape, dtype=torch.float32)
            one_hot.scatter_(1, batch["target"][:, None], 1.0)
            batch["policy_target"] = one_hot
            batch["policy_weight"] = torch.ones(len(batch["target"]))
            batch["value_weight"] = torch.ones(len(batch["target"]))
            yield batch


def newest_shards(roots: list[Path], window: int, stale_seconds: float = 900) -> list[Path]:
    """The newest shards of every live worker by shard number, ``window`` in total, one stat per worker.

    Workers number their shards consecutively and write at similar rates, so the newest numbers of each
    worker approximate the newest shards overall. A worker whose newest shard is ``stale_seconds`` older
    than the newest shard of any worker has stopped, and its old shards leave the window.
    """
    by_worker = []
    for directory in _worker_directories(roots):
        names = sorted(entry.name for entry in os.scandir(directory)
                       if entry.name.startswith("shard-") and entry.name.endswith(".npz"))
        if names:
            try:
                written = os.stat(os.path.join(directory, names[-1])).st_mtime
            except FileNotFoundError:
                continue
            by_worker.append((Path(directory), names, written))
    if not by_worker:
        return []
    latest = max(written for _, _, written in by_worker)
    by_worker = [(directory, names) for directory, names, written in by_worker if written >= latest - stale_seconds]
    share = max(1, window // len(by_worker))
    return [directory / name for directory, names in by_worker for name in names[-share:]]


def _worker_directories(roots: list[Path]) -> list[str]:
    found = []
    for root in roots:
        try:
            found += [entry.path for entry in os.scandir(root) if entry.name.startswith("worker-")]
        except FileNotFoundError:
            continue
    return found


def shard_count(roots: list[Path]) -> int:
    return sum(1 for directory in _worker_directories(roots) for entry in os.scandir(directory)
               if entry.name.startswith("shard-") and entry.name.endswith(".npz"))


class SelfplayStream(IterableDataset):
    """Uniform samples from the newest self-play shards; the listing refreshes at most once a minute."""

    def __init__(self, roots: list[Path], batch_size: int, *, window_shards: int, shards_per_group: int,
                 result_weight: float, seed: int, rank: int, world_size: int, refresh_seconds: float = 60,
                 value_weight: float = 1.0) -> None:
        super().__init__()
        self.value_weight = value_weight
        self.roots, self.batch_size, self.window_shards = roots, batch_size, window_shards
        self.shards_per_group, self.result_weight = shards_per_group, result_weight
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.refresh_seconds = refresh_seconds

    def __iter__(self):
        info = get_worker_info()
        workers, worker = (1, 0) if info is None else (info.num_workers, info.id)
        rng = np.random.default_rng([self.seed, self.rank * workers + worker, 17])
        files, listed = [], -math.inf
        while True:
            if not files or time.monotonic() - listed > self.refresh_seconds:
                files, listed = newest_shards(self.roots, self.window_shards), time.monotonic()
            if not files:
                time.sleep(20)
                continue
            chosen = rng.choice(len(files), size=min(self.shards_per_group, len(files)), replace=False)
            try:
                arrays = concat_selfplay([load_selfplay(files[index]) for index in chosen])
            except (OSError, ValueError, KeyError):  # a shard replaced while listing; list again
                listed = -math.inf
                continue
            order = rng.permutation(len(arrays["result"]))
            for first in range(0, len(order) - self.batch_size + 1, self.batch_size):
                yield selfplay_batch(arrays, order[first:first + self.batch_size], self.result_weight,
                                     self.value_weight)


class GeneratedPositions:
    """Shard count times the mean positions per shard, re-sampled from recent shards now and then."""

    def __init__(self, roots: list[Path], refresh_seconds: float = 60) -> None:
        self.roots, self.refresh_seconds = roots, refresh_seconds
        self.value, self.updated, self.mean_rows, self.refreshes = 0, -math.inf, None, 0

    def __call__(self) -> int:
        if time.monotonic() - self.updated < self.refresh_seconds:
            return self.value
        self.updated = time.monotonic()
        shards = shard_count(self.roots)
        if shards and (self.mean_rows is None or self.refreshes % 10 == 0):
            recent = newest_shards(self.roots, 64)
            rows = []
            for path in recent[:: max(1, len(recent) // 16)]:
                try:
                    with np.load(path, allow_pickle=False) as data:
                        rows.append(len(data["result"]))
                except (OSError, ValueError, KeyError):
                    continue
            if rows:
                self.mean_rows = sum(rows) / len(rows)
        self.refreshes += 1
        self.value = int(shards * (self.mean_rows or 0))
        return self.value


def losses(heads, batch, device, smoothing: float):
    logits, shaped, outcome = heads
    target = batch["policy_target"].to(device, non_blocking=True)
    weight = batch["policy_weight"].to(device, non_blocking=True)
    wdl = batch["wdl"].to(device, non_blocking=True)
    legal = batch["legal_actions"].to(device, non_blocking=True) < ACTIONS
    log_policy = logits.float().log_softmax(dim=-1).masked_fill(~legal, 0.0)
    cross = -(target * log_policy).sum(dim=1)
    uniform = -log_policy.sum(dim=1) / legal.sum(dim=1)
    per_row = (1 - smoothing) * cross + smoothing * uniform
    policy = (per_row * weight).sum() / weight.sum().clamp_min(1.0)
    # Rows with zero value weight (for example self-play rows) teach the policy only.
    value_weight = batch["value_weight"].to(device, non_blocking=True)
    value_total = value_weight.sum().clamp_min(1.0)
    outcome_log = outcome.float().log_softmax(dim=-1)
    outcome_loss = (-(wdl * outcome_log).sum(dim=1) * value_weight).sum() / value_total
    shaped_loss = (-(wdl * shaped.float().log_softmax(dim=-1)).sum(dim=1) * value_weight).sum() / value_total
    with torch.no_grad():
        probabilities = outcome_log.exp()
        value_error = ((((probabilities[:, 0] - probabilities[:, 2]) - (wdl[:, 0] - wdl[:, 2])).square()
                        * value_weight).sum() / value_total)
        agreement = ((logits.argmax(dim=-1) == target.argmax(dim=-1)).float() * weight).sum() / weight.sum().clamp_min(1)
    return policy, outcome_loss, shaped_loss, dict(policy=(cross * weight).sum() / weight.sum().clamp_min(1.0),
                                                   accuracy=agreement, value_mse=value_error)


def train(args) -> None:
    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world_size, local_rank = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world_size, local_rank = 0, 1, 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "learner.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True) if state_path.exists() else None
    source = state if state is not None else torch.load(args.init, map_location="cpu", weights_only=True)
    config = ModelConfig(**source["model_config"])
    model = PolicyValueNet(config)
    load_policy_state(model, source["model"])
    model.to(device).train()
    optimizer = torch.optim.AdamW(distill.parameter_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.98),
                                  fused=device.type == "cuda")
    step = consumed = 0
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        step, consumed = state["step"], state["selfplay_consumed"]
    del source, state
    network = model
    if distributed:
        network = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda"
                                                            else None)
    if args.compile:
        torch._dynamo.config.cache_size_limit = 64
        network = torch.compile(network)

    per_rank = args.batch // world_size
    context = "forkserver" if sys.platform.startswith("linux") else None
    selfplay_rows = round(per_rank * (1 - args.jqe_fraction))
    jqe_rows = per_rank - selfplay_rows
    selfplay_roots = [Path(root) for root in args.selfplay]
    loaders = []
    if selfplay_rows:
        loaders.append(DataLoader(SelfplayStream(
            selfplay_roots, selfplay_rows, window_shards=args.window_shards, shards_per_group=args.shards_per_group,
            result_weight=args.result_weight, seed=args.seed + 7919 * step, rank=rank, world_size=world_size,
            value_weight=args.selfplay_value_weight),
            batch_size=None, num_workers=args.loader_workers, pin_memory=device.type == "cuda",
            prefetch_factor=4 if args.loader_workers else None, persistent_workers=args.loader_workers > 0,
            multiprocessing_context=context if args.loader_workers else None))
    if jqe_rows:
        loaders.append(DataLoader(JqeStream(
            [Path(root) for root in args.jqe], jqe_rows, shards_per_group=args.shards_per_group,
            score_weight=args.score_weight, seed=args.seed + 104729 + 7919 * step, rank=rank, world_size=world_size),
            batch_size=None, num_workers=max(1, args.loader_workers // 2), pin_memory=device.type == "cuda",
            prefetch_factor=4, persistent_workers=True, multiprocessing_context=context))
    log = open(out / "log.jsonl", "a", encoding="utf-8") if rank == 0 else None
    # Agreement with jqe on held-out distillation games, to watch how far self-play moves the policy.
    validation = (distill.Validation(out, [Path(root) for root in args.jqe], 24, args.val_positions, 1024,
                                     args.score_weight) if rank == 0 and args.jqe else None)

    def record(entry):
        if log is not None:
            line = json.dumps(entry)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

    def publish(final=False):
        if rank != 0:
            return
        weights = dict(model=model.state_dict(), model_config=asdict(config), step=step, iteration=step,
                       algorithm="selfplay")
        # Commit the training state before exposing the weights to the workers.
        distill.atomic_save(dict(weights, optimizer=optimizer.state_dict(), selfplay_consumed=consumed),
                            state_path)
        distill.atomic_save(weights, out / "last.pt")
        if final or step % args.snapshot_every == 0:
            distill.atomic_save(weights, out / f"step-{step:07d}.pt")
            if validation is not None:
                record(dict(event="validation", step=step, **{key: round(value, 5) for key, value in
                                                              validation(model, device, 0.0).items()}))

    if step == 0:
        publish()  # the workers start from the initial weights
    if distributed:
        dist.barrier()
    record(dict(event="start", step=step, world_size=world_size, selfplay_rows=selfplay_rows, jqe_rows=jqe_rows,
                config=asdict(config)))
    positions_generated = GeneratedPositions(selfplay_roots)
    deadline = time.monotonic() + args.hours * 3600
    streams = zip(*loaders) if len(loaders) > 1 else ((batch,) for batch in loaders[0])
    sums, window_start, window_steps, waited = {}, time.monotonic(), 0, 0.0
    generated = 0
    while step < args.steps:
        # Throttle on self-play reuse, and stop on the deadline, both decided by rank 0 for every rank.
        while True:
            flags = torch.zeros(2, device=device)
            if rank == 0:
                if selfplay_rows and step % args.log_every == 0:
                    generated = positions_generated()
                flags[0] = float(selfplay_rows > 0 and (generated < args.min_positions or
                                                        consumed > args.reuse * generated))
                flags[1] = float(time.monotonic() > deadline)
            if distributed:
                dist.broadcast(flags, 0)
            if flags[1] or not flags[0]:
                break
            time.sleep(15)
            waited += 15
            if rank == 0:
                generated = positions_generated()
        if flags[1]:
            break
        parts = next(streams)
        batch = parts[0] if len(parts) == 1 else merge(*parts)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1.0, (step + 1) / args.warmup_steps)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            heads = network(distill.model_input(batch, device), packed_policy=True, include_outcome=True)
        policy, outcome, shaped, extra = losses(heads, batch, device, args.label_smoothing)
        loss = policy + args.outcome_weight * outcome + args.shaped_weight * shaped
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
        optimizer.step()
        step += 1
        consumed += selfplay_rows * world_size
        window_steps += 1
        for name, value in dict(extra, loss=loss, outcome=outcome, grad_norm=grad_norm).items():
            sums[name] = sums.get(name, 0.0) + value.detach()
        if step % args.log_every == 0:
            values = torch.stack([sums[name] for name in sorted(sums)]) / window_steps
            if distributed:
                dist.all_reduce(values)
                values /= world_size
            elapsed = time.monotonic() - window_start
            record(dict(event="train", step=step, selfplay_generated=generated, selfplay_consumed=consumed,
                        reuse=round(consumed / max(1, generated), 2), waited_seconds=round(waited),
                        positions_per_second=round(window_steps * args.batch / max(1e-6, elapsed - waited)),
                        **{name: round(float(value), 5) for name, value in zip(sorted(sums), values)}))
            sums, window_start, window_steps, waited = {}, time.monotonic(), 0, 0.0
        if step % args.publish_every == 0:
            publish()
            if distributed:
                dist.barrier()
    publish(final=True)
    record(dict(event="stop", step=step))
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selfplay", nargs="+", required=True, help="self-play shard directories")
    parser.add_argument("--jqe", nargs="*", default=[], help="jqe_data directories")
    parser.add_argument("--out", type=Path, required=True, help="learner directory; workers read its last.pt")
    parser.add_argument("--init", help="weights for a new learner, e.g. a distilled checkpoint")
    parser.add_argument("--compile", action="store_true")
    for name, value in dict(batch=4096, steps=10_000_000, warmup_steps=500, loader_workers=8, shards_per_group=16,
                            window_shards=4000, min_positions=500_000, log_every=50, publish_every=250,
                            snapshot_every=2500, val_positions=65_536, seed=1).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=value)
    for name, value in dict(lr=2e-4, weight_decay=0.05, grad_norm=1.0, label_smoothing=0.0, jqe_fraction=0.5,
                            selfplay_value_weight=1.0,
                            score_weight=0.7, result_weight=0.75, outcome_weight=1.0, shaped_weight=0.25, reuse=4.0,
                            hours=1000.0).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=value)
    args = parser.parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.batch % world_size or not 0 <= args.jqe_fraction <= 1 or (args.jqe_fraction and not args.jqe):
        parser.error("the batch must split across ranks; a jqe fraction needs --jqe directories")
    if not (args.out / "learner.pt").exists() and not args.init:
        parser.error("a new learner needs --init")
    if args.publish_every < 1 or args.snapshot_every % args.publish_every:
        parser.error("snapshots must fall on publications")
    return args


def main(argv=None) -> int:
    train(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
