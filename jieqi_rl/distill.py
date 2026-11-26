"""Distil jqe's searched moves and evaluations into a PolicyValueNet.

Training streams the npz shards written by ``jqe_data``. Each loader worker owns a disjoint, reshuffled
slice of the shard files on every pass, concatenates a group of shards, and cuts it into random batches,
so one batch mixes positions from thousands of games. The file list is rescanned on every pass, which
lets training start while the generators are still writing.

Targets, all from the mover's side:
- policy: jqe's chosen move, with a little label smoothing over the legal moves;
- both WDL heads: jqe's score mapped to a win probability (as jqe trains its own value net), mixed with
  the game result; a search that returned no score falls back to the result alone.

Shards whose path hashes into the validation bucket never reach training, which splits by game.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .jqe_data import NO_SCORE, load_shard
from .model import ACTIONS, HISTORY_LENGTH, ModelConfig, ModelInput, PolicyValueNet, load_policy_state

SCORE_SCALE = 430.0  # jqe maps its score to a win probability with sigmoid(score / 430)
VALIDATION_BUCKETS = 128  # one shard in this many is held out
LEGAL_BUCKET = 16  # pad the legal-move width to a multiple of this, so compiled shapes repeat
_PER_POSITION = ("board", "global_features", "black_to_move", "move", "score", "bound", "result", "ply")


def is_validation(path: Path) -> bool:
    """Hold out a shard by its worker/shard name, so the split survives moving the data."""
    key = f"{path.parent.name}/{path.name}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % VALIDATION_BUCKETS == 0


def list_shards(roots: list[Path], *, validation: bool) -> list[Path]:
    found = sorted(path for root in roots for path in root.glob("worker-*/shard-*.npz"))
    return [path for path in found if is_validation(path) == validation]


def concat_shards(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Join loaded shards, rebasing the history and legal-move offsets."""
    joined = {key: np.concatenate([part[key] for part in parts]) for key in _PER_POSITION}
    for name in ("history", "legal"):
        offsets, base = [np.zeros(1, np.int64)], 0
        for part in parts:
            offsets.append(part[f"{name}_offsets"][1:] + base)
            base += len(part[name])
        joined[name] = np.concatenate([part[name] for part in parts])
        joined[f"{name}_offsets"] = np.concatenate(offsets)
    return joined


def value_targets(score: np.ndarray, bound: np.ndarray, result: np.ndarray, score_weight: float) -> np.ndarray:
    """Soft (win, draw, loss) targets: score_weight of jqe's score, the rest the game result."""
    rows = np.arange(len(result))
    outcome = np.zeros((len(result), 3), np.float32)
    outcome[rows, 1 - result.astype(np.int64)] = 1.0  # +1 win -> 0, 0 draw -> 1, -1 loss -> 2
    win = 1.0 / (1.0 + np.exp(-score.astype(np.float32) / SCORE_SCALE))
    searched = np.stack((win, np.zeros_like(win), 1.0 - win), axis=1)
    weight = np.where(bound == NO_SCORE, 0.0, score_weight).astype(np.float32)[:, None]
    return weight * searched + (1.0 - weight) * outcome


def build_batch(arrays: dict[str, np.ndarray], rows: np.ndarray, score_weight: float) -> dict[str, torch.Tensor]:
    """Collate positions into compact tensors: right-aligned history, legal moves padded with ACTIONS."""
    history_end = arrays["history_offsets"][rows + 1]
    history_length = history_end - arrays["history_offsets"][rows]
    columns = np.arange(HISTORY_LENGTH)
    valid = columns[None, :] >= HISTORY_LENGTH - history_length[:, None]
    source = np.where(valid, history_end[:, None] - HISTORY_LENGTH + columns[None, :], 0)
    history = arrays["history"][source] if len(arrays["history"]) else np.zeros((*source.shape, 6), np.uint8)
    history[~valid] = 0

    legal_start = arrays["legal_offsets"][rows]
    legal_length = arrays["legal_offsets"][rows + 1] - legal_start
    width = -(-int(legal_length.max()) // LEGAL_BUCKET) * LEGAL_BUCKET
    slots = np.arange(width)
    present = slots[None, :] < legal_length[:, None]
    legal = np.where(present, arrays["legal"][np.where(present, legal_start[:, None] + slots[None, :], 0)],
                     ACTIONS).astype(np.int16)
    move = arrays["move"][rows]
    hits = (legal == move[:, None]) & present  # never match the ACTIONS padding
    if not hits.any(axis=1).all():
        raise ValueError("a stored move is not among its position's legal moves")
    return dict(
        board=torch.from_numpy(arrays["board"][rows]),
        global_features=torch.from_numpy(arrays["global_features"][rows]),
        history=torch.from_numpy(history),
        history_valid=torch.from_numpy(valid),
        black_to_move=torch.from_numpy(arrays["black_to_move"][rows]),
        legal_actions=torch.from_numpy(legal),
        target=torch.from_numpy(hits.argmax(axis=1)),
        wdl=torch.from_numpy(value_targets(arrays["score"][rows], arrays["bound"][rows], arrays["result"][rows],
                                           score_weight)),
    )


def model_input(batch: dict[str, torch.Tensor], device: torch.device) -> ModelInput:
    def move(name, dtype=None):
        tensor = batch[name].to(device, non_blocking=True)
        return tensor if dtype is None else tensor.to(dtype)

    return ModelInput(move("board", torch.long), move("global_features"), move("history", torch.long),
                      move("history_valid"), move("black_to_move"), move("legal_actions", torch.long))


class ShardStream(IterableDataset):
    """An endless stream of training batches from a growing set of shard directories."""

    def __init__(self, roots: list[Path], batch_size: int, *, shards_per_group: int, score_weight: float,
                 seed: int, rank: int = 0, world_size: int = 1) -> None:
        super().__init__()
        self.roots, self.batch_size, self.shards_per_group = roots, batch_size, shards_per_group
        self.score_weight, self.seed, self.rank, self.world_size = score_weight, seed, rank, world_size

    def __iter__(self):
        info = get_worker_info()
        workers, worker = (1, 0) if info is None else (info.num_workers, info.id)
        streams, stream = self.world_size * workers, self.rank * workers + worker
        rng = np.random.default_rng([self.seed, stream])
        cycle = 0
        while True:
            files = list_shards(self.roots, validation=False)
            if len(files) < streams:
                time.sleep(30)  # wait for the generators to write a shard per stream
                continue
            random.Random(f"{self.seed}/{cycle}").shuffle(files)
            mine = files[stream::streams]
            for first in range(0, len(mine), self.shards_per_group):
                arrays = concat_shards([load_shard(path)[0] for path in mine[first:first + self.shards_per_group]])
                order = rng.permutation(len(arrays["move"]))
                for start in range(0, len(order) - self.batch_size + 1, self.batch_size):
                    yield build_batch(arrays, order[start:start + self.batch_size], self.score_weight)
            cycle += 1


def losses(heads, batch: dict[str, torch.Tensor], device: torch.device, smoothing: float):
    """Policy cross-entropy against jqe's move and soft-target WDL cross-entropy for both value heads."""
    logits, shaped, outcome = heads
    target = batch["target"].to(device, non_blocking=True)
    wdl = batch["wdl"].to(device, non_blocking=True)
    legal = batch["legal_actions"].to(device, non_blocking=True) < ACTIONS
    log_policy = logits.float().log_softmax(dim=-1)
    chosen = -log_policy.gather(1, target[:, None]).squeeze(1)
    uniform = -log_policy.masked_fill(~legal, 0.0).sum(dim=1) / legal.sum(dim=1)
    policy = ((1 - smoothing) * chosen + smoothing * uniform).mean()
    outcome_log = outcome.float().log_softmax(dim=-1)
    outcome_loss = -(wdl * outcome_log).sum(dim=1).mean()
    shaped_loss = -(wdl * shaped.float().log_softmax(dim=-1)).sum(dim=1).mean()
    with torch.no_grad():
        accuracy = (logits.argmax(dim=-1) == target).float().mean()
        probabilities = outcome_log.exp()
        predicted = probabilities[:, 0] - probabilities[:, 2]
        value_error = (predicted - (wdl[:, 0] - wdl[:, 2])).square().mean()
        entropy = -(log_policy.exp() * log_policy.masked_fill(~legal, 0.0)).sum(dim=1).mean()
    return policy, outcome_loss, shaped_loss, dict(policy=chosen.mean(), accuracy=accuracy,
                                                    value_mse=value_error, entropy=entropy)


class Validation:
    """A fixed held-out set, recorded on the first start so every resume scores the same positions."""

    def __init__(self, out: Path, roots: list[Path], shards: int, positions: int, batch_size: int,
                 score_weight: float) -> None:
        record = out / "validation-shards.json"
        if record.exists():
            paths = [Path(path) for path in json.loads(record.read_text(encoding="utf-8"))]
        else:
            paths = list_shards(roots, validation=True)[:shards]
            record.write_text(json.dumps([str(path) for path in paths], indent=1), encoding="utf-8")
        self.batches = []
        if paths:
            arrays = concat_shards([load_shard(path)[0] for path in paths])
            count = min(positions, len(arrays["move"])) // batch_size * batch_size
            order = np.random.default_rng(0).permutation(len(arrays["move"]))[:count]
            self.batches = [build_batch(arrays, np.sort(order[start:start + batch_size]), score_weight)
                            for start in range(0, count, batch_size)]
        self.positions = sum(len(batch["target"]) for batch in self.batches)

    @torch.no_grad()
    def __call__(self, model: PolicyValueNet, device: torch.device, smoothing: float) -> dict[str, float]:
        if not self.batches:
            return {}
        model.eval()
        totals: dict[str, float] = {}
        for batch in self.batches:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                heads = model(model_input(batch, device), packed_policy=True, include_outcome=True)
            policy, outcome, shaped, extra = losses(heads, batch, device, smoothing)
            for name, value in dict(extra, outcome=outcome, shaped=shaped).items():
                totals[name] = totals.get(name, 0.0) + float(value)
        model.train()
        return {f"val_{name}": value / len(self.batches) for name, value in totals.items()}


def learning_rate(step: int, args) -> float:
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
    floor = args.lr * args.final_lr_fraction
    return floor + (args.lr - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def parameter_groups(model: torch.nn.Module, weight_decay: float):
    """Decay the matrices of linear layers only, not norms, biases or embeddings."""
    decay, keep = [], []
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            if not parameter.requires_grad:
                continue
            (decay if isinstance(module, torch.nn.Linear) and name == "weight" else keep).append(parameter)
    return [dict(params=decay, weight_decay=weight_decay), dict(params=keep, weight_decay=0.0)]


def atomic_save(payload: dict, path: Path) -> None:
    temporary = path.with_name(path.name + ".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def model_config(args) -> ModelConfig:
    return ModelConfig(width=args.width, layers=args.layers, heads=args.heads, ffn_width=args.ffn_width,
                       history_width=args.history_width, history_layers=args.history_layers,
                       history_heads=args.history_heads, history_tokens=args.history_tokens,
                       action_width=args.action_width)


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
        torch.backends.cudnn.allow_tf32 = True
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    checkpoint = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    config = ModelConfig(**checkpoint["model_config"]) if checkpoint else model_config(args)
    torch.manual_seed(args.seed)
    model = PolicyValueNet(config)
    if checkpoint:
        load_policy_state(model, checkpoint["model"])
    elif args.init:
        load_policy_state(model, torch.load(args.init, map_location="cpu", weights_only=True)["model"])
    model.to(device).train()
    optimizer = torch.optim.AdamW(parameter_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.98),
                                  fused=device.type == "cuda")
    step = seen = 0
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, seen = checkpoint["step"], checkpoint["positions"]
        del checkpoint
    network = model
    if distributed:
        network = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if device.type == "cuda"
                                                            else None)
    if args.compile:
        torch._dynamo.config.cache_size_limit = 64
        network = torch.compile(network)
    roots = [Path(root) for root in args.data]
    per_rank = args.batch // world_size
    stream = ShardStream(roots, per_rank, shards_per_group=args.shards_per_group, score_weight=args.score_weight,
                         seed=args.seed + 7919 * step, rank=rank, world_size=world_size)
    loader = DataLoader(stream, batch_size=None, num_workers=args.loader_workers, pin_memory=device.type == "cuda",
                        prefetch_factor=4 if args.loader_workers else None,
                        persistent_workers=args.loader_workers > 0)
    validation = Validation(out, roots, args.val_shards, args.val_positions, per_rank, args.score_weight) \
        if rank == 0 else None
    log = open(out / "log.jsonl", "a", encoding="utf-8") if rank == 0 else None

    def record(entry: dict) -> None:
        if log is not None:
            line = json.dumps(entry)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

    def save(path: Path) -> None:
        if rank == 0:
            atomic_save(dict(model=model.state_dict(), model_config=asdict(config), optimizer=optimizer.state_dict(),
                             step=step, positions=seen, iteration=0, algorithm="distill",
                             settings={key: str(value) for key, value in vars(args).items()}), path)

    record(dict(event="start", step=step, positions=seen, world_size=world_size, batch=args.batch,
                parameters=sum(parameter.numel() for parameter in model.parameters()), config=asdict(config),
                validation_positions=validation.positions if validation else None))
    deadline = time.monotonic() + args.hours * 3600
    sums: dict[str, float] = {}
    window_start, window_steps = time.monotonic(), 0
    stopping = False
    for batch in loader:
        if step >= args.steps or stopping:
            break
        rate = learning_rate(step, args)
        for group in optimizer.param_groups:
            group["lr"] = rate
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            heads = network(model_input(batch, device), packed_policy=True, include_outcome=True)
        policy, outcome, shaped, extra = losses(heads, batch, device, args.label_smoothing)
        loss = policy + args.outcome_weight * outcome + args.shaped_weight * shaped
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
        optimizer.step()
        step += 1
        seen += args.batch
        window_steps += 1
        for name, value in dict(extra, loss=loss, outcome=outcome, shaped=shaped, grad_norm=grad_norm).items():
            sums[name] = sums.get(name, 0.0) + value.detach()
        if step % args.log_every == 0:
            values = torch.stack([sums[name] for name in sorted(sums)]) / window_steps
            if distributed:
                dist.all_reduce(values)
                values /= world_size
            # Every rank stops at the same step: the deadline is decided collectively here.
            flag = torch.tensor([float(time.monotonic() > deadline)], device=device)
            if distributed:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            stopping = bool(flag.item())
            elapsed = time.monotonic() - window_start
            record(dict(event="train", step=step, positions=seen, lr=rate,
                        positions_per_second=round(window_steps * args.batch / elapsed),
                        **{name: round(float(value), 5) for name, value in zip(sorted(sums), values)}))
            sums, window_start, window_steps = {}, time.monotonic(), 0
        if step % args.val_every == 0 or step % args.save_every == 0:
            if validation is not None and step % args.val_every == 0:
                record(dict(event="validation", step=step, positions=seen,
                            **{k: round(v, 5) for k, v in validation(model, device, args.label_smoothing).items()}))
            if step % args.save_every == 0:
                save(last)
                if step % args.snapshot_every == 0:
                    save(out / f"step-{step:07d}.pt")
            if distributed:
                dist.barrier()
    save(last)
    if validation is not None:
        record(dict(event="validation", step=step, positions=seen,
                    **{k: round(v, 5) for k, v in validation(model, device, args.label_smoothing).items()}))
    record(dict(event="stop", step=step, positions=seen))
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Distil jqe shards into a PolicyValueNet.")
    parser.add_argument("--data", nargs="+", required=True, help="jqe_data output directories")
    parser.add_argument("--out", type=Path, required=True, help="run directory; resumes from its last.pt")
    parser.add_argument("--init", help="checkpoint to start a new run from")
    parser.add_argument("--compile", action="store_true")
    defaults = dict(width=384, layers=10, heads=6, ffn_width=1536, history_width=128, history_layers=2,
                    history_heads=4, history_tokens=8, action_width=128, batch=4096, steps=60_000,
                    warmup_steps=2000, loader_workers=8, shards_per_group=24, log_every=100, val_every=2000,
                    save_every=1000, snapshot_every=10_000, val_shards=48, val_positions=131_072, seed=0)
    for name, value in defaults.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=value)
    for name, value in dict(lr=1e-3, final_lr_fraction=0.02, weight_decay=0.05, grad_norm=1.0,
                            label_smoothing=0.05, score_weight=0.7, outcome_weight=1.0, shaped_weight=0.25,
                            hours=1000.0).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=value)
    args = parser.parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.batch % world_size or min(args.batch, args.steps, args.log_every, args.val_every, args.save_every) < 1:
        parser.error("the batch must split evenly across ranks and counts must be positive")
    if args.snapshot_every % args.save_every or not 0 <= args.label_smoothing < 1 or not 0 <= args.score_weight <= 1:
        parser.error("snapshots must fall on saves; smoothing in [0, 1) and score weight in [0, 1]")
    return args


def main(argv=None) -> int:
    train(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
