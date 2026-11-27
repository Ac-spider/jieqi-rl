"""Train one self-play value candidate and score it on disjoint worker cohorts.

Run from the repository root with python -m scripts.value_study. Prepare a
cohort once before launching a sweep so that all candidates see the same files.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from jieqi_rl import distill, learner
from jieqi_rl.model import ACTIONS, ModelConfig, PolicyValueNet, load_policy_state


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def cohort_paths(args):
    paths = sorted({path.resolve() for root in args.selfplay for path in root.glob("worker-*/shard-*.npz")})
    by_worker = {}
    steps = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
        minimum = meta.get("checkpoint_step_min", meta.get("checkpoint_step"))
        maximum = meta.get("checkpoint_step_max", meta.get("checkpoint_step"))
        if args.min_checkpoint_step is not None and (minimum is None or minimum < args.min_checkpoint_step):
            continue
        by_worker.setdefault(path.parent.name, []).append(path)
        if minimum is not None and maximum is not None:
            steps.append((minimum, maximum))
    workers = sorted(by_worker)
    rng = np.random.default_rng([args.seed, 313])
    rng.shuffle(workers)
    selection_count = max(1, round(len(workers) * args.holdout_fraction))
    test_count = max(1, round(len(workers) * args.test_fraction))
    if len(workers) <= selection_count + test_count:
        raise ValueError(f"need training, selection and test workers; found {len(workers)} eligible workers")
    splits = dict(selection=workers[:selection_count],
                  test=workers[selection_count:selection_count + test_count],
                  train=workers[selection_count + test_count:])
    cohort = {}
    for split, names in splits.items():
        limit = args.train_shards_per_worker if split == "train" else args.val_shards_per_worker
        selected = []
        for worker in sorted(names):
            worker_paths = by_worker[worker]
            # The corpus is frozen at preparation time. Sample each worker's
            # eligible history instead of evaluating the newest games only.
            rng.shuffle(worker_paths)
            selected.extend(worker_paths[:limit] if limit else worker_paths)
        cohort[split] = sorted(str(path) for path in selected)
    cohort["data"] = dict(seed=args.seed, found_shards=len(paths),
                          eligible_shards=sum(map(len, by_worker.values())),
                          min_checkpoint_step=min((pair[0] for pair in steps), default=None),
                          max_checkpoint_step=max((pair[1] for pair in steps), default=None))
    return cohort


def _draw_scale(slack, draw):
    """Fit P(draw | v) = fraction * (1 - |v|) by Bernoulli likelihood."""
    feasible = slack > 0
    draws = int(np.count_nonzero(feasible & draw))
    if not draws:
        return 0.0
    remaining, counts = np.unique(slack[feasible & ~draw].astype(np.float64), return_counts=True)
    lo, hi = 0.0, 1.0
    for _ in range(32):
        mid = (lo + hi) / 2
        if draws / mid > np.sum(counts * remaining / (1 - mid * remaining), dtype=np.float64):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def fit_draw_fractions(paths, per_worker, seed):
    """Use only finished games from training workers, with equal caps per worker."""
    rng = random.Random(f"{seed}/draw")
    workers = {}
    for path in paths:
        workers.setdefault(Path(path).parent.name, []).append(path)
    columns = [[], [], [], []]
    for files in workers.values():
        for path in rng.sample(files, min(len(files), per_worker)):
            with np.load(path, allow_pickle=False) as data:
                keep = ~data["game_capped"][data["game"]]
                root = data["root_value"][keep].astype(np.float32)
                columns[0].append(1 - np.minimum(np.abs(root), 1))
                columns[1].append(data["result"][keep] == 0)
                columns[2].append(data["full"][keep])
                columns[3].append(learner.value_phase(data["ply"][keep]))
    slack, draw, full, phase = [np.concatenate(column) for column in columns]
    if not len(draw):
        raise ValueError("draw calibration needs uncapped training games")
    pooled = _draw_scale(slack, draw)
    fractions = np.empty((2, 3))
    counts = np.empty((2, 3), dtype=int)
    for depth in range(2):
        for stage in range(3):
            keep = (full == bool(depth)) & (phase == stage)
            counts[depth, stage] = keep.sum()
            fractions[depth, stage] = _draw_scale(slack[keep], draw[keep]) if keep.any() else pooled
    return dict(draw_fractions=fractions.tolist(), positions=counts.tolist(),
                draws_at_abs_value_one=int(np.count_nonzero((slack == 0) & draw)))


def _jqe_paths(args):
    if args.jqe_val is None:
        heldout = distill.list_shards(args.jqe, validation=True)[:args.jqe_val_shards]
    elif args.jqe_val.is_file():
        # Distill's validation-shards.json records paths relative to the working directory.
        heldout = [Path(path) for path in json.loads(args.jqe_val.read_text(encoding="utf-8"))]
    else:
        heldout = sorted(args.jqe_val.glob("*.npz")) or distill.list_shards([args.jqe_val], validation=True)
    excluded = {path.resolve() for path in heldout}
    train = [path for path in distill.list_shards(args.jqe, validation=False) if path.resolve() not in excluded]
    if not heldout:
        raise ValueError("no held-out jqe shards; supply --jqe-val or a jqe root with validation-bucket shards")
    if args.jqe_fraction and args.eval_checkpoint is None and args.steps and not train:
        raise ValueError("jqe anchor enabled but no training shards found")
    return train, heldout


class StudyStream(IterableDataset):
    """Replay the prepared shard sample with the learner's collation."""

    def __init__(self, paths, batch_size, args, targets=None, *, jqe=False):
        super().__init__()
        self.paths, self.batch_size, self.args = paths, batch_size, args
        self.targets, self.jqe = targets, jqe

    def __iter__(self):
        args = self.args
        worker = get_worker_info()
        lane, lanes = (worker.id, worker.num_workers) if worker else (0, 1)
        rng = np.random.default_rng([args.seed, int(self.jqe), lane])
        schedule = np.random.default_rng([args.seed, int(self.jqe), 811])
        while True:
            order = schedule.permutation(len(self.paths))
            # Tiny smoke corpora can have more loaders than shards.
            mine = order[lane::lanes] if len(order) >= lanes else order
            yielded = False
            for start in range(0, len(mine), args.shards_per_group):
                paths = [Path(self.paths[i]) for i in mine[start:start + args.shards_per_group]]
                if self.jqe:
                    arrays = distill.concat_shards([distill.load_shard(path)[0] for path in paths])
                else:
                    arrays = learner.concat_selfplay([learner.load_selfplay(path, self.targets) for path in paths])
                rows = rng.permutation(len(arrays["result"]))
                for first in range(0, len(rows) - self.batch_size + 1, self.batch_size):
                    chosen = rows[first:first + self.batch_size]
                    yielded = True
                    if self.jqe:
                        yield learner.add_jqe_weights(distill.build_batch(arrays, chosen, args.score_weight),
                                                      args.jqe_value_weight)
                    else:
                        yield learner.selfplay_batch(arrays, chosen, args.result_weight, args.selfplay_value_weight)
            if not yielded:
                kind = "jqe" if self.jqe else "self-play"
                raise ValueError(f"{kind} loader lane {lane} could not assemble a batch of {self.batch_size} rows")


def data_loader(stream, num_workers, device):
    return DataLoader(stream, batch_size=None, num_workers=num_workers, pin_memory=device.type == "cuda",
                      persistent_workers=num_workers > 0)


def jqe_validation(paths, args):
    arrays = distill.concat_shards([distill.load_shard(path)[0] for path in paths])
    rng = np.random.default_rng([args.seed, 1301])
    eligible = np.flatnonzero(arrays["bound"] != distill.NO_SCORE)
    if not len(eligible):
        raise ValueError("jqe validation has no teacher scores")
    rows = rng.choice(eligible, min(args.val_positions, len(eligible)), replace=False)
    batches = []
    for start in range(0, len(rows), args.eval_batch):
        batch_rows = rows[start:start + args.eval_batch]
        score = np.clip(arrays["score"][batch_rows].astype(np.float64) / distill.SCORE_SCALE, -100, 100)
        teacher = 2 / (1 + np.exp(-score)) - 1
        batches.append((distill.build_batch(arrays, batch_rows, args.score_weight), teacher))
    return batches


def forward(model, batch, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(distill.model_input(batch, device), packed_policy=True, include_outcome=True)


def value_and_policy(heads, batch, device):
    logits, _, outcome = heads
    log_policy = logits.float().log_softmax(dim=-1)
    legal = batch["legal_actions"].to(device) < ACTIONS
    return outcome, log_policy.exp(), log_policy.masked_fill(~legal, 0)


def policy_kl(ref_prob, ref_log, log_policy):
    return (ref_prob * (ref_log - log_policy)).sum(dim=-1)


@torch.no_grad()
def reference_predictions(model, validation, device):
    predictions = []
    for batch, result, _, _ in validation.batches:
        outcome, prob, log = value_and_policy(forward(model, batch, device), batch, device)
        errors = learner.selfplay_outcome_errors(outcome, result)
        predictions.append((prob.cpu(), log.cpu(), errors.cpu()))
    return predictions


def worker_summary(values, workers, bootstrap, seed):
    """Bootstrap workers; each draw preserves the positions within a repeated worker."""
    names, inverse = np.unique(workers, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=values)
    interval = None
    if len(names) > 1 and bootstrap:
        rng = np.random.default_rng(seed)
        draws = rng.integers(len(names), size=(bootstrap, len(names)))
        samples = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        interval = np.quantile(samples, (0.025, 0.975)).tolist()
    return float(sums.sum() / counts.sum()), interval


@torch.no_grad()
def evaluate(model, device, validation, reference, jqe, args, *, baseline=False, comparison=None):
    was_training = model.training
    model.eval()
    phases, workers, metrics = [], [], []
    if comparison is None:
        comparison = [None] * len(reference)
    for (batch, result, ply, worker), (ref_prob, ref_log, ref_errors), compare in zip(
            validation.batches, reference, comparison, strict=True):
        if baseline:
            errors = ref_errors
            kl = torch.zeros(len(result))
        else:
            outcome, _, log = value_and_policy(forward(model, batch, device), batch, device)
            errors = learner.selfplay_outcome_errors(outcome, result).cpu()
            kl = policy_kl(ref_prob, ref_log, log.cpu())
        columns = [errors, kl, errors[:, 0] - ref_errors[:, 0]]
        if compare is not None:
            columns.append(errors - compare[2])
        metrics.append(torch.column_stack(columns).numpy())
        phases.append(learner.value_phase(ply))
        workers.append(np.asarray(worker))
    metrics = np.concatenate(metrics)
    phases, workers = np.concatenate(phases), np.concatenate(workers)
    result = {}
    for phase, keep in [("all", np.ones(len(phases), dtype=bool))] + [
            (name, phases == i) for i, name in enumerate(learner.SELFPLAY_PHASE_NAMES)]:
        if keep.any():
            keys = ("outcome_log_loss", "wdl_brier", "signed_value_mse", "policy_kl_to_init",
                    "outcome_log_loss_delta_init")
            scores = {key: float(column.mean()) for key, column in zip(keys, metrics[keep].T)}
            scores["expected_score_mse"] = scores["signed_value_mse"] / 4
            _, interval = worker_summary(metrics[keep, 4], workers[keep], args.bootstrap, args.seed)
            if metrics.shape[1] > 5:
                delta, interval_comparison = worker_summary(metrics[keep, 5], workers[keep], args.bootstrap, args.seed)
                scores.update(outcome_log_loss_delta_comparison=delta, comparison_delta_95_ci=interval_comparison,
                              signed_value_mse_delta_comparison=float(metrics[keep, 7].mean()))
            result[phase] = dict(scores, delta_95_ci=interval, positions=int(keep.sum()),
                                 workers=len(np.unique(workers[keep])))
    errors, blended_errors, correct, positions = 0.0, 0.0, 0, 0
    for batch, teacher in jqe:
        logits, _, outcome = forward(model, batch, device)
        probabilities = outcome.float().softmax(dim=-1).cpu().numpy()
        prediction = probabilities[:, 0] - probabilities[:, 2]
        errors += np.square(prediction - teacher).sum()
        wdl = batch["wdl"].numpy()
        blended_errors += np.square(prediction - (wdl[:, 0] - wdl[:, 2])).sum()
        correct += int((logits.argmax(dim=-1).cpu() == batch["target"]).sum())
        positions += len(teacher)
    model.train(was_training)
    return dict(selfplay=result, jqe_teacher_mse=float(errors / positions),
                jqe_blended_value_mse=float(blended_errors / positions),
                jqe_policy_agreement=correct / positions, jqe_positions=positions)


def load_model(path, device):
    source = torch.load(path, map_location="cpu", weights_only=True)
    config = ModelConfig(**source["model_config"])
    model = PolicyValueNet(config)
    load_policy_state(model, source["model"])
    return model.to(device)


def run(args):
    if args.cohort:
        cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    else:
        cohort = cohort_paths(args)
    worker_sets = []
    for split in ("train", "selection", "test"):
        paths = dict.fromkeys(Path(path).resolve() for path in cohort[split])
        cohort[split] = [str(path) for path in paths]
        worker_sets.append({path.parent.name for path in paths})
    if any(not workers for workers in worker_sets) or sum(map(len, worker_sets)) != len(set.union(*worker_sets)):
        raise ValueError("cohort must contain three disjoint sets of nonempty workers")
    if args.prepare_cohort:
        cohort["calibration"] = fit_draw_fractions(cohort["train"], args.calibration_shards_per_worker, args.seed)
        write_json(args.prepare_cohort, cohort)
        for split in ("selection", "test"):
            write_json(args.prepare_cohort.with_suffix(f".{split}.json"), cohort[split])
        write_json(args.prepare_cohort.with_suffix(".draw.json"), cohort["calibration"]["draw_fractions"])
        return
    args.out.mkdir(parents=True, exist_ok=False)

    def record(entry):
        line = json.dumps(entry, allow_nan=False)
        print(line, flush=True)
        with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    jqe_train, jqe_val = _jqe_paths(args)
    calibration = None
    if args.draw_aware:
        calibration = cohort.get("calibration")
        if calibration is None:
            calibration = fit_draw_fractions(cohort["train"], args.calibration_shards_per_worker, args.seed)
    fractions = None if calibration is None else np.asarray(calibration["draw_fractions"], dtype=np.float32)
    targets = learner.ValueTargets(mode=args.value_target, result_weight=args.result_weight, n_step=args.n_step,
                                   trace_lambda=args.trace_lambda, full_only=args.full_only, draw_fractions=fractions)
    split = "test" if args.eval_checkpoint else "selection"
    validation = learner.SelfplayValidation([Path(path) for path in cohort[split]], args.val_positions, args.eval_batch)
    jqe_batches = jqe_validation(jqe_val, args)
    initial = load_model(args.init, device).eval().requires_grad_(False)
    reference = reference_predictions(initial, validation, device)
    record(dict(event="start", settings={key: str(value) for key, value in vars(args).items()},
                counts={name: dict(shards=len(cohort[name]), workers=len(workers)) for name, workers in
                        zip(("train", "selection", "test"), worker_sets, strict=True)},
                data=cohort["data"], calibration=calibration, split=split))
    record(dict(event="validation", step=0, split=split,
                **evaluate(initial, device, validation, reference, jqe_batches, args, baseline=True)))
    if args.eval_checkpoint:
        model = load_model(args.eval_checkpoint, device).eval()
        comparison = None
        if args.compare_checkpoint:
            control = load_model(args.compare_checkpoint, device).eval()
            comparison = reference_predictions(control, validation, device)
        record(dict(event="test", split=split, checkpoint=str(args.eval_checkpoint),
                    comparison=str(args.compare_checkpoint) if args.compare_checkpoint else None,
                    **evaluate(model, device, validation, reference, jqe_batches, args, comparison=comparison)))
        return
    if not args.steps:
        return
    model = load_model(args.init, device).train()
    optimizer = torch.optim.AdamW(distill.parameter_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.98),
                                  fused=device.type == "cuda")
    network = model
    if args.compile:
        torch._dynamo.config.cache_size_limit = 64
        network = torch.compile(model)
    jqe_rows = args.batch - round(args.batch * (1 - args.jqe_fraction))
    selfplay_stream = iter(data_loader(StudyStream(cohort["train"], args.batch - jqe_rows, args, targets),
                                      args.loader_workers, device))
    jqe_stream = iter(data_loader(StudyStream(jqe_train, jqe_rows, args, jqe=True),
                                 min(args.loader_workers, 1), device)) if jqe_rows else None
    start_time = time.monotonic()
    for step in range(1, args.steps + 1):
        selfplay = next(selfplay_stream)
        batch = selfplay if jqe_stream is None else learner.merge(selfplay, next(jqe_stream))
        teacher = learner.reference_outcome(initial, selfplay, device) if args.reference_weight else None
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1.0, step / args.warmup_steps)
        loss, outcome, extra = learner.weighted_loss(
            forward(network, batch, device), batch, device, args.label_smoothing, args.outcome_weight, args.shaped_weight,
            reference_outcome=teacher, reference_weight=args.reference_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
        optimizer.step()
        if step % args.log_every == 0:
            record(dict(event="train", step=step, positions=step * args.batch,
                        seconds=round(time.monotonic() - start_time, 2), loss=float(loss.detach()),
                        outcome=float(outcome.detach()), grad_norm=float(grad_norm),
                        **{name: float(value.detach()) for name, value in extra.items()}))
        if step % args.eval_every == 0 or step == args.steps:
            record(dict(event="validation", step=step, split=split,
                        **evaluate(model, device, validation, reference, jqe_batches, args)))
            distill.atomic_save(dict(model=model.state_dict(), model_config=asdict(model.config), step=step,
                                     algorithm="selfplay"),
                                args.out / f"step-{step:07d}.pt")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--selfplay", type=Path, nargs="+", help="self-play roots to split by worker")
    source.add_argument("--cohort", type=Path, help="fixed input generated by --prepare-cohort")
    parser.add_argument("--prepare-cohort", type=Path, help="write fixed split, manifests and training draw calibration")
    parser.add_argument("--jqe", type=Path, nargs="+", default=[], help="jqe training roots")
    parser.add_argument("--jqe-val", type=Path,
                        help="distill validation-shards.json or a flat directory of held-out shards")
    parser.add_argument("--out", type=Path, help="fresh output directory for this candidate")
    parser.add_argument("--init", type=Path)
    parser.add_argument("--eval-checkpoint", type=Path, help="score a selected checkpoint on untouched test workers")
    parser.add_argument("--compare-checkpoint", type=Path, help="paired test comparison against another checkpoint")
    parser.add_argument("--value-target", choices=("mix", "n-step", "lambda"), default="mix")
    parser.add_argument("--full-only", action="store_true", help="use full-search roots for TD bootstraps")
    parser.add_argument("--draw-aware", action="store_true")
    parser.add_argument("--compile", action="store_true", help="compile the training forward pass")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min-checkpoint-step", type=int, help="exclude shards touched by any earlier actor weights")
    defaults = dict(steps=6500, batch=384, eval_batch=256, eval_every=1300, log_every=100, loader_workers=2,
                    shards_per_group=8, warmup_steps=500, val_positions=32768, jqe_val_shards=24, bootstrap=2000,
                    n_step=8, train_shards_per_worker=64, val_shards_per_worker=4, calibration_shards_per_worker=4,
                    seed=1, lr=3e-5, weight_decay=0.05, grad_norm=1.0, label_smoothing=0.0, jqe_fraction=0.35,
                    score_weight=0.7, result_weight=0.75, outcome_weight=1.0, shaped_weight=0.25,
                    selfplay_value_weight=1.0, jqe_value_weight=1.0, trace_lambda=0.8, reference_weight=0.0,
                    holdout_fraction=0.15, test_fraction=0.15)
    for name, default in defaults.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    args = parser.parse_args(argv)
    if args.cohort and args.prepare_cohort:
        parser.error("--prepare-cohort requires --selfplay")
    if args.eval_checkpoint and not args.cohort:
        parser.error("--eval-checkpoint requires --cohort for a fixed test split")
    if not args.prepare_cohort and (not args.out or not args.init):
        parser.error("training or evaluation needs --out and --init")
    if args.compare_checkpoint and not args.eval_checkpoint:
        parser.error("--compare-checkpoint requires --eval-checkpoint")
    positive = (args.batch, args.eval_batch, args.eval_every, args.log_every, args.shards_per_group, args.n_step,
                args.warmup_steps, args.val_positions, args.calibration_shards_per_worker, args.jqe_val_shards)
    nonnegative = (args.steps, args.loader_workers, args.bootstrap, args.train_shards_per_worker,
                   args.val_shards_per_worker, args.selfplay_value_weight, args.jqe_value_weight,
                   args.reference_weight, args.seed)
    if min(positive) < 1 or min(nonnegative) < 0:
        parser.error("batch sizes, intervals and shard group sizes must be positive")
    fractions = (args.result_weight, args.label_smoothing, args.score_weight, args.trace_lambda, args.jqe_fraction)
    if not all(0 <= number <= 1 for number in fractions) or not 0 < args.holdout_fraction + args.test_fraction < 1:
        parser.error("invalid mixing, trace or holdout fraction")
    if min(args.holdout_fraction, args.test_fraction) <= 0 or round(args.batch * (1 - args.jqe_fraction)) < 1:
        parser.error("each holdout fraction and the self-play batch must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
