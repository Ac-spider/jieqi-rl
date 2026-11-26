"""Launch independent Jieqi rollout actors on one Inspire GPU Job."""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time

if __package__:
    from .inspire_jieqi_train import GPU_COUNTS, ROOT, log_event, prepare_referee
else:
    from inspire_jieqi_train import GPU_COUNTS, ROOT, log_event, prepare_referee


FIRST_ACTOR_SHARD = 10_000
EXTRA_COHORT_NAMESPACE = 2**32
MAX_COHORTS_PER_VERSION = 4


def cohort_shard_id(base_id: int, ordinal: int) -> int:
    """Keep the old first shard ID and place additional cohorts in a disjoint range."""
    return base_id if ordinal == 0 else EXTRA_COHORT_NAMESPACE + base_id * MAX_COHORTS_PER_VERSION + ordinal


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--target-iteration", required=True, type=int)
    parser.add_argument("--first-shard-id", required=True, type=int,
                        help="first dedicated shard ID (one consecutive ID per visible GPU)")
    parser.add_argument("--gpus-per-node", required=True, choices=GPU_COUNTS, type=int)
    parser.add_argument("--shard-dir", type=Path, help="defaults to RUN_DIR/actor-shards")
    parser.add_argument("--referee-root", type=Path, help="staged checkout at the pinned jqe revision")
    parser.add_argument("--native-library", type=Path, help="staged referee .so, or build once per node")
    parser.add_argument("--games-per-gpu", default=16, type=int)
    parser.add_argument("--cohorts-per-version", type=int, choices=range(1, MAX_COHORTS_PER_VERSION + 1), default=1,
                        help="complete and publish up to this many independent cohorts per learner checkpoint")
    parser.add_argument("--inference-batch", default=64, type=int)
    parser.add_argument("--poll-seconds", default=8.0, type=float)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="print the actor command without launching it")
    parser.add_argument("--worker-index", type=int, help=argparse.SUPPRESS)
    return parser


def parse_args(argv: list[str]):
    parser = build_parser()
    start = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:start])
    args.train_flags = argv[start + 1:]
    if not args.run_dir.is_absolute() or not args.run_dir.is_dir():
        parser.error("--run-dir must be an existing absolute shared directory")
    if args.shard_dir is not None and not args.shard_dir.is_absolute():
        parser.error("--shard-dir must be an absolute shared path")
    args.shard_dir = args.shard_dir or args.run_dir / "actor-shards"
    if not FIRST_ACTOR_SHARD <= args.first_shard_id <= EXTRA_COHORT_NAMESPACE - args.gpus_per_node:
        parser.error(f"actor base shard IDs must lie in [{FIRST_ACTOR_SHARD}, {EXTRA_COHORT_NAMESPACE})")
    if min(args.target_iteration, args.games_per_gpu, args.inference_batch) < 1:
        parser.error("target iteration, games per GPU, and inference batch must be positive")
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("--poll-seconds must be finite and positive")
    if args.worker_index is not None and not 0 <= args.worker_index < args.gpus_per_node:
        parser.error("--worker-index is outside the allocated GPU range")
    return args


def training_flags(args) -> list[str]:
    """Use train's canonical validation for every setting that affects collection."""
    defaults = [
        "--seed", "20261125", "--az-root-selection", "gumbel", "--az-simulations", "16",
        "--az-gumbel-candidates", "4", "--az-gumbel-scale", "1.0", "--az-gumbel-c-scale", "0.25",
        "--search-start", "1", "--search-fraction", "0.05", "--recent-fraction", "0.3",
        "--older-fraction", "0.1", "--prioritized", "--opponent-cache-size", "2",
    ]
    required = [
        "--algorithm", "alphazero", "--out", str(args.run_dir), "--resume", "--device", "cuda",
        "--iterations", str(args.target_iteration), "--games-per-rank", str(args.games_per_gpu),
        "--active-games-per-rank", str(args.games_per_gpu), "--inference-batch", str(args.inference_batch),
    ]
    if args.bf16:
        required.append("--bf16")
    return defaults + args.train_flags + required


def worker_command(argv: list[str], index: int) -> list[str]:
    start = argv.index("--") if "--" in argv else len(argv)
    return [
        sys.executable, "-m", "scripts.inspire_jieqi_actor",
        *argv[:start], "--worker-index", str(index), *argv[start:],
    ]


def read_checkpoint(path: Path, seed: int):
    import torch

    # torch.load reads ZIP metadata and maps storage with separate opens. Pin the
    # same inode across both operations while the learner can replace last.pt.
    with path.open("rb") as source:
        pinned = Path(f"/proc/self/fd/{source.fileno()}")
        state = torch.load(pinned, map_location="cpu", weights_only=True, mmap=True)
    required = {"iteration", "seed", "league", "model", "model_config"}
    if not isinstance(state, dict) or not required <= state.keys():
        raise ValueError(f"Invalid Jieqi training checkpoint: {path}")
    iteration = state["iteration"]
    if type(iteration) is not int or iteration < 0 or state["seed"] != seed or not isinstance(state["league"], list):
        raise ValueError(f"Invalid iteration, league, or unmatched seed in {path}")
    if state.get("algorithm", "ppo") not in ("ppo", "alphazero"):
        raise ValueError(f"Unsupported policy algorithm in {path}")
    return state


def check_generation(state, rollout, first_policy: bool) -> None:
    saved_algorithm = state.get("algorithm", "ppo")
    if saved_algorithm != rollout.algorithm:
        if first_policy and saved_algorithm == "ppo" and rollout.warm_start_ppo:
            return
        raise ValueError(f"Checkpoint algorithm {saved_algorithm!r} does not match {rollout.algorithm!r}")
    saved_root = state.get("az_root_selection", "puct")
    if saved_root != rollout.az_root_selection:
        if first_policy and saved_root == "puct" and rollout.az_root_selection == "gumbel":
            return
        raise ValueError(f"Checkpoint root {saved_root!r} does not match {rollout.az_root_selection!r}")


def actor_loop(args, rollout, *, checkpoint_reader, ready, collect_one, publish, sleep=time.sleep):
    """Collect independent cohorts under one immutable policy and publish each on completion."""
    checkpoint = args.run_dir / "last.pt"
    base_id = args.first_shard_id + args.worker_index
    jitter = random.Random(base_id)
    acted = -1
    while True:
        state = checkpoint_reader(checkpoint, rollout.seed)
        version = state["iteration"]
        if version < acted:
            raise RuntimeError(f"Active checkpoint rolled back from {acted} to {version}")
        if version >= args.target_iteration:
            log_event("inspire_jieqi_actor_complete", shard_id=base_id, iteration=version)
            return
        iteration = version + 1
        if version != acted:
            check_generation(state, rollout, first_policy=acted < 0)
            acted = version
            committed_ids = set(ready(args.shard_dir, iteration))
            attempted = False
            for ordinal in range(args.cohorts_per_version):
                shard_id = cohort_shard_id(base_id, ordinal)
                if shard_id in committed_ids:
                    continue
                if ordinal:
                    current = checkpoint_reader(checkpoint, rollout.seed)["iteration"]
                    if current < version:
                        raise RuntimeError(f"Active checkpoint rolled back from {version} to {current}")
                    if current != version:
                        attempted = True
                        break
                attempted = True
                started = time.monotonic()
                samples, scores, stats = collect_one(state, rollout, shard_id, iteration)
                # The learner can finish using other workers before this cohort completes.
                current = checkpoint_reader(checkpoint, rollout.seed)["iteration"]
                if current < version:
                    raise RuntimeError(f"Active checkpoint rolled back from {version} to {current}")
                committed = version == current and publish(args.shard_dir, iteration, shard_id, samples, scores, stats)
                log_event("inspire_jieqi_actor_cohort", shard_id=shard_id, iteration=iteration,
                          actor_base_shard_id=base_id, cohort_ordinal=ordinal,
                          checkpoint_iteration=version, samples=len(samples), games=args.games_per_gpu,
                          published=committed, stale=version != current, seconds=time.monotonic() - started)
                del samples, scores, stats
                if current != version:
                    break
            if attempted:
                del state
                continue
        del state
        sleep(args.poll_seconds * jitter.uniform(0.8, 1.2))


def run_actor(args) -> None:
    import torch

    from jieqi_rl.actor_shards import publish_shard, ready_shards
    from jieqi_rl.league import Snapshot
    from jieqi_rl.model import ModelConfig, PolicyValueNet, load_policy_state
    from jieqi_rl.reward import RewardConfig
    from jieqi_rl.train import STATS, OpponentCache, Runtime, collect, parse_training_args

    rollout = parse_training_args(training_flags(args))
    device = torch.device("cuda", args.worker_index)
    torch.cuda.set_device(device)
    if args.bf16 and torch.cuda.get_device_capability(device)[0] < 8:
        raise RuntimeError(f"Device {args.worker_index} lacks native BF16")
    torch.set_num_threads(1)
    runtime = Runtime(device, args.first_shard_id + args.worker_index, 1, args.bf16)
    model = None
    cache = None
    loaded_version = None

    def collect_one(state, rollout, shard_id, iteration):
        nonlocal model, cache, loaded_version
        if loaded_version != state["iteration"]:
            config = ModelConfig(**state["model_config"])
            if rollout.critic_aux and not config.critic_aux:
                config = replace(config, critic_aux=True)
            if config.critic_aux and not rollout.critic_aux:
                raise ValueError("A critic auxiliary checkpoint requires --critic-aux on actors")
            if rollout.az_q_width and not config.action_q_width:
                config = replace(config, action_q_width=rollout.az_q_width)
            if model is None:
                torch.manual_seed(rollout.seed)
                model = PolicyValueNet(config)
                load_policy_state(model, state["model"])
                model.requires_grad_(False).to(device).eval()
                cache = OpponentCache(rollout.opponent_cache_size, config, args.run_dir, runtime,
                                      rollout.inference_batch)
            else:
                if config != model.config:
                    raise ValueError("Model configuration changed during an active actor Job")
                if not load_policy_state(model, state["model"]):
                    raise ValueError("A newer learner checkpoint is missing its rules-outcome head")
            loaded_version = state["iteration"]
        pool = [Snapshot(**record) for record in state["league"]]
        torch.manual_seed(random.Random(f"torch/{rollout.seed}/{iteration}/{shard_id}").getrandbits(63))
        samples, scores, stats = collect(
            model, model.config, pool, args.run_dir, rollout, replace(runtime, rank=shard_id), iteration,
            RewardConfig(), opponent_cache=cache,
        )
        red, draw, black = (stats[STATS.index(name)] for name in ("red_wins", "draws", "black_wins"))
        if red + draw + black != args.games_per_gpu:
            raise RuntimeError("Actor did not complete exactly the requested cohort")
        return samples, scores, stats

    actor_loop(args, rollout, checkpoint_reader=read_checkpoint, ready=ready_shards,
               collect_one=collect_one, publish=publish_shard)


def supervise(commands: list[list[str]], env: dict[str, str]) -> None:
    workers = []
    original_term = signal.getsignal(signal.SIGTERM)

    def interrupted(*_):
        raise SystemExit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for command in commands:
            workers.append(subprocess.Popen(command, cwd=ROOT, env=env))
        while True:
            statuses = [process.poll() for process in workers]
            for index, status in enumerate(statuses):
                if status:
                    raise RuntimeError(f"Actor worker {index} exited with status {status}")
            if all(status is not None for status in statuses):
                return
            time.sleep(0.5)
    finally:
        signal.signal(signal.SIGTERM, original_term)
        for process in workers:
            if process.poll() is None:
                process.terminate()
        deadline = time.monotonic() + 5
        for process in workers:
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.dry_run:
        log_event("inspire_jieqi_actor_plan", gpus=args.gpus_per_node, first_shard_id=args.first_shard_id,
                  target_iteration=args.target_iteration, shard_dir=str(args.shard_dir),
                  cohorts_per_version=args.cohorts_per_version,
                  rollout_flags=training_flags(args))
        return 0
    if args.worker_index is not None:
        run_actor(args)
        return 0

    import torch

    if torch.cuda.device_count() != args.gpus_per_node:
        raise RuntimeError(f"Expected exactly {args.gpus_per_node} visible CUDA GPUs")
    with tempfile.TemporaryDirectory(prefix="jieqi-inspire-actor-") as directory:
        env = prepare_referee(args, Path(directory), os.environ)
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        commands = [worker_command(argv, index) for index in range(args.gpus_per_node)]
        log_event("inspire_jieqi_actor_launch", gpus=args.gpus_per_node, first_shard_id=args.first_shard_id,
                  target_iteration=args.target_iteration, shard_dir=str(args.shard_dir),
                  cohorts_per_version=args.cohorts_per_version)
        supervise(commands, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
