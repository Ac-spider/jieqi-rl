"""Resume a staged Jieqi run from one Inspire GPU Job launcher per node."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict, dataclass
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if __package__:
    from .bootstrap_referee import REVISION
else:
    from bootstrap_referee import REVISION


ROOT = Path(__file__).resolve().parents[1]
FULL_NODE_GPUS = 8
GPU_COUNTS = (1, 2, 4, FULL_NODE_GPUS)
# The same aliases used by the established Inspire GPU Job launcher.
TOPOLOGY_ALIASES = {
    "nodes": ("NNODES", "NUM_NODES", "NODE_COUNT", "PET_NNODES"),
    "rank": ("NODE_RANK", "GROUP_RANK", "PET_NODE_RANK", "RANK"),
    "address": ("MASTER_ADDR", "MASTER_HOST", "PET_MASTER_ADDR"),
    "port": ("MASTER_PORT", "PET_MASTER_PORT"),
}


@dataclass(frozen=True)
class Topology:
    nodes: int
    gpus_per_node: int
    node_rank: int
    master_addr: str | None
    master_port: int | None

    @property
    def world_size(self) -> int:
        return self.nodes * self.gpus_per_node

    def torchrun_args(self) -> list[str]:
        common = ["--nnodes", str(self.nodes), "--nproc-per-node", str(self.gpus_per_node), "--max-restarts", "0"]
        if self.nodes == 1:
            return common + ["--standalone"]
        return common + [
            "--rdzv-backend", "static", "--node-rank", str(self.node_rank),
            "--master-addr", str(self.master_addr), "--master-port", str(self.master_port),
        ]


def _decimal(value: str, label: str) -> int:
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"{label} must be a decimal integer, got {value!r}")
    return int(value)


def resolve_topology(env: Mapping[str, str], nodes: int, gpus_per_node: int) -> Topology:
    def find(field, parse=str):
        found = {name: parse(env[name]) for name in TOPOLOGY_ALIASES[field] if env.get(name)}
        if len(set(found.values())) > 1:
            raise ValueError(f"Conflicting node {field} variables: {found}")
        return next(iter(found.values()), None)

    if nodes < 1 or gpus_per_node not in GPU_COUNTS:
        raise ValueError("Specify a positive node count and 1, 2, 4 or 8 GPUs per node")
    if nodes > 1 and gpus_per_node != FULL_NODE_GPUS:
        raise ValueError("Inspire multi-node GPU Jobs require full eight-GPU nodes")
    if env.get("LOCAL_RANK") or env.get("TORCHELASTIC_RUN_ID"):
        raise ValueError("Run this launcher once per node, outside an existing torchrun worker")
    reported = find("nodes", lambda value: _decimal(value, "node count"))
    if reported is not None and reported != nodes:
        raise ValueError(f"Requested {nodes} nodes but the environment reports {reported}")
    if env.get("WORLD_SIZE") and _decimal(env["WORLD_SIZE"], "WORLD_SIZE") not in {nodes, nodes * gpus_per_node}:
        raise ValueError("WORLD_SIZE is inconsistent with the requested topology")
    rank = find("rank", lambda value: _decimal(value, "node rank"))
    address = find("address")
    port = find("port", lambda value: _decimal(value, "master port"))
    if nodes > 1 and (rank is None or address is None or port is None):
        raise ValueError("Multi-node launch needs NODE_RANK, MASTER_ADDR and MASTER_PORT on every node")
    if rank is not None and rank >= nodes:
        raise ValueError(f"Node rank {rank} is outside 0..{nodes - 1}")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Master port must be in 1..65535")
    if address is not None:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            ip = None
        if ip is None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", address):
            raise ValueError(f"Malformed master address: {address!r}")
        if nodes > 1 and (
            address.lower().rstrip(".") == "localhost"
            or (ip is not None and (ip.is_loopback or ip.is_unspecified))
        ):
            raise ValueError("Multi-node launch requires a master address reachable from every node")
    return Topology(nodes, gpus_per_node, rank or 0, address, port)


def _per_rank(total: int, world_size: int, flag: str) -> int:
    count, remainder = divmod(total, world_size)
    if count < 1 or remainder:
        raise ValueError(f"{flag} must be a positive multiple of world size ({world_size})")
    return count


TRAIN_FLAGS = (
    "algorithm", "az_simulations", "az_opening_plies", "az_c_puct", "az_dirichlet_alpha", "az_dirichlet_fraction",
    "az_temperature", "az_outcome_weight", "az_root_selection", "az_gumbel_candidates", "az_gumbel_scale",
    "az_max_simulations", "az_reanalysis_candidates", "az_reanalysis_simulations", "search_cpu_workers",
    "az_replay_iterations", "lr_warmup_steps", "az_full_search_fraction", "az_fast_simulations",
    "az_fast_candidates", "az_resign_threshold", "az_resign_plies", "az_resign_check_fraction",
    "az_gumbel_c_scale", "inference_batch", "epochs", "lr", "seed", "search_start", "search_fraction",
    "search_targets_per_rank", "search_target_temperature", "search_target_weight",
    "search_candidates", "search_worlds", "search_depth", "recent_fraction", "older_fraction",
    "snapshot_every", "pool_size", "opponent_cache_size", "target_kl", "clip", "entropy", "value_weight", "outcome_weight",
    "gae_lambda", "grad_norm", "draw_reward", "shaping", "draw_margin", "material_iterations",
)


def training_command(args: argparse.Namespace, topology: Topology) -> list[str]:
    games = _per_rank(args.global_games, topology.world_size, "--global-games")
    batch = _per_rank(args.global_batch, topology.world_size, "--global-batch")
    active = args.active_games_per_rank if args.active_games_per_rank is not None else min(64, games)
    if not 1 <= active <= games:
        raise ValueError("--active-games-per-rank must be between one and games per rank")
    command = [
        sys.executable, "-m", "torch.distributed.run", *topology.torchrun_args(),
        "--module", "jieqi_rl.train", "--device", "cuda", "--resume", "--out", str(args.run_dir),
        "--iterations", str(args.target_iteration), "--games-per-rank", str(games), "--batch", str(batch),
        "--active-games-per-rank", str(active),
    ]
    if args.bf16:
        command.append("--bf16")
    if args.prioritized:
        command.append("--prioritized")
    if args.checkpoint_mmap:
        command.append("--checkpoint-mmap")
    if args.warm_start_ppo:
        command.append("--warm-start-ppo")
    if args.use_actor_shards:
        command.append("--use-actor-shards")
    if args.az_upgrade:
        command.append("--az-upgrade")
    if args.critic_aux:
        command.append("--critic-aux")
    for switch in ("az_self_play_values", "az_replay_persist"):
        if getattr(args, switch):
            command.append(f"--{switch.replace('_', '-')}")
    for name in TRAIN_FLAGS:
        value = getattr(args, name)
        if name == "search_targets_per_rank" and value is None:
            value = 16 if args.algorithm == "ppo" else 0
        if value is not None:
            command.extend((f"--{name.replace('_', '-')}", str(value)))
    return command


def inspect_checkpoint(run_dir: Path, *, seed: int) -> int:
    """Read checkpoint metadata on each node without paging in the tensor storage."""
    if not run_dir.is_absolute():
        raise ValueError("--run-dir must be an absolute shared-storage path")
    checkpoint = run_dir / "last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Stage the authoritative checkpoint before launching: {checkpoint}")

    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or not {"iteration", "seed", "model", "optimizer", "model_config", "league"} <= state.keys():
        raise ValueError(f"{checkpoint} is not a resumable Jieqi training checkpoint")
    if type(state["iteration"]) is not int or state["iteration"] < 0:
        raise ValueError(f"Invalid iteration in {checkpoint}")
    if state["seed"] != seed:
        raise ValueError(f"Staged checkpoint requires --seed {state['seed']}, got {seed}")
    if not isinstance(state["league"], list):
        raise ValueError(f"Invalid league in {checkpoint}")
    for snapshot in state["league"]:
        step = snapshot.get("iteration") if isinstance(snapshot, dict) else None
        if type(step) is not int or not 0 <= step <= state["iteration"]:
            raise ValueError(f"Invalid league snapshot in {checkpoint}")
        path = run_dir / f"snapshot-{step:06d}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Stage the checkpoint's active league snapshot: {path}")
    return state["iteration"]


def verify_devices(topology: Topology, bf16: bool) -> None:
    import torch

    count = torch.cuda.device_count()
    if count != topology.gpus_per_node or not torch.cuda.is_available():
        raise RuntimeError(f"Expected {topology.gpus_per_node} visible CUDA GPUs, found {count}")
    if topology.world_size > 1 and not torch.distributed.is_nccl_available():
        raise RuntimeError("The image's PyTorch does not provide NCCL")
    devices = []
    for index in range(count):
        capability = torch.cuda.get_device_capability(index)
        name = torch.cuda.get_device_name(index)
        if bf16 and capability[0] < 8:
            raise RuntimeError(f"CUDA device {index} ({name}) does not provide native BF16")
        devices.append({"index": index, "name": name, "capability": capability})
    log_event("inspire_jieqi_devices", node_rank=topology.node_rank, devices=devices, bf16=bf16)


def prepare_referee(args: argparse.Namespace, temporary: Path, env: Mapping[str, str]) -> dict[str, str]:
    child = dict(env)
    source = Path(args.referee_root or child.get("JIEQI_REFEREE_ROOT", ROOT / ".deps" / "jqe")).resolve()
    library = args.native_library or child.get("JIEQI_NATIVE_LIBRARY")
    destination = Path(library).resolve() if library else temporary / "libjieqi_rules.so"
    if not (source / "jieqi" / "native.py").is_file():
        raise FileNotFoundError(f"Stage the pinned jqe checkout or set --referee-root: {source}")
    previous = child.get("PYTHONPATH")
    child.update(
        JIEQI_REFEREE_ROOT=str(source), JIEQI_NATIVE_LIBRARY=str(destination),
        PYTHONPATH=os.pathsep.join((str(ROOT), previous)) if previous else str(ROOT),
        PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0",
    )
    if library:
        if not destination.is_file():
            raise FileNotFoundError(f"Staged referee library is missing: {destination}")
    else:
        # The upstream bootstrap can fetch if the checkout differs. Require the exact
        # staged revision here so the offline GPU startup only builds from local files.
        git_env = dict(child)
        index = _decimal(git_env.get("GIT_CONFIG_COUNT") or "0", "GIT_CONFIG_COUNT")
        # Shared storage may expose a different UID inside the container. Trust only
        # this staged checkout and only in the Git/bootstrapping subprocesses.
        git_env[f"GIT_CONFIG_KEY_{index}"] = "safe.directory"
        git_env[f"GIT_CONFIG_VALUE_{index}"] = str(source)
        git_env["GIT_CONFIG_COUNT"] = str(index + 1)
        result = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True, env=git_env,
        )
        if result.returncode or result.stdout.strip() != REVISION:
            raise ValueError(f"--referee-root must be a Git checkout at {REVISION} for an offline build")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "bootstrap_referee.py")],
                       cwd=ROOT, env=git_env, check=True)

    subprocess.run(
        [sys.executable, "-c", "from jieqi_rl.game import Game, load_rules; "
         "getattr(load_rules()._lib, 'jrl_game_clone'); game = Game(0); "
         "game.observe(); fork = game.fork(); fork.close(); game.close()"],
        cwd=ROOT, env=child, check=True,
    )
    return child


def log_event(event: str, **details: object) -> None:
    print(json.dumps({"event": event, **details}, sort_keys=True), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="existing absolute shared run directory")
    parser.add_argument("--target-iteration", type=int, required=True, help="absolute final iteration, fixed across retries")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus-per-node", type=int, choices=GPU_COUNTS, required=True)
    parser.add_argument("--global-games", type=int, default=4096, help="aggregate complete games per iteration")
    parser.add_argument("--global-batch", type=int, default=4096, help="nominal aggregate PPO minibatch")
    parser.add_argument("--active-games-per-rank", type=int, help="defaults to min(64, games per rank)")
    parser.add_argument("--referee-root", type=Path, help="staged jqe source, defaults to JIEQI_REFEREE_ROOT or .deps/jqe")
    parser.add_argument("--native-library", type=Path, help="staged referee .so, defaults to a per-node offline build")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prioritized", action="store_true")
    parser.add_argument("--checkpoint-mmap", action="store_true", help="map the resume checkpoint when loading it")
    parser.add_argument("--algorithm", choices=("ppo", "alphazero"), default="ppo")
    parser.add_argument("--use-actor-shards", action="store_true")
    parser.add_argument("--az-upgrade", action="store_true")
    parser.add_argument("--critic-aux", action="store_true")
    parser.add_argument("--az-self-play-values", action="store_true")
    parser.add_argument("--az-replay-persist", action="store_true")
    parser.add_argument("--az-root-selection", choices=("puct", "gumbel"))
    parser.add_argument("--warm-start-ppo", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="inspect the staged checkpoint and print the command only")
    for name, default in dict(inference_batch=64, epochs=1, seed=20261125, search_start=1,
                              search_targets_per_rank=None, search_candidates=4, search_worlds=8,
                              search_depth=1, snapshot_every=None, pool_size=None, opponent_cache_size=None,
                              material_iterations=None, az_simulations=None, az_opening_plies=None,
                              az_gumbel_candidates=None, az_max_simulations=None, az_reanalysis_candidates=None,
                              az_reanalysis_simulations=None, search_cpu_workers=None,
                              az_replay_iterations=None, lr_warmup_steps=None, az_fast_simulations=None,
                              az_fast_candidates=None, az_resign_plies=None).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=default)
    for name, default in dict(lr=5e-6, search_fraction=0.1, search_target_temperature=0.1, search_target_weight=0.05,
                              recent_fraction=None, older_fraction=None, target_kl=None, clip=None, entropy=None,
                              value_weight=None, outcome_weight=None, gae_lambda=None, grad_norm=None,
                              draw_reward=None, shaping=None, draw_margin=None, az_c_puct=None, az_dirichlet_alpha=None,
                              az_dirichlet_fraction=None, az_temperature=None, az_outcome_weight=None,
                              az_gumbel_scale=None, az_gumbel_c_scale=None, az_full_search_fraction=None,
                              az_resign_threshold=None, az_resign_check_fraction=None).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=default)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.target_iteration < 1 or args.inference_batch < 1 or args.epochs < 1:
            raise ValueError("Target iteration, inference batch and epochs must be positive")
        if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.seed < 2**63:
            raise ValueError("Learning rate must be finite and positive, with seed in [0, 2**63)")
        if not args.run_dir.is_absolute() or not args.run_dir.is_dir():
            raise ValueError("--run-dir must be an absolute path to an existing shared run directory")
        topology = resolve_topology(os.environ, args.nodes, args.gpus_per_node)
        command = training_command(args, topology)
        if args.dry_run:
            iteration = inspect_checkpoint(args.run_dir, seed=args.seed)
            log_event("inspire_jieqi_plan", **asdict(topology), world_size=topology.world_size,
                      iteration=iteration, target_iteration=args.target_iteration,
                      complete=iteration >= args.target_iteration, argv=command)
            return

        import fcntl  # Inspire GPU Jobs run on Linux.

        with (args.run_dir / f".inspire-node-{topology.node_rank}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Node rank {topology.node_rank} already owns {args.run_dir}") from exc
            iteration = inspect_checkpoint(args.run_dir, seed=args.seed)
            if iteration >= args.target_iteration:
                log_event("inspire_jieqi_complete", node_rank=topology.node_rank, iteration=iteration,
                          target_iteration=args.target_iteration)
                return
            verify_devices(topology, args.bf16)
            with tempfile.TemporaryDirectory(prefix="jieqi-inspire-") as directory:
                child = prepare_referee(args, Path(directory), os.environ)
                log_event("inspire_jieqi_launch", **asdict(topology), world_size=topology.world_size,
                          iteration=iteration, target_iteration=args.target_iteration, argv=command,
                          native_library=child["JIEQI_NATIVE_LIBRARY"])
                os.set_inheritable(lock.fileno(), True)
                # Inherit the node lock through torchrun, and leave the node-local
                # temporary library available until the Job container is released.
                os.execve(sys.executable, command, child)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
