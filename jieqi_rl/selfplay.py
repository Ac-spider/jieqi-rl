"""Generate complete games with batched native search and a PyTorch checkpoint."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from threading import Event
import time

import numpy as np
import torch

from .fast_search import EncodedBatch, FastEngine, FinishedGame, PlayedPosition, SearchConfig
from .jqe_data import _offsets
from .model import HISTORY_LENGTH, ModelConfig, ModelInput, PolicyValueNet, expected_outcome, load_policy_state

FORMAT = "selfplay-1"
_HISTORY_COLUMNS = np.arange(HISTORY_LENGTH)


@torch.inference_mode()
def encoded_search_predictions(
    model: PolicyValueNet, request: EncodedBatch, device: torch.device | str,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate one native request with the same packed policy and WDL heads as Actor."""
    device = torch.device(device)
    relative = _HISTORY_COLUMNS - (HISTORY_LENGTH - request.history_counts[:, None])
    valid = relative >= 0
    history = request.history[np.arange(len(request))[:, None], relative.clip(min=0)]
    history[~valid] = 0

    def tensor(array: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.from_numpy(array).to(device=device, dtype=dtype)

    batch = ModelInput(
        tensor(request.board, torch.long), tensor(request.global_features), tensor(history, torch.long),
        tensor(valid), tensor(request.black_to_move, torch.bool), tensor(request.legal_actions, torch.long),
    )
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        moves, _, wdl = model(batch, include_outcome=True, packed_policy=True)
    value = expected_outcome(wdl)
    packed = torch.cat((moves.float(), value[:, None]), dim=1).cpu().numpy()
    return packed[:, :-1], packed[:, -1]


@dataclass(frozen=True, slots=True)
class _Checkpoint:
    mtime_ns: int
    step: int | None
    model: PolicyValueNet


def _load_checkpoint(path: Path, device: torch.device, previous: _Checkpoint | None) -> _Checkpoint:
    mtime = path.stat().st_mtime_ns
    if previous is not None and mtime == previous.mtime_ns:
        return previous
    while True:
        state = torch.load(path, map_location="cpu", weights_only=True)
        observed = path.stat().st_mtime_ns
        if observed == mtime:
            break
        mtime = observed
    model = PolicyValueNet(ModelConfig(**state["model_config"]))
    load_policy_state(model, state["model"])
    step = state.get("step", state.get("iteration"))
    return _Checkpoint(mtime, None if step is None else int(step), model.to(device).eval())


@dataclass(slots=True)
class _GameRecord:
    game: FinishedGame
    positions: list[PlayedPosition]


def _collect_games(
    assignments: list[tuple[int, int]],
    capacity: int,
    engine_seed: int,
    config: SearchConfig,
    checkpoint: _Checkpoint,
    device: torch.device,
    stop: Event,
) -> list[tuple[int, _GameRecord]]:
    finished_games: list[tuple[int, _GameRecord]] = []
    waiting = iter(assignments)
    with FastEngine(config, capacity=capacity, seed=engine_seed) as engine:
        pending: dict[int, tuple[int, list[PlayedPosition]]] = {}

        def add_next_game() -> None:
            assignment = next(waiting, None)
            if assignment is not None:
                slot, seed = assignment
                pending[engine.add_game(seed)] = (slot, [])

        for _ in range(capacity):
            add_next_game()
        while pending and not stop.is_set():
            request = engine.request()
            if len(request):
                engine.respond(*encoded_search_predictions(checkpoint.model, request, device))
            positions, games = engine.harvest()
            for position in positions:
                pending[position.game_id][1].append(position)
            for game in games:
                slot, rows = pending.pop(game.game_id)
                finished_games.append((slot, _GameRecord(game, rows)))
                add_next_game()
            if not len(request) and not positions and not games:
                raise RuntimeError("The native self-play engine stopped making progress")
    return finished_games


def _write_shard(path: Path, games: list[_GameRecord], meta: dict) -> int:
    """Write complete games using the compact jqe_data layout plus search targets."""
    rows = [(index, position) for index, record in enumerate(games) for position in record.positions]
    encoded = [position.observation for _, position in rows]
    arrays = dict(
        board=np.stack([row.board for row in encoded]),
        global_features=np.stack([row.global_features for row in encoded]),
        history=np.concatenate([row.history for row in encoded]),
        history_offsets=_offsets([len(row.history) for row in encoded]),
        legal=np.concatenate([row.legal_actions for row in encoded]),
        legal_offsets=_offsets([len(row.legal_actions) for row in encoded]),
        black_to_move=np.array([row.black_to_move for row in encoded], dtype=np.bool_),
        ply=np.array([position.ply for _, position in rows], dtype=np.int16),
        result=np.array([
            games[index].game.outcome * (-1 if position.observation.black_to_move else 1)
            for index, position in rows
        ], dtype=np.int8),
        game=np.array([index for index, _ in rows], dtype=np.int32),
        game_seed=np.array([record.game.seed for record in games], dtype=np.uint64),
        game_actions=np.concatenate([record.game.actions for record in games], dtype=np.int16),
        game_action_offsets=_offsets([len(record.game.actions) for record in games]),
        game_outcome=np.array([record.game.outcome for record in games], dtype=np.int8),
        game_capped=np.array([record.game.capped for record in games], dtype=np.bool_),
        policy=np.concatenate([position.policy for _, position in rows], dtype=np.float16),
        full=np.array([position.full for _, position in rows], dtype=np.bool_),
        root_value=np.array([position.root_value for _, position in rows], dtype=np.float16),
        selected=np.array([position.selected_action for _, position in rows], dtype=np.int16),
        meta=np.array(json.dumps(dict(meta, format=FORMAT, history_length=HISTORY_LENGTH), sort_keys=True)),
    )
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)
    return len(rows)


def _run_worker(args: argparse.Namespace, config: SearchConfig) -> None:
    device = torch.device(args.device)
    if device.type == "cpu":
        # One engine per worker thread already provides CPU parallelism.
        torch.set_num_threads(1)
    path = args.run / "last.pt"
    directory = args.out / f"worker-{args.worker:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    completed = (int(path.stem[6:]) for path in directory.glob("shard-*.npz") if path.stem[6:].isdigit())
    shard = max(completed, default=-1) + 1
    stop_at = None if args.shards is None else shard + args.shards
    checkpoint = None
    stop = Event()
    with ThreadPoolExecutor(max_workers=args.threads, thread_name_prefix="selfplay") as pool:
        try:
            while stop_at is None or shard < stop_at:
                # Freeze one checkpoint for the games in this shard. Reload at the
                # next complete harvest, when no in-flight root has partial predictions.
                checkpoint = _load_checkpoint(path, device, checkpoint)
                started = time.monotonic()
                deals, search = np.random.SeedSequence([args.seed, args.worker, shard]).spawn(2)
                assignments = list(enumerate(map(int, deals.generate_state(args.games_per_shard, dtype=np.uint64))))
                thread_seeds = search.generate_state(args.threads, dtype=np.uint64)
                futures = []
                for lane in range(min(args.threads, len(assignments))):
                    assigned = assignments[lane::args.threads]
                    futures.append(pool.submit(
                        _collect_games, assigned, min(len(assigned), args.games_per_engine),
                        int(thread_seeds[lane]), config, checkpoint, device, stop,
                    ))
                records = {}
                for future in as_completed(futures):
                    records.update(future.result())
                games = [records[index] for index, _ in assignments]
                meta = dict(asdict(config), checkpoint_step=checkpoint.step, checkpoint_mtime_ns=checkpoint.mtime_ns,
                            worker=args.worker, shard=shard, seed=args.seed, threads=args.threads,
                            games_per_engine=args.games_per_engine, games_per_shard=args.games_per_shard,
                            device=str(device))
                positions = _write_shard(directory / f"shard-{shard:06d}.npz", games, meta)
                simulations = sum(position.simulations for game in games for position in game.positions)
                seconds = time.monotonic() - started
                outcomes = [record.game.outcome for record in games]
                print(json.dumps(dict(
                    event="shard", worker=args.worker, shard=shard, checkpoint_step=checkpoint.step,
                    games=len(games), positions=positions, simulations=simulations, seconds=round(seconds, 3),
                    positions_per_second=round(positions / seconds, 1),
                    simulations_per_second=round(simulations / seconds, 1),
                    red=outcomes.count(1), black=outcomes.count(-1), draws=outcomes.count(0),
                    capped=sum(record.game.capped for record in games),
                )), flush=True)
                shard += 1
        finally:
            stop.set()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = SearchConfig()
    parser.add_argument("--run", type=Path, required=True, help="directory containing last.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--games-per-engine", type=int, default=32)
    parser.add_argument("--simulations", type=int, default=defaults.simulations)
    parser.add_argument("--candidates", type=int, default=defaults.candidates)
    parser.add_argument("--fast-simulations", type=int, default=defaults.fast_simulations)
    parser.add_argument("--fast-candidates", type=int, default=defaults.fast_candidates)
    parser.add_argument("--full-fraction", type=float, default=defaults.full_fraction)
    parser.add_argument("--opening-plies", type=int, default=defaults.opening_plies)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--max-plies", type=int, default=defaults.max_plies)
    parser.add_argument("--games-per-shard", type=int, default=64)
    parser.add_argument("--shards", type=int, help="number of new shards to write; omit to run continuously")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--c-visit", type=float, default=defaults.c_visit)
    parser.add_argument("--c-scale", type=float, default=defaults.c_scale)
    parser.add_argument("--gumbel-scale", type=float, default=defaults.gumbel_scale)
    parser.add_argument("--c-puct", type=float, default=defaults.c_puct)
    parser.add_argument("--max-simulations", type=int, default=defaults.max_simulations)
    parser.add_argument("--adaptive-margin", type=float, default=defaults.adaptive_margin)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="maximum inference request rows")
    parser.add_argument("--tactical", action="store_true", default=defaults.tactical,
                        help="look for rule-proven terminal outcomes at the root")
    args = parser.parse_args(argv)
    if min(args.threads, args.games_per_engine, args.games_per_shard) < 1:
        parser.error("threads, games per engine and games per shard must be positive")
    if min(args.worker, args.seed) < 0 or (args.shards is not None and args.shards < 1):
        parser.error("worker and seed must be nonnegative and shards must be positive")
    if not 1 <= args.max_plies <= np.iinfo(np.int16).max:
        parser.error("max plies must be in [1, 32767]")
    config = SearchConfig(**{name: getattr(args, name) for name in asdict(defaults)})
    try:
        _run_worker(args, config)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
