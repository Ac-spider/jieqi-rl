"""Distillation data from jqe.

jqe plays both colours through our own referee. Each colour has its own engine process and receives only
its own observation, as in a refereed match. Every searched position is stored as our encoded observation
together with jqe's move, its search score and depth, and the game's result, all from the mover's side.
Each game also keeps its deal seed and every move, so its positions can be replayed and encoded again if
the encoder changes. The first moves of a game are uniformly random for variety and carry no labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .evaluation import parse_bestmove, position_command
from .game import EVENT_BYTES, Game
from .model import HISTORY_LENGTH, EncodedObservation, encode_observation

FORMAT = 1
MATE = 32000
NO_SCORE = 2  # bound code of a search that completed no iteration: 0 exact, 1 lower, -1 upper otherwise
_INFO = re.compile(r"^info depth (\d+)\b.*?\bscore (cp|mate) (-?\d+)( lowerbound| upperbound)?")
_BOUNDS = {None: 0, " lowerbound": 1, " upperbound": -1}


def parse_info(line: str) -> tuple[int, int, int] | None:
    """Depth, score in jqe's internal units, and bound (0 exact, 1 lower, -1 upper) of one info line."""
    match = _INFO.match(line)
    if match is None:
        return None
    depth, kind, value, bound = int(match[1]), match[2], int(match[3]), _BOUNDS[match[4]]
    if kind == "mate":
        # Inverts jqe's score_str: mate n > 0 wins in 2n - 1 plies, mate -n loses in 2n plies.
        value = MATE - (2 * value - 1) if value > 0 else -MATE - 2 * value
    return depth, value, bound


@dataclass(frozen=True, slots=True)
class SearchLabel:
    action: int
    score: int
    bound: int
    depth: int


class Jqe:
    """One jqe process playing one colour on one thread, searched to a node budget."""

    def __init__(self, command: Sequence[str], net: str, hash_mb: int):
        self.process = subprocess.Popen(
            list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        try:
            self._send("uci")
            self._until("uciok")
            for name, value in (("EvalFile", net), ("Threads", 1), ("Hash", hash_mb)):
                self._send(f"setoption name {name} value {value}")
            self._send("isready")
            lines = self._until("readyok")
            if not any(line.startswith("info string EvalFile loaded") for line in lines):
                raise RuntimeError(f"jqe did not load {net}: {lines[-3:]}")
        except BaseException:
            self.close()
            raise

    def _send(self, command: str) -> None:
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _until(self, token: str) -> list[str]:
        lines = []
        while line := self.process.stdout.readline():
            line = line.strip()
            lines.append(line)
            if line == token or line.startswith(token + " "):
                return lines
            if line.startswith("info string bad"):
                raise RuntimeError(f"jqe rejected a command: {line}")
        raise RuntimeError(f"jqe exited before {token}: {lines[-3:]}")

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        self._until("readyok")

    def search(self, observation, nodes: int) -> SearchLabel:
        self._send(position_command(observation, False))
        self._send(f"go nodes {nodes}")
        lines = self._until("bestmove")
        infos = [info for info in map(parse_info, lines) if info is not None]
        if not infos:
            # The node budget ran out inside the first iteration, so jqe has a move but no score.
            return SearchLabel(parse_bestmove(lines[-1]), 0, NO_SCORE, 0)
        # The last completed iteration, unless the search ended on a fail high or low.
        depth, score, bound = next((info for info in reversed(infos) if info[2] == 0), infos[-1])
        return SearchLabel(parse_bestmove(lines[-1]), score, bound, depth)

    def close(self) -> None:
        try:
            self._send("quit")
        except (OSError, ValueError):
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


@dataclass
class GameRecord:
    seed: int
    opening: int
    actions: list[int] = field(default_factory=list)
    outcome: int = 0  # Red's result; 0 when the ply cap ended the game
    capped: bool = False
    positions: list[tuple[EncodedObservation, SearchLabel, int]] = field(default_factory=list)


def play_game(seed: int, engines: Sequence, *, nodes: int, opening: int, max_plies: int) -> GameRecord:
    record = GameRecord(seed, opening)
    for engine in engines:
        engine.new_game()
    rng = random.Random(seed)
    with Game(seed) as game:
        while game.outcome is None and len(record.actions) < max_plies:
            observation = game.observe()
            if len(record.actions) < opening:
                action = rng.choice(observation.legal_actions)
            else:
                label = engines[game.turn].search(observation, nodes)
                if label.action not in observation.legal_actions:
                    raise RuntimeError(f"jqe chose an illegal move {label.action} at ply {len(record.actions)}")
                action = label.action
                record.positions.append((encode_observation(observation), label, len(record.actions)))
            game.step(action)
            record.actions.append(action)
        record.capped = game.outcome is None
        record.outcome = game.outcome or 0
    return record


def _offsets(lengths: list[int]) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(lengths, dtype=np.int64))).astype(np.int64)


def write_shard(path: Path, games: Sequence[GameRecord], meta: dict) -> int:
    rows = [(index, *position) for index, game in enumerate(games) for position in game.positions]
    encoded = [row[1] for row in rows]
    labels = [row[2] for row in rows]
    arrays = dict(
        board=np.stack([row.board for row in encoded]).astype(np.uint8),
        global_features=np.stack([row.global_features for row in encoded]).astype(np.float32),
        history=np.concatenate([row.history.reshape(-1, EVENT_BYTES) for row in encoded]).astype(np.uint8),
        history_offsets=_offsets([len(row.history) for row in encoded]),
        legal=np.concatenate([row.legal_actions for row in encoded]).astype(np.int16),
        legal_offsets=_offsets([len(row.legal_actions) for row in encoded]),
        black_to_move=np.array([row.black_to_move for row in encoded], dtype=np.bool_),
        move=np.array([label.action for label in labels], dtype=np.int16),
        score=np.array([label.score for label in labels], dtype=np.int16),
        bound=np.array([label.bound for label in labels], dtype=np.int8),
        depth=np.array([min(label.depth, 255) for label in labels], dtype=np.uint8),
        ply=np.array([row[3] for row in rows], dtype=np.int16),
        # The mover's result: Red's result for Red to move, negated for Black.
        result=np.array([games[row[0]].outcome * (-1 if row[1].black_to_move else 1) for row in rows],
                        dtype=np.int8),
        game=np.array([row[0] for row in rows], dtype=np.int32),
        game_seed=np.array([game.seed for game in games], dtype=np.uint64),
        game_opening=np.array([game.opening for game in games], dtype=np.int16),
        game_outcome=np.array([game.outcome for game in games], dtype=np.int8),
        game_capped=np.array([game.capped for game in games], dtype=np.bool_),
        game_actions=np.array([action for game in games for action in game.actions], dtype=np.int16),
        game_action_offsets=_offsets([len(game.actions) for game in games]),
        meta=np.array(json.dumps(dict(meta, format=FORMAT, history_length=HISTORY_LENGTH), sort_keys=True)),
    )
    temporary = path.with_name(path.name + ".partial")
    with open(temporary, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)
    return len(rows)


def load_shard(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    meta = json.loads(str(arrays.pop("meta")))
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: unsupported jqe data format {meta.get('format')}")
    return arrays, meta


def observation_at(arrays: dict[str, np.ndarray], index: int) -> EncodedObservation:
    first, last = arrays["history_offsets"][index:index + 2]
    start, stop = arrays["legal_offsets"][index:index + 2]
    return EncodedObservation(
        arrays["board"][index], arrays["global_features"][index], arrays["history"][first:last],
        bool(arrays["black_to_move"][index]), arrays["legal"][start:stop],
    )


@dataclass(frozen=True)
class Settings:
    out: str
    binary: str
    net: str
    nodes: int = 50_000
    games_per_shard: int = 64
    shards: int | None = None  # per worker; None runs until stopped
    random_plies: int = 8
    max_plies: int = 600
    hash_mb: int = 32
    seed: int = 0
    identity: dict = field(default_factory=dict)


def game_seed(base: int, worker: int, shard: int, game: int) -> int:
    text = f"jqe-data/{base}/{worker}/{shard}/{game}".encode()
    return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "little")


def run_worker(worker: int, settings: Settings, engine_factory: Callable[[], object] | None = None) -> None:
    directory = Path(settings.out) / f"worker-{worker:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    done = [int(path.stem.split("-")[1]) for path in directory.glob("shard-*.npz")]
    shard = max(done, default=-1) + 1  # resume after the last complete shard
    if engine_factory is None:
        def engine_factory():
            return Jqe([settings.binary], settings.net, settings.hash_mb)
    engines = [engine_factory() for _ in range(2)]
    try:
        while settings.shards is None or shard < settings.shards:
            started = time.monotonic()
            rng = random.Random(f"jqe-data/opening/{settings.seed}/{worker}/{shard}")
            games = [play_game(game_seed(settings.seed, worker, shard, index), engines, nodes=settings.nodes,
                               opening=rng.randint(0, settings.random_plies), max_plies=settings.max_plies)
                     for index in range(settings.games_per_shard)]
            meta = dict(settings.identity, nodes=settings.nodes, random_plies=settings.random_plies,
                        max_plies=settings.max_plies, seed=settings.seed, worker=worker, shard=shard)
            positions = write_shard(directory / f"shard-{shard:06d}.npz", games, meta)
            seconds = time.monotonic() - started
            outcomes = [game.outcome for game in games]
            print(json.dumps(dict(
                event="shard", worker=worker, shard=shard, games=len(games), positions=positions,
                seconds=round(seconds, 1), positions_per_second=round(positions / seconds, 1),
                red=outcomes.count(1), black=outcomes.count(-1), draws=outcomes.count(0),
                capped=sum(game.capped for game in games),
                mean_plies=round(sum(len(game.actions) for game in games) / len(games), 1),
            )), flush=True)
            shard += 1
    finally:
        for engine in engines:
            engine.close()


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate distillation data with jqe playing both colours.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--binary", required=True, help="the jqe executable")
    parser.add_argument("--net", required=True, help="the JQN1 network jqe searches with")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--first-worker", type=int, default=0, help="first worker ID, so hosts can share one output")
    parser.add_argument("--nodes", type=int, default=Settings.nodes)
    parser.add_argument("--games-per-shard", type=int, default=Settings.games_per_shard)
    parser.add_argument("--shards", type=int, default=None, help="shards per worker; omit to run until stopped")
    parser.add_argument("--random-plies", type=int, default=Settings.random_plies)
    parser.add_argument("--max-plies", type=int, default=Settings.max_plies)
    parser.add_argument("--hash", type=int, default=Settings.hash_mb, help="hash MB per engine process")
    parser.add_argument("--seed", type=int, default=Settings.seed)
    args = parser.parse_args(argv)
    if min(args.workers, args.nodes, args.games_per_shard, args.max_plies, args.hash) < 1:
        parser.error("workers, nodes, games per shard, max plies and hash must be positive")
    if min(args.first_worker, args.random_plies, args.seed) < 0 or (args.shards is not None and args.shards < 1):
        parser.error("first worker, random plies and seed must be nonnegative and shards positive")
    identity = dict(binary_sha256=_sha256(args.binary), net=Path(args.net).name, net_sha256=_sha256(args.net),
                    commit=os.environ.get("SOURCE_COMMIT"))
    settings = Settings(args.out, str(Path(args.binary).resolve()), str(Path(args.net).resolve()), args.nodes,
                        args.games_per_shard, args.shards, args.random_plies, args.max_plies, args.hash, args.seed,
                        identity)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "settings.json").write_text(json.dumps(asdict(settings), indent=1), encoding="utf-8")
    context = get_context("spawn")
    workers = [context.Process(target=run_worker, args=(worker, settings), name=f"jqe-data-{worker}")
               for worker in range(args.first_worker, args.first_worker + args.workers)]
    for process in workers:
        process.start()
    for process in workers:
        process.join()
    return max(abs(process.exitcode or 0) for process in workers)


if __name__ == "__main__":
    sys.exit(main())
