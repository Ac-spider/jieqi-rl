"""Duplicate-deal arena for learned agents and local UCI Jieqi engines."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import random
import re
import subprocess
from tempfile import NamedTemporaryFile
from threading import Thread
import time
from typing import TYPE_CHECKING

from .evaluation_metrics import percentile, summarize_game_diagnostics

if TYPE_CHECKING:
    from .game import Observation

START_FEN = (
    "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX "
    "w R2A2C2P5N2B2r2a2c2p5n2b2 0 1"
)
UCI_MOVE = re.compile(r"([a-i][0-9][a-i][0-9])(?:[RNBACPrnbacpx]{1,2})?")
_MCTS_MODES = {"puct", "gumbel"}


class PlayerFault(RuntimeError):
    def __init__(self, kind: str, detail: str):
        super().__init__(detail)
        self.kind = kind


@dataclass(frozen=True)
class EngineConfig:
    argv: tuple[str, ...]
    cwd: Path
    options: dict[str, str] = field(default_factory=dict)
    pad_reveals: bool = False

    @classmethod
    def load(cls, path: Path) -> EngineConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: engine config must be an object")
        allowed = {"argv", "cwd", "options", "pad_reveals"}
        if unknown := raw.keys() - allowed:
            raise ValueError(f"{path}: unknown engine settings {sorted(unknown)}")
        argv = raw.get("argv")
        if not isinstance(argv, list) or not argv or any(not isinstance(x, str) or not x for x in argv):
            raise ValueError(f"{path}: argv must contain at least one nonempty string")
        parent = path.resolve().parent
        program = argv[0]
        if "/" in program or "\\" in program:
            program = str((parent / program).resolve())
        cwd = (parent / raw.get("cwd", ".")).resolve()
        if not cwd.is_dir():
            raise ValueError(f"{path}: engine working directory does not exist: {cwd}")
        opts = raw.get("options", {})
        if not isinstance(opts, dict):
            raise ValueError(f"{path}: options must be an object")
        options = {}
        for key, value in opts.items():
            if not key or not isinstance(value, (str, int, float, bool)):
                raise ValueError(f"{path}: invalid UCI option {key!r}")
            value = str(value).lower() if isinstance(value, bool) else str(value)
            if any(char in key + value for char in "\r\n\0"):
                raise ValueError(f"{path}: UCI option must fit on one line: {key!r}")
            if key.casefold() == "evalfile":
                weights = (parent / value).resolve()
                if not weights.is_file():
                    raise ValueError(f"{path}: EvalFile does not exist: {weights}")
                value = str(weights)
            options[key] = value
        pad = raw.get("pad_reveals", False)
        if type(pad) is not bool:
            raise ValueError(f"{path}: pad_reveals must be a boolean")
        return cls((program, *argv[1:]), cwd, options, pad)


def position_command(observation: Observation, pad_reveals: bool) -> str:
    if observation.viewer != observation.turn:
        raise ValueError("an engine must receive its own side-to-move observation")
    moves = observation.protocol_moves(pad_reveals=pad_reveals)
    position = "position fen " + START_FEN
    return position + " moves " + " ".join(moves) if moves else position


def parse_bestmove(line: str) -> int:
    fields = line.split()
    match = UCI_MOVE.fullmatch(fields[1]) if len(fields) >= 2 else None
    if match is None:
        raise PlayerFault("illegal_move", f"invalid bestmove: {line}")
    from .game import action_code

    return action_code(match[1])


class UCIEngine:
    """One local process serving one game from one player's perspective."""

    def __init__(self, config: EngineConfig, movetime_ms: int, grace_ms: int, startup_timeout: float):
        self.config = config
        self.movetime_ms = movetime_ms
        self.deadline_seconds = (movetime_ms + grace_ms) / 1000
        self.responses: SimpleQueue[str | PlayerFault | None] = SimpleQueue()
        self.commands: SimpleQueue[str | None] = SimpleQueue()
        try:
            self.process = subprocess.Popen(
                config.argv, cwd=config.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
        except OSError as error:
            raise PlayerFault("startup_failure", str(error)) from error
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()
        self.writer = Thread(target=self._write, daemon=True)
        self.writer.start()
        try:
            self._send("uci")
            self._wait_for("uciok", time.monotonic() + startup_timeout)
            for name, value in config.options.items():
                self._send(f"setoption name {name} value {value}")
            self._send("ucinewgame")
            self._send("isready")
            self._wait_for("readyok", time.monotonic() + startup_timeout)
        except PlayerFault as error:
            self.close()
            raise PlayerFault("startup_failure", str(error)) from error
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        try:
            with self.process.stdout as output:
                for line in output:
                    self.responses.put(line.strip())
        finally:
            self.responses.put(None)

    def _write(self) -> None:
        try:
            with self.process.stdin as input_stream:
                while (command := self.commands.get()) is not None:
                    input_stream.write(command + "\n")
                    input_stream.flush()
        except OSError as error:
            self.responses.put(PlayerFault("engine_exit", str(error)))

    def _send(self, command: str) -> None:
        self.commands.put(command)

    def _wait_for(self, token: str, deadline: float) -> str:
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                line = self.responses.get(timeout=remaining)
            except Empty:
                break
            if line is None:
                raise PlayerFault("engine_exit", f"engine exited while waiting for {token}")
            if isinstance(line, PlayerFault):
                raise line
            lower = line.lower()
            if "evalfile load failed" in lower or lower.startswith("info string error"):
                raise PlayerFault("engine_error", line)
            if lower.startswith(("info string bad fen", "info string bad move", "info string unknown option")):
                raise PlayerFault("protocol_error", line)
            if line == token or line.startswith(token + " "):
                return line
        raise PlayerFault("timeout", f"engine did not return {token} within its deadline")

    def action(self, observation: Observation) -> int:
        deadline = time.monotonic() + self.deadline_seconds
        self._send(position_command(observation, self.config.pad_reveals))
        self._send(f"go movetime {self.movetime_ms}")
        return parse_bestmove(self._wait_for("bestmove", deadline))

    def close(self) -> None:
        self._send("quit")
        self.commands.put(None)
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=1)
        self.writer.join(timeout=1)


@dataclass(frozen=True)
class Settings:
    pairs: int = 32
    seed: int = 0
    movetime_ms: int = 1000
    grace_ms: int = 50
    startup_timeout: float = 30.0
    max_plies: int = 1000
    candidates: int = 8
    worlds: int = 16
    depth: int = 1
    device: str = "cpu"
    mcts_simulations: int = 16
    mcts_max_simulations: int | None = None
    mcts_adaptive_margin: float = 0.15
    mcts_batch_size: int = 64
    mcts_cache_size: int = 4096
    mcts_c_puct: float = 1.5
    gumbel_candidates: int = 4
    mcts_live_worlds: bool = False
    mcts_tactical: bool = False
    mcts_gumbel_c_scale: float = 0.1

    def __post_init__(self) -> None:
        if min(self.pairs, self.movetime_ms, self.max_plies, self.candidates, self.worlds) < 1:
            raise ValueError("pairs, movetime, plies, candidates and worlds must be positive")
        if min(self.grace_ms, self.depth) < 0 or self.startup_timeout <= 0:
            raise ValueError("grace and depth must be nonnegative and startup timeout must be positive")
        if min(self.mcts_simulations, self.mcts_batch_size, self.gumbel_candidates) < 1 or self.mcts_cache_size < 0:
            raise ValueError("MCTS simulation, batch and candidate counts must be positive and cache must be nonnegative")
        if self.mcts_max_simulations is not None and self.mcts_max_simulations < self.mcts_simulations:
            raise ValueError("Maximum MCTS simulations must be at least the base simulation budget")
        if not 0 <= self.mcts_adaptive_margin <= 2 or not math.isfinite(self.mcts_c_puct) or self.mcts_c_puct < 0:
            raise ValueError("Invalid MCTS margin or PUCT exploration constant")
        if not math.isfinite(self.mcts_gumbel_c_scale) or self.mcts_gumbel_c_scale < 0:
            raise ValueError("Gumbel Q scale must be finite and nonnegative")


class Competitor:
    def __init__(self, spec: str, settings: Settings):
        self.spec = spec
        self.settings = settings
        self.checkpoint_iteration = None
        self.kind, separator, value = spec.partition(":")
        if self.kind == "random" and not separator:
            return
        if not value or self.kind not in {"uci", "direct", "sample", "search", "puct", "gumbel"}:
            raise ValueError(
                f"invalid player {spec!r}; use random, uci:CONFIG, or a direct, sample, search, puct or gumbel checkpoint"
            )
        if self.kind == "uci":
            self.engine = EngineConfig.load(Path(value))
            return

        import torch
        if settings.device.split(":", 1)[0] == "npu":
            import torch_npu  # noqa: F401
        from .game import Game
        from .model import ModelConfig, PolicyValueNet, evaluate_model, load_policy_state

        checkpoint = torch.load(value, map_location="cpu", weights_only=True)
        iteration = checkpoint.get("iteration")
        if type(iteration) is int and iteration >= 0:
            self.checkpoint_iteration = iteration
        device = torch.device(settings.device)
        net = PolicyValueNet(ModelConfig(**checkpoint["model_config"]))
        has_outcome = load_policy_state(net, checkpoint["model"])
        use_outcome = self.kind in {"search", "puct", "gumbel"}
        if use_outcome and not has_outcome:
            raise ValueError(
                f"{value}: search requires a rule-outcome value head. "
                "Resume training to learn that head, or use direct or sample evaluation."
            )
        net.to(device).eval()
        if self.kind in _MCTS_MODES:
            from .model import encode_batch, expected_outcome

            @torch.inference_mode()
            def predict_compact(observations, *, policy=True):
                batch = encode_batch(observations, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type in {"cuda", "npu"}):
                    if not policy:
                        wdl = net(batch, include_outcome=True, value_only=True)
                        return None, expected_outcome(wdl).cpu().numpy()
                    logits, _, wdl = net(batch, include_outcome=True, packed_policy=True)
                joined = torch.cat((logits.float(), expected_outcome(wdl)[:, None]), dim=1).cpu().numpy()
                return joined[:, :-1], joined[:, -1]

            self.predict = predict_compact
        else:
            self.predict = lambda observations: evaluate_model(net, observations, device, true_outcome=use_outcome)
        # Pay one-time device and kernel start-up here, not on the clock of the first move.
        with Game(0) as game:
            self.predict([game.observe()])

    @contextmanager
    def player(self, seed: int):
        settings = self.settings
        rng = random.Random(seed)
        if self.kind == "random":
            yield lambda obs: rng.choice(obs.legal_actions)
        elif self.kind == "uci":
            engine = UCIEngine(self.engine, settings.movetime_ms, settings.grace_ms, settings.startup_timeout)
            try:
                yield engine.action
            finally:
                engine.close()
        elif self.kind == "direct":
            yield lambda obs: int(self.predict([obs])[0][0].argmax())
        elif self.kind == "sample":
            # The stochastic policy exactly as PPO trains it, rather than its most likely move.
            def sample(obs):
                logits = self.predict([obs])[0][0][list(obs.legal_actions)].astype(float)
                weights = [math.exp(logit) for logit in logits - logits.max()]
                return rng.choices(obs.legal_actions, weights=weights)[0]

            yield sample
        elif self.kind in _MCTS_MODES:
            from .az_search import PUCTSearch

            search = PUCTSearch(
                self.predict, root_selection=self.kind, simulations=settings.mcts_simulations,
                max_simulations=settings.mcts_max_simulations if self.kind == "gumbel" else None,
                adaptive_margin=settings.mcts_adaptive_margin, prediction_cache_size=settings.mcts_cache_size,
                c_puct=settings.mcts_c_puct, batch_size=settings.mcts_batch_size,
                gumbel_candidates=settings.gumbel_candidates, gumbel_scale=0.0,
                gumbel_c_scale=settings.mcts_gumbel_c_scale, rng=rng,
            )

            def best_action(obs, *, world_factory=None, tactical_factory=None):
                root = search.evaluate(
                    [obs], world_factories=[world_factory] if world_factory is not None else None,
                    tactical_factories=[tactical_factory] if tactical_factory is not None else None,
                )[0]
                if root.selected_action is not None:
                    return root.selected_action
                return root.actions[max(range(len(root.actions)), key=lambda i: (root.visits[i], -root.actions[i]))]

            yield best_action
        else:
            from .search import Search

            search = Search(
                self.predict, candidates=settings.candidates, worlds=settings.worlds,
                depth=settings.depth, rng=rng,
            )
            yield lambda obs: search.select([obs])[0]


@dataclass(frozen=True)
class TerminalBoard:
    no_capture_plies: int
    position_occurrences: int
    material_lead_a: float


@dataclass
class GameResult:
    deal: int
    a_color: int
    score: float | None = None
    reason: str = "terminal"
    fault_player: str | None = None
    detail: str | None = None
    moves: list[int] = field(default_factory=list)
    move_ms_a: list[float] = field(default_factory=list)
    move_ms_b: list[float] = field(default_factory=list)
    terminal_board: TerminalBoard | None = None


def game_match(
    deal: int, a_color: int, a: Competitor, b: Competitor, settings: Settings,
    policy_seeds: tuple[int, int],
) -> GameResult:
    from .game import Game
    from .reward import true_material_lead

    report = GameResult(deal, a_color)
    with ExitStack() as stack:
        players = {}
        for label, agent, seed in zip(("a", "b"), (a, b), policy_seeds, strict=True):
            try:
                players[label] = stack.enter_context(agent.player(seed))
            except PlayerFault as fault:
                report.reason, report.fault_player, report.detail = fault.kind, label, str(fault)
                return report
        game = Game(deal)
        stack.callback(game.close)
        while game.outcome is None:
            if len(report.moves) >= settings.max_plies:
                report.reason = "ply_limit"
                return report
            label = "a" if game.turn == a_color else "b"
            obs = game.observe()
            started = time.monotonic()
            try:
                mover = a if label == "a" else b
                if mover.kind in _MCTS_MODES:
                    action = players[label](
                        obs, world_factory=game.redeal if settings.mcts_live_worlds or settings.mcts_tactical else None,
                        tactical_factory=game.tactical_outcomes if settings.mcts_tactical else None,
                    )
                else:
                    action = players[label](obs)
                elapsed = (time.monotonic() - started) * 1000
                if elapsed > settings.movetime_ms + settings.grace_ms:
                    raise PlayerFault("timeout", f"move took {elapsed:.1f} ms")
                if action not in obs.legal_actions:
                    raise PlayerFault("illegal_move", f"illegal action: {action}")
            except PlayerFault as fault:
                report.reason, report.fault_player, report.detail = fault.kind, label, str(fault)
                return report
            history = report.move_ms_a if label == "a" else report.move_ms_b
            history.append(elapsed)
            game.step(action)
            report.moves.append(action)
        terminal = game.observe()
        a_sign = 1 if a_color == 0 else -1
        report.score = (1 + game.outcome * a_sign) / 2
        report.terminal_board = TerminalBoard(
            terminal.no_capture_plies, terminal.position_occurrences, a_sign * true_material_lead(game.truth),
        )
    return report


def _wdl(scores: list[float]) -> dict[str, int]:
    return {"wins": scores.count(1), "draws": scores.count(0.5), "losses": scores.count(0)}


def summarize(pairs: list[tuple[GameResult, GameResult]]) -> dict:
    records = [game for pair in pairs for game in pair]
    completed = [game.score for game in records if game.score is not None]
    clean_pairs = [
        (red.score + black.score) / 2
        for red, black in pairs if red.score is not None and black.score is not None
    ]
    interval = None
    if len(set(clean_pairs)) > 1:
        rng = random.Random(981655)
        replicates = [sum(rng.choices(clean_pairs, k=len(clean_pairs))) / len(clean_pairs) for _ in range(4000)]
        interval = [percentile(replicates, q) for q in (0.025, 0.975)]
    faults = [
        (game.fault_player, game.reason) for game in records if game.fault_player
    ]
    move_times = {
        "a": [ms for game in records for ms in game.move_ms_a],
        "b": [ms for game in records for ms in game.move_ms_b],
    }
    return {
        "completed_games": len(completed),
        "completed_pairs": len(clean_pairs),
        "scheduled_pairs": len(pairs),
        "wdl_a": _wdl(completed),
        "wdl_a_red": _wdl([game.score for game in records if game.a_color == 0 and game.score is not None]),
        "wdl_a_black": _wdl([game.score for game in records if game.a_color == 1 and game.score is not None]),
        "score_a_complete_pairs": sum(clean_pairs) / len(clean_pairs) if clean_pairs else None,
        "score_a_paired_bootstrap_95": interval,
        "technical_by_player": {
            label: dict(Counter(reason for who, reason in faults if who == label))
            for label in ("a", "b")
        },
        "ply_limits": sum(game.reason == "ply_limit" for game in records),
        "game_diagnostics": summarize_game_diagnostics([
            {"score": game.score, "moves": game.moves,
             "terminal_board": asdict(game.terminal_board) if game.terminal_board is not None else None}
            for game in records
        ]),
        "latency_ms": {
            label: (
                {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
                if values else None
            ) for label, values in move_times.items()
        },
    }


def evaluate(a: Competitor, b: Competitor, settings: Settings, *, checkpoint_iteration: int | None = None) -> dict:
    if checkpoint_iteration is not None and (
        type(checkpoint_iteration) is not int or checkpoint_iteration < 0 or a.kind in {"uci", "random"}
        or a.checkpoint_iteration is not None and a.checkpoint_iteration != checkpoint_iteration
    ):
        raise ValueError("Checkpoint iteration must label player A's model and match embedded provenance when present")
    if checkpoint_iteration is None:
        checkpoint_iteration = a.checkpoint_iteration
    rng = random.Random(settings.seed)
    pairs = []
    for _ in range(settings.pairs):
        deal = rng.getrandbits(64)
        policy_seeds = (rng.getrandbits(64), rng.getrandbits(64))
        red = game_match(deal, 0, a, b, settings, policy_seeds)
        black = game_match(deal, 1, a, b, settings, policy_seeds)
        pairs.append((red, black))
    report_settings = asdict(settings)
    if checkpoint_iteration is not None:
        report_settings["checkpoint_iteration"] = checkpoint_iteration
    mcts_players = {side: {"root_selection": player.kind, "root_noise": False,
                           "max_simulations": (settings.mcts_max_simulations or settings.mcts_simulations)
                           if player.kind == "gumbel" else settings.mcts_simulations}
                    for side, player in (("a", a), ("b", b)) if player.kind in _MCTS_MODES}
    if mcts_players:
        report_settings["mcts_players"] = mcts_players
    return {
        "players": {"a": a.spec, "b": b.spec},
        "settings": report_settings,
        "summary": summarize(pairs),
        "games": [asdict(game) for pair in pairs for game in pair],
    }


def add_eval_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--a", required=True, help="random, uci:CONFIG, or direct/sample/search/puct/gumbel:CHECKPOINT",
    )
    parser.add_argument("--b", required=True, help="competitor using the same format as --a")
    parser.add_argument("--out", type=Path, help="write complete paired game records and summary as JSON")
    parser.add_argument("--pairs", type=int, default=Settings.pairs)
    parser.add_argument("--seed", type=int, default=Settings.seed)
    parser.add_argument("--movetime-ms", type=int, default=Settings.movetime_ms)
    parser.add_argument("--grace-ms", type=int, default=Settings.grace_ms)
    parser.add_argument("--startup-timeout", type=float, default=Settings.startup_timeout)
    parser.add_argument("--max-plies", type=int, default=Settings.max_plies)
    parser.add_argument("--candidates", type=int, default=Settings.candidates)
    parser.add_argument("--worlds", type=int, default=Settings.worlds)
    parser.add_argument("--depth", type=int, default=Settings.depth, help="simulated half-moves after the candidate")
    parser.add_argument("--device", default=Settings.device)
    parser.add_argument("--mcts-simulations", type=int, default=Settings.mcts_simulations)
    parser.add_argument("--mcts-max-simulations", type=int, help="optional adaptive Gumbel simulation ceiling")
    parser.add_argument("--mcts-adaptive-margin", type=float, default=Settings.mcts_adaptive_margin)
    parser.add_argument("--mcts-batch-size", type=int, default=Settings.mcts_batch_size)
    parser.add_argument("--mcts-cache-size", type=int, default=Settings.mcts_cache_size)
    parser.add_argument("--mcts-c-puct", type=float, default=Settings.mcts_c_puct)
    parser.add_argument("--mcts-gumbel-c-scale", type=float, default=Settings.mcts_gumbel_c_scale,
                        help="scale of action Q in Gumbel root scores (default: %(default)s)")
    parser.add_argument("--gumbel-candidates", type=int, default=Settings.gumbel_candidates)
    parser.add_argument("--mcts-live-worlds", action="store_true", help="resample through the live public rules ledger")
    parser.add_argument("--mcts-tactical", action="store_true", help="include exact one-move tactical proofs from the referee")
    parser.add_argument("--checkpoint-iteration", type=int, help="known player A snapshot iteration if not embedded")


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_eval(args: argparse.Namespace) -> int:
    fields = Settings.__dataclass_fields__
    settings = Settings(**{key: getattr(args, key) for key in fields})
    report = evaluate(Competitor(args.a, settings), Competitor(args.b, settings), settings,
                      checkpoint_iteration=args.checkpoint_iteration)
    if args.out:
        write_report(args.out, report)
    print(json.dumps(report["summary"], indent=2))
    return 0 if report["summary"]["completed_pairs"] == settings.pairs else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_eval_arguments(parser)
    return run_eval(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
