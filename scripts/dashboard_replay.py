"""Read-only playback of native-referee game histories from selected arena reports."""

from collections.abc import Sequence
import json
import os
from pathlib import Path, PurePosixPath


_MAX_REPORT_BYTES = 32 * 1024 * 1024
_PERSPECTIVES = ("a", "b", "truth")
_SIDE_NAMES = ("red", "black")


class ReplayNotFound(LookupError):
    """The requested report or game does not exist in the configured replay set."""


class ReplayInvalid(ValueError):
    """A saved replay is not consistent with the arena schema or referee."""


class ReplayUnavailable(RuntimeError):
    """The native referee cannot be imported or loaded on this dashboard host."""


class ReplayStore:
    def __init__(self, repo_root: Path, roots: Sequence[Path]):
        self.repo_root = repo_root.resolve()
        self.runs_root = self.repo_root / "runs"
        self.roots = tuple((self.repo_root / path).resolve() for path in roots)
        if any(path == self.runs_root or not path.is_relative_to(self.runs_root) for path in self.roots):
            raise ValueError("select specific reports or report directories under the repository runs directory")

    def _report(self, report_path: str):
        if not isinstance(report_path, str) or not report_path or any(char in report_path for char in "\\:\0"):
            raise ReplayNotFound("Evaluation report is not selected")
        relative = PurePosixPath(report_path)
        if relative.is_absolute() or relative.as_posix() != report_path or ".." in relative.parts:
            raise ReplayNotFound("Evaluation report is not selected")
        try:
            candidate = (self.repo_root / Path(*relative.parts)).resolve()
        except (OSError, ValueError) as error:
            raise ReplayNotFound("Evaluation report is not selected") from error
        if (
            candidate.suffix != ".json" or not candidate.is_relative_to(self.runs_root)
            or not any(candidate == root or candidate.parent == root and root.is_dir() for root in self.roots)
        ):
            raise ReplayNotFound("Evaluation report is not selected")

        try:
            with candidate.open("rb") as stream:
                if os.fstat(stream.fileno()).st_size > _MAX_REPORT_BYTES:
                    raise ReplayInvalid("Evaluation report exceeds the replay size limit")
                data = stream.read(_MAX_REPORT_BYTES + 1)
                if len(data) > _MAX_REPORT_BYTES:
                    raise ReplayInvalid("Evaluation report exceeds the replay size limit")
                payload = json.loads(data)
        except ReplayInvalid:
            raise
        except OSError as error:
            raise ReplayNotFound("Evaluation report is unavailable") from error
        except (UnicodeError, ValueError) as error:
            raise ReplayInvalid("Evaluation report is not complete JSON") from error

        if not isinstance(payload, dict) or not isinstance(payload.get("games"), list):
            raise ReplayInvalid("Evaluation report has no saved games")
        players = payload.get("players")
        if not isinstance(players, dict) or any(not isinstance(players.get(label), str) for label in ("a", "b")):
            raise ReplayInvalid("Evaluation report has no player labels")
        return candidate.relative_to(self.repo_root).as_posix(), {key: players[key] for key in ("a", "b")}, payload["games"]

    def games(self, report_path: str) -> dict:
        path, players, games = self._report(report_path)
        return {
            "report_path": path,
            "players": players,
            "games": [_game_fields(record, index) for index, record in enumerate(games)],
        }

    def replay(self, report_path: str, game: int, perspective: str = "a") -> dict:
        if perspective not in _PERSPECTIVES:
            raise ReplayInvalid("Perspective must be a, b or truth")
        path, players, games = self._report(report_path)
        if type(game) is not int or not 0 <= game < len(games):
            raise ReplayNotFound("Game index is outside the selected report")
        record = games[game]
        fields = _game_fields(record, game)
        seed = _deal_seed(record.get("deal"))
        a_color = fields["a_color"]
        viewer = a_color if perspective == "a" else (1 - a_color if perspective == "b" else None)
        history = _replay_frames(seed, record["moves"], viewer, a_color, fields["score"], fields["reason"])
        playback = {
            "report_path": path, "players": players, **fields,
            "perspective": perspective, "viewer": viewer, "frames": history,
        }
        # The deterministic seed reveals the entire hidden layout. Only the
        # explicitly omniscient output can disclose it, as a uint64-safe string.
        if viewer is None:
            playback["deal"] = str(seed)
        return playback


def _game_fields(record, index: int) -> dict:
    if not isinstance(record, dict):
        raise ReplayInvalid(f"Game {index} is not a record")
    a_color, moves, score = record.get("a_color"), record.get("moves"), record.get("score")
    if type(a_color) is not int or a_color not in (0, 1) or not isinstance(moves, list):
        raise ReplayInvalid(f"Game {index} has invalid colors or move history")
    if "score" not in record or score is not None and (type(score) not in (int, float) or score not in (0, 0.5, 1)):
        raise ReplayInvalid(f"Game {index} has an invalid result")
    reason = record.get("reason", "terminal" if score is not None else "unrecorded")
    fault_player = record.get("fault_player")
    if not isinstance(reason, str) or fault_player not in (None, "a", "b"):
        raise ReplayInvalid(f"Game {index} has invalid adjudication metadata")
    return {
        "game": index, "a_color": a_color, "plies": len(moves), "score": score,
        "reason": reason, "fault_player": fault_player,
    }


def _deal_seed(value) -> int:
    if isinstance(value, str) and len(value) <= 20 and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 0 <= value < 2**64:
        raise ReplayInvalid("Game has no valid deal seed")
    return value


def _replay_frames(seed, moves, viewer, a_color, score, reason):
    try:
        from jieqi_rl.game import Game

        game = Game(seed)
    except (ImportError, OSError, ValueError, AttributeError) as error:
        raise ReplayUnavailable("The dashboard host needs the project native referee to replay games") from error

    with game:
        captures = {side: [] for side in _SIDE_NAMES}
        observation = game.observe(viewer)
        frames = [_frame(game, observation, viewer, 0, None, captures)]
        for ply, action in enumerate(moves, start=1):
            if type(action) is not int or action not in observation.legal_actions:
                raise ReplayInvalid(f"Recorded move is illegal at ply {ply}")
            actor = game.turn
            try:
                game.step(action)
            except ValueError as error:
                raise ReplayInvalid(f"Referee rejected the recorded move at ply {ply}") from error
            # On a fixed player view, use only that player's projection.
            # Omniscient view reads the actor's last event to include any private capture.
            observation = game.observe(actor if viewer is None else viewer)
            event = observation.history[-1]
            last_move = {
                "action": action, "origin": event.origin, "destination": event.destination, "actor": actor,
                "revealed_mover": event.revealed_mover.value if event.revealed_mover else None,
                "captured": event.captured, "captured_was_hidden": event.captured_was_hidden,
                "captured_identity": event.captured_identity.value if event.captured_identity else None,
            }
            if event.captured:
                captures[_SIDE_NAMES[actor]].append({
                    "identity": last_move["captured_identity"], "was_hidden": event.captured_was_hidden,
                })
            frames.append(_frame(game, observation, viewer, ply, last_move, captures))

        outcome = game.outcome
        actual_score = None if outcome is None else (1 + outcome * (1 if a_color == 0 else -1)) / 2
        if actual_score != score or reason == "terminal" and outcome is None:
            raise ReplayInvalid("Recorded result disagrees with the referee replay")
        return frames


def _frame(game, observation, viewer, ply, last_move, captures):
    frame = {
        "ply": ply,
        "board": game.truth if viewer is None else observation.board,
        "turn": observation.turn,
        "last_move": last_move,
        "captures": {side: pieces.copy() for side, pieces in captures.items()},
        "no_capture_plies": observation.no_capture_plies,
        "position_occurrences": observation.position_occurrences,
        "in_check": observation.in_check,
        "outcome": game.outcome,
    }
    if viewer is None:
        frame["dark_squares"] = [index for index, code in enumerate(observation.board) if code in "Xx"]
    return frame
