"""Play Jieqi against a trained network in the browser, on this computer only.

Every ``*.pt`` checkpoint under the model directories is offered in the page, and the list is
re-read on each visit, so a newer distillation or RL checkpoint copied there becomes playable
without restarting the server. The network only ever sees its own side's observation; any
search it runs resamples the pieces it cannot see, exactly as in the jqe arena.

    python -m scripts.play_server --models runs/play-models
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import random
import secrets
import sys
from threading import Lock
import time
from urllib.parse import urlsplit

import torch

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # also runnable as a plain script path, from any directory
    sys.path.insert(0, str(ROOT))

from jieqi_rl.game import POOL_KINDS, Color, Game, Kind, ObservedMove, _sample_setup
from jieqi_rl.jqe_arena import NetworkPlayer
from jieqi_rl.model import ModelConfig, PolicyValueNet, encode_batch, load_policy_state


ASSET_ROOT = ROOT / "scripts/dashboard"
ASSETS = {
    "/": ("play.html", "text/html; charset=utf-8"),
    "/play.js": ("play.js", "text/javascript; charset=utf-8"),
    "/play.css": ("play.css", "text/css; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/replay.css": ("replay.css", "text/css; charset=utf-8"),
}
MODES = ("direct", "sample", "fast")
MAX_SIMULATIONS = 4096
MAX_GAMES = 16


@dataclass
class LoadedModel:
    path: Path
    mtime: int
    model: PolicyValueNet
    info: dict


class ModelLibrary:
    """Discover checkpoints on every listing and keep the most recently used one on the device."""

    def __init__(self, roots: list[Path], device: torch.device):
        self.roots = [root.resolve() for root in roots]
        self.device = device
        self.loaded: LoadedModel | None = None

    def listing(self) -> list[dict]:
        found = {}
        for root in self.roots:
            paths = [root] if root.is_file() else sorted(root.rglob("*.pt")) if root.is_dir() else []
            for path in paths:
                stat = path.stat()
                found[str(path)] = {
                    "id": str(path), "name": path.relative_to(root.parent if root.is_file() else root).as_posix(),
                    "size_mb": round(stat.st_size / 2**20, 1), "modified": stat.st_mtime,
                }
        return sorted(found.values(), key=lambda item: -item["modified"])

    def get(self, model_id: str) -> LoadedModel:
        if model_id not in {item["id"] for item in self.listing()}:
            raise LookupError("unknown model")
        path = Path(model_id)
        mtime = path.stat().st_mtime_ns
        if self.loaded and self.loaded.path == path and self.loaded.mtime == mtime:
            return self.loaded
        self.loaded = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = ModelConfig(**checkpoint["model_config"])
        model = PolicyValueNet(config)
        load_policy_state(model, checkpoint["model"])
        model = model.to(self.device).eval()
        info = {key: checkpoint[key] for key in ("algorithm", "step", "iteration", "positions") if key in checkpoint}
        info["parameters"] = sum(p.numel() for p in model.parameters())
        info["width"], info["layers"] = config.width, config.layers
        self.loaded = LoadedModel(path, mtime, model, info)
        return self.loaded


@dataclass
class _Seat:
    game: Game


@dataclass
class Session:
    deal: int
    human: int
    model_id: str
    mode: str
    simulations: int
    candidates: int
    game: Game
    moves: list[int] = field(default_factory=list)
    evals: list[dict | None] = field(default_factory=list)
    resigned: bool = False
    # "ai": play the network on a seeded deal. "real": the user transcribes a game played elsewhere, so
    # nobody here knows the hidden layout; the user reports each reveal and each dark piece they capture.
    kind: str = "ai"
    suggestion: dict | None = None
    touched: float = field(default_factory=time.monotonic)


class PlayService:
    def __init__(self, library: ModelLibrary):
        self.library = library
        self.sessions: dict[str, Session] = {}
        self.lock = Lock()  # one GPU, one referee build: serialize every game mutation and inference
        self.rng = random.Random()

    # ---- game lifecycle -------------------------------------------------------------------------
    def new(self, body: dict) -> dict:
        model_id = body.get("model")
        mode = body.get("mode", "fast")
        simulations = int(body.get("simulations", 64))
        candidates = int(body.get("candidates", 8))
        human = body.get("human", 0)
        if mode not in MODES or human not in (0, 1) or not 1 <= simulations <= MAX_SIMULATIONS or not 2 <= candidates <= 32:
            raise ValueError("invalid game settings")
        kind = body.get("kind", "ai")
        if kind not in ("ai", "real"):
            raise ValueError("invalid game kind")
        deal = body.get("deal")
        deal = self.rng.getrandbits(63) if deal in (None, "") or kind == "real" else int(deal)
        if not 0 <= deal < 2**63:
            raise ValueError("invalid deal")
        self.library.get(model_id)  # fail now on a bad checkpoint, not at the first network move
        if len(self.sessions) >= MAX_GAMES:
            oldest = min(self.sessions, key=lambda key: self.sessions[key].touched)
            self.sessions.pop(oldest).game.close()
        token = secrets.token_urlsafe(12)
        game = _world(()) if kind == "real" else Game(deal)
        self.sessions[token] = Session(deal, human, model_id, mode, simulations, candidates, game, kind=kind)
        return self.state(token)

    # ---- real games transcribed by the user -----------------------------------------------------
    def enter(self, token, action, reveal=None, captured=None) -> dict:
        """Record one ply of a real game, for either side, with what the user saw it reveal or capture."""
        session = self.session(token)
        if session.kind != "real":
            raise ValueError("only a real game takes entered moves")
        world = session.game
        if world.outcome is not None or session.resigned:
            raise ValueError("the game is over")
        if type(action) is not int or action not in world.observe().legal_actions:
            raise ValueError("这步棋不合法")
        view = world.observe(session.human)
        origin, destination = divmod(action, 90)
        actor = world.turn
        target = view.board[destination]
        dark_mover = view.board[origin] in "Xx"
        dark_capture = target in "Xx"
        revealed = _kind(reveal, "翻开的暗子") if dark_mover else None
        if dark_capture:
            # Only the capturer learns what a dark piece was: the user knows it exactly when they captured it.
            identity = _kind(captured, "吃掉的暗子") if actor == session.human else None
        else:
            identity = Kind(target.upper()) if target != "." else None
        event = ObservedMove(origin, destination, Color.RED if actor == 0 else Color.BLACK, revealed,
                             target != ".", dark_capture, identity)
        history = view.history + (event,)
        session.game = _world(history, session.human)
        world.close()
        session.moves.append(action)
        suggestion = session.suggestion
        session.evals.append(suggestion if suggestion and suggestion["ply"] == len(history) - 1 else None)
        session.suggestion = None
        return self.state(token)

    def suggest(self, token) -> dict:
        """The network's move for the user's side, from the user's own observation only."""
        session = self.session(token)
        world = session.game
        if session.kind != "real" or world.outcome is not None or world.turn != session.human:
            raise ValueError("not your move")
        loaded = self.library.get(session.model_id)
        started = time.monotonic()
        result = self._evaluate(loaded.model, world.observe(), top=3)
        player = NetworkPlayer(loaded.model, self.library.device, session.mode, session.simulations,
                               session.candidates, self.rng.getrandbits(63))
        result["action"], = player.moves([_Seat(world)])
        result["seconds"] = round(time.monotonic() - started, 2)
        result["ply"] = len(session.moves)
        session.suggestion = result
        return self.state(token)

    def session(self, token) -> Session:
        session = self.sessions.get(token)
        if session is None:
            raise LookupError("game not found")
        session.touched = time.monotonic()
        return session

    def human_move(self, token, action) -> dict:
        session = self.session(token)
        game = session.game
        if session.resigned or game.outcome is not None or game.turn != session.human:
            raise ValueError("not your move")
        if type(action) is not int or action not in game.observe(session.human).legal_actions:
            raise ValueError("illegal move")
        game.step(action)
        session.moves.append(action)
        session.evals.append(None)
        return self.state(token)

    def ai_move(self, token) -> dict:
        session = self.session(token)
        game = session.game
        if session.resigned or game.outcome is not None or game.turn == session.human:
            return self.state(token)
        loaded = self.library.get(session.model_id)
        started = time.monotonic()
        evaluation = self._evaluate(loaded.model, game.observe())
        player = NetworkPlayer(loaded.model, self.library.device, session.mode, session.simulations,
                               session.candidates, self.rng.getrandbits(63))
        action, = player.moves([_Seat(game)])
        if action not in game.observe().legal_actions:
            raise RuntimeError("the network chose an illegal move")
        game.step(action)
        session.moves.append(action)
        evaluation["seconds"] = round(time.monotonic() - started, 2)
        session.evals.append(evaluation)
        return self.state(token)

    def hint(self, token) -> dict:
        """The network's own choice for the human's position, from the human's observation only."""
        session = self.session(token)
        game = session.game
        if session.resigned or game.outcome is not None or game.turn != session.human:
            raise ValueError("not your move")
        loaded = self.library.get(session.model_id)
        observation = game.observe(session.human)
        evaluation = self._evaluate(loaded.model, observation, top=3)
        return {"hint": evaluation}

    def undo(self, token) -> dict:
        """Take back moves until it is the human's turn again with one fewer human move."""
        session = self.session(token)
        if session.kind == "real":  # a transcription mistake: drop exactly the last entered ply
            if not session.moves:
                return self.state(token)
            history = session.game.observe(session.human).history[:-1]
            session.game.close()
            session.game = _world(history, session.human)
            session.moves, session.evals = session.moves[:-1], session.evals[:-1]
            session.suggestion, session.resigned = None, False
            return self.state(token)
        # Red always moves first and sides strictly alternate, so after k plies it is side k % 2 to move.
        keep = len(session.moves) - 1
        while keep >= 0 and keep % 2 != session.human:
            keep -= 1
        if keep < 0:
            return self.state(token)
        moves, evals = session.moves[:keep], session.evals[:keep]
        session.game.close()
        session.game = Game(session.deal)
        for action in moves:
            session.game.step(action)
        session.moves, session.evals, session.resigned = moves, evals, False
        return self.state(token)

    def resign(self, token) -> dict:
        session = self.session(token)
        if session.game.outcome is None:
            session.resigned = True
        return self.state(token)

    # ---- network readout --------------------------------------------------------------------
    @torch.inference_mode()
    def _evaluate(self, model: PolicyValueNet, observation, top: int = 0) -> dict:
        device = self.library.device
        batch = encode_batch([observation], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _, wdl = model(batch, include_outcome=True, packed_policy=True)
        win, draw, loss = wdl.float().softmax(-1)[0].tolist()
        result = {"side": observation.turn, "win": round(win, 4), "draw": round(draw, 4), "loss": round(loss, 4)}
        if top:
            legal = logits.float()[0, :len(observation.legal_actions)].softmax(-1)
            best = legal.topk(min(top, len(observation.legal_actions)))
            result["moves"] = [
                {"action": observation.legal_actions[slot], "probability": round(prob, 4)}
                for prob, slot in zip(best.values.tolist(), best.indices.tolist())
            ]
        return result

    # ---- view -------------------------------------------------------------------------------
    def state(self, token) -> dict:
        session = self.sessions[token]
        game = session.game
        human = session.human
        outcome = game.outcome
        finished = outcome is not None or session.resigned
        observation = game.observe(human)
        captures = {"red": [], "black": []}
        moves = []
        for ply, event in enumerate(observation.history):
            actor = 0 if event.actor == "red" else 1
            record = {
                "ply": ply + 1, "actor": actor, "origin": event.origin, "destination": event.destination,
                "revealed": event.revealed_mover.value if event.revealed_mover else None,
                "captured": event.captured,
                "captured_identity": event.captured_identity.value if event.captured_identity else None,
                "captured_was_hidden": event.captured_was_hidden,
                "eval": session.evals[ply] if ply < len(session.evals) else None,
            }
            if event.captured:
                captures["red" if actor == 0 else "black"].append(
                    {"identity": record["captured_identity"], "was_hidden": event.captured_was_hidden})
            moves.append(record)
        if session.resigned and outcome is None:
            score = 0.0
            reason = "resigned"
        elif outcome is None:
            score, reason = None, None
        else:
            score = 0.5 if outcome == 0 else float((outcome == 1) == (human == 0))
            reason = "rules"
        loaded = self.library.loaded
        return {
            "id": token, "deal": str(session.deal), "human": human, "turn": game.turn,
            "mode": session.mode, "simulations": session.simulations, "model": session.model_id,
            "model_info": loaded.info if loaded and str(loaded.path) == session.model_id else None,
            "board": observation.board,
            # Only once the game is over may the page show where every dark piece really was. A real game's
            # world is one sample consistent with the user's view, so its hidden layout means nothing.
            "truth": game.truth if finished and session.kind == "ai" else None,
            "kind": session.kind,
            "legal": list(observation.legal_actions)
            if not finished and (game.turn == human or session.kind == "real") else [],
            "pools": {
                side: {kind.value: count for kind, count in zip(POOL_KINDS, observation.pools[index].candidates)}
                for index, side in enumerate(("red", "black"))
            },
            "suggestion": session.suggestion,
            "in_check": observation.in_check, "no_capture_plies": observation.no_capture_plies,
            "moves": moves, "captures": captures, "finished": finished, "score": score, "reason": reason,
        }


def _kind(value, what) -> Kind:
    try:
        kind = Kind(value)
    except ValueError:
        raise ValueError(f"请选择{what}是什么子") from None
    if kind not in POOL_KINDS:
        raise ValueError(f"{what}不可能是将帅")
    return kind


def _world(history: tuple[ObservedMove, ...], viewer: int = 0) -> Game:
    """A referee game whose public history and ``viewer``'s private knowledge equal ``history``.

    Identities the viewer never saw are filled by one random draw; the network is only ever shown the
    viewer's observation, and any search resamples those squares again.
    """
    try:
        setup = _sample_setup(history, random.Random(len(history)))
    except ValueError as error:
        raise ValueError(f"与已知子力矛盾（{error}），请检查翻子或吃子的输入") from None
    game = Game.__new__(Game)
    game._start(setup)
    try:
        for event in history:
            action = event.origin * 90 + event.destination
            if action not in game.observe().legal_actions:
                raise ValueError("这步棋不合法")
            game.step(action)
        if history and game.observe(viewer).history != history:
            raise ValueError("输入与已知信息矛盾")
    except BaseException:
        game.close()
        raise
    return game


class PlayHandler(BaseHTTPRequestHandler):
    service: PlayService

    def reply(self, code, body: bytes, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def json(self, code, data):
        self.reply(code, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def local_request(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def do_GET(self):
        if not self.local_request():
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        if path == "/api/models":
            with self.service.lock:
                loaded = self.service.library.loaded
                self.json(200, {"models": self.service.library.listing(), "device": str(self.service.library.device),
                                "loaded": str(loaded.path) if loaded else None})
        elif path in ASSETS:
            name, content_type = ASSETS[path]
            self.reply(200, (ASSET_ROOT / name).read_bytes(), content_type)
        elif path == "/favicon.ico":
            self.reply(204, b"", "image/x-icon")
        else:
            self.send_error(404)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.local_request() or origin not in (None, f"http://{self.headers.get('Host')}"):
            self.send_error(403)
            return
        routes = {
            "/api/new": lambda body: self.service.new(body),
            "/api/move": lambda body: self.service.human_move(body.get("id"), body.get("action")),
            "/api/ai": lambda body: self.service.ai_move(body.get("id")),
            "/api/hint": lambda body: self.service.hint(body.get("id")),
            "/api/undo": lambda body: self.service.undo(body.get("id")),
            "/api/resign": lambda body: self.service.resign(body.get("id")),
            "/api/enter": lambda body: self.service.enter(body.get("id"), body.get("action"),
                                                          body.get("reveal"), body.get("captured")),
            "/api/suggest": lambda body: self.service.suggest(body.get("id")),
        }
        route = routes.get(urlsplit(self.path).path)
        if route is None:
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 65536:
                raise ValueError("request too large")
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
            with self.service.lock:
                data = route(body)
        except LookupError as error:
            self.json(404, {"error": str(error)})
        except (ValueError, TypeError) as error:
            self.json(400, {"error": str(error)})
        except Exception as error:  # surface checkpoint or native failures in the page instead of a dropped socket
            logging.exception("request failed")
            self.json(500, {"error": f"{type(error).__name__}: {error}"})
        else:
            self.json(200, data)

    def log_message(self, *_):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, action="append",
                        help="checkpoint file or directory searched recursively for *.pt (repeatable); "
                             "default runs/play-models")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    roots = args.models or [ROOT / "runs/play-models"]
    for root in roots:
        if not root.exists():
            root.mkdir(parents=True)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    PlayHandler.service = PlayService(ModelLibrary(roots, torch.device(args.device)))
    with ThreadingHTTPServer(("127.0.0.1", args.port), PlayHandler) as server:
        print(f"Jieqi play http://127.0.0.1:{server.server_port}  models: {', '.join(map(str, roots))}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
