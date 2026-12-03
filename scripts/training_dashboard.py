"""Serve a read-only Jieqi training dashboard on this computer."""

import argparse
from functools import partial
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import shlex
from threading import Condition, Thread
import time
from urllib.parse import parse_qs, urlsplit

from scripts.dashboard_replay import ReplayNotFound, ReplayStore
from scripts.dashboard_source import load_local, load_remote, read_evaluations


ROOT = Path(__file__).resolve().parent.parent
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
    "/replay": ("replay.html", "text/html; charset=utf-8"),
    "/replay.css": ("replay.css", "text/css; charset=utf-8"),
    "/replay.js": ("replay.js", "text/javascript; charset=utf-8"),
}
ASSET_ROOT = ROOT / "scripts/dashboard"


def ui_revision():
    return str(max((ASSET_ROOT / name).stat().st_mtime_ns for name, _ in ASSETS.values()))


class LiveFeed:
    """Share one collection loop across tabs and retain the last good snapshot."""

    def __init__(self, fetch, interval, source, run, evaluation_iteration):
        self.fetch = fetch
        self.interval = interval
        self.source = source
        self.run = run
        self.evaluation_iteration = evaluation_iteration
        self.condition = Condition()
        self.snapshot = None
        self.updated_at = self.error = None
        self.next_poll = 0
        self.refresh_after = 0
        self.collecting = False
        self.stopped = False

    def refresh(self):
        with self.condition:
            if not self.collecting:
                self.next_poll = min(self.next_poll, self.refresh_after)
                self.condition.notify()

    def stop(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()

    def payload(self):
        with self.condition:
            return {
                "source": self.source, "run": self.run,
                "refresh_interval": self.interval, "collecting": self.collecting,
                "updated_at": self.updated_at, "error": self.error,
                "evaluation_iteration": self.evaluation_iteration, "data": self.snapshot,
            }

    def collect(self):
        while True:
            with self.condition:
                while not self.stopped and (delay := self.next_poll - time.monotonic()) > 0:
                    self.condition.wait(delay)
                if self.stopped:
                    return
                started = time.monotonic()
                self.collecting = True
                self.refresh_after = started + 5
            try:
                snapshot = self.fetch()
            except (OSError, ValueError, RuntimeError) as error:
                logging.warning("Collection failed (%s): %s", type(error).__name__, error)
                with self.condition:
                    self.error = "source_unreachable"
            else:
                with self.condition:
                    self.snapshot = snapshot
                    self.updated_at = time.time()
                    self.error = None
            finally:
                with self.condition:
                    self.collecting = False
                    self.next_poll = max(started + self.interval, time.monotonic() + 1)
                    self.condition.notify_all()


class DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, feed, replay_store=None, external_replay_roots=(), self_play_roots=(), **kwargs):
        self.feed = feed
        self.replay_store = replay_store
        self.external_replay_roots = external_replay_roots
        self.self_play_roots = self_play_roots
        super().__init__(*args, **kwargs)

    def reply(self, code, body, content_type, headers=()):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        if code not in (204, 304):
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def respond_json(self, code, data, etag=None):
        content_type = "application/json; charset=utf-8"
        headers = [("ETag", etag)] if etag is not None else []
        if etag is not None and self.headers.get("If-None-Match") == etag:
            self.reply(304, b"", content_type, headers)
            return
        body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        encodings = [item.strip() for item in self.headers.get("Accept-Encoding", "").split(",")]
        if len(body) > 4096 and "gzip" in encodings:
            body = gzip.compress(body, compresslevel=3)
            headers.append(("Content-Encoding", "gzip"))
        self.reply(code, body, content_type, headers)

    def respond_status(self, code):
        data = self.feed.payload()
        data["ui_revision"] = ui_revision()
        etag = None
        if code == 200:
            etag = '"{ui_revision}/{updated_at}/{collecting}/{error}"'.format_map(data)
        self.respond_json(code, data, etag)

    def local_request(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def respond_replay_reports(self):
        data = self.feed.payload()
        external = (data["data"] or {}).get("evaluations")
        if external is None:
            external = read_evaluations(ROOT, self.external_replay_roots)
        reports = []
        sources = (
            ("external", external, data["evaluation_iteration"]),
            ("selfplay", read_evaluations(ROOT, self.self_play_roots), None),
        )
        for kind, entries, legacy_iteration in sources:
            for report in entries:
                iteration = report.get("checkpoint_iteration")
                summary = report["summary"]
                histogram = summary.get("game_diagnostics", {}).get("game_plies_histogram", [])
                reports.append({
                    "path": report["path"], "players": report["players"], "kind": kind,
                    "iteration": legacy_iteration if iteration is None else iteration,
                    "completed_games": summary.get("completed_games"),
                    "longest_plies": max((item[0] for item in histogram), default=None),
                })
        self.respond_json(200, {"reports": reports})

    def respond_replay(self, path, query):
        if self.replay_store is None:
            self.respond_json(404, {"error": "replay_not_configured"})
            return
        try:
            args = parse_qs(query, strict_parsing=True, max_num_fields=3)
            if any(len(values) != 1 for values in args.values()):
                raise ValueError("repeated replay parameter")
            report, = args["report"]
            if path == "/api/replay/games":
                if set(args) != {"report"}:
                    raise ValueError("invalid game listing parameters")
                data = self.replay_store.games(report)
            else:
                if set(args) - {"report", "game", "view"}:
                    raise ValueError("invalid replay parameters")
                game, = args["game"]
                view, = args.get("view", ["a"])
                if view not in {"a", "b"} or not game.isascii() or not game.isdecimal():
                    raise ValueError("invalid replay selection")
                data = self.replay_store.replay(report, int(game), view)
        except ReplayNotFound:
            self.respond_json(404, {"error": "replay_not_found"})
        except (KeyError, ValueError):
            self.respond_json(400, {"error": "invalid_replay"})
        except (ImportError, OSError, RuntimeError) as error:
            logging.warning("Replay unavailable (%s): %s", type(error).__name__, error)
            self.respond_json(503, {"error": "replay_unavailable"})
        else:
            self.respond_json(200, data)

    def do_GET(self):
        if not self.local_request():
            self.send_error(403)
            return
        try:
            path = urlsplit(self.path)
        except ValueError:
            self.send_error(400)
            return
        if path.path == "/api/status":
            self.respond_status(200)
        elif path.path == "/api/replay/reports":
            self.respond_replay_reports()
        elif path.path in {"/api/replay/games", "/api/replay/game"}:
            self.respond_replay(path.path, path.query)
        elif path.path in ASSETS:
            name, content_type = ASSETS[path.path]
            self.reply(200, (ASSET_ROOT / name).read_bytes(), content_type)
        elif path.path == "/favicon.ico":
            self.reply(204, b"", "image/x-icon")
        else:
            self.send_error(404)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.local_request() or origin not in (None, f"http://{self.headers.get('Host')}"):
            self.send_error(403)
        elif self.path == "/api/refresh":
            self.feed.refresh()
            self.respond_status(202)
        else:
            self.send_error(404)

    def log_message(self, *_):
        pass  # Frequent cached polls do not need access logs.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="path to the training run")
    parser.add_argument("--remote-repo", help="remote repository path")
    parser.add_argument("--ssh-command", help="command prefix reaching the host, for example 'ssh gpu-host'")
    parser.add_argument("--inspire-state", type=Path, help="local capacity-watch state for the running Inspire job")
    parser.add_argument("--source-label", help="display name for the data source")
    parser.add_argument("--expected-iterations", type=int)
    parser.add_argument("--evaluation", action="append", type=Path, default=[],
                        help="explicit report or report directory under the local runs directory")
    parser.add_argument("--evaluation-iteration", type=int,
                        help="fallback checkpoint iteration for legacy reports lacking their own")
    parser.add_argument("--self-play-replay", type=Path, action="append", default=[],
                        help="self-play reports used for playback outside the engine comparison")
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if bool(args.remote_repo) != bool(args.ssh_command):
        parser.error("--remote-repo and --ssh-command must be supplied together")
    if args.inspire_state and (args.remote_repo or not args.inspire_state.is_file()):
        parser.error("--inspire-state requires an existing state file and is independent of the SSH source")
    if args.poll_seconds < 5:
        parser.error("--poll-seconds must be at least 5")
    if any(value is not None and value < 1 for value in (args.expected_iterations, args.evaluation_iteration)):
        parser.error("iteration numbers must be positive")
    options = dict(
        repo_root=ROOT, evaluation_roots=args.evaluation,
        history_limit=1000, expected_iterations=args.expected_iterations,
    )
    if args.inspire_state:
        from scripts.dashboard_inspire import load_inspire

        fetch = partial(load_inspire, args.inspire_state.resolve(), **options)
    elif args.remote_repo:
        fetch = partial(load_remote, shlex.split(args.ssh_command), args.remote_repo, args.run, **options)
    else:
        run = Path(args.run)
        if not run.is_dir():
            parser.error("run directory does not exist")
        fetch = partial(load_local, run, **options)
    source_label = "Inspire" if args.inspire_state else "远程" if args.remote_repo else "本地"
    feed = LiveFeed(fetch, args.poll_seconds, args.source_label or source_label,
                    Path(args.run).name, args.evaluation_iteration)
    handler = partial(DashboardHandler, feed=feed,
                      replay_store=ReplayStore(ROOT, [*args.evaluation, *args.self_play_replay]),
                      external_replay_roots=args.evaluation, self_play_roots=args.self_play_replay)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        worker = Thread(target=feed.collect, name="training-telemetry", daemon=True)
        worker.start()
        print(f"Jieqi dashboard http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            feed.stop()


if __name__ == "__main__":
    main()
