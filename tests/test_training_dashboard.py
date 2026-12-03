from functools import partial
import gzip
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from threading import Thread

from scripts.training_dashboard import DashboardHandler, LiveFeed


def test_failed_refresh_retains_last_good_snapshot():
    attempts = iter(({"health": {"latest_iteration": 8}}, OSError("offline")))

    def fetch():
        result = next(attempts)
        if isinstance(result, OSError):
            raise result
        return result

    feed = LiveFeed(fetch, 600, "gpu-host", "league", None)
    worker = Thread(target=feed.collect, daemon=True)
    worker.start()
    try:
        with feed.condition:
            assert feed.condition.wait_for(lambda: feed.snapshot is not None and not feed.collecting, timeout=2)
            first = feed.payload()
            assert first["data"] == {"health": {"latest_iteration": 8}}
            feed.refresh_after = 0
            feed.refresh()
            assert feed.condition.wait_for(lambda: feed.error is not None, timeout=2)
        second = feed.payload()
        assert second["data"] == first["data"]
        assert second["updated_at"] == first["updated_at"]
        assert second["error"] == "source_unreachable"
    finally:
        feed.stop()
        worker.join(timeout=2)


def test_http_routes_only_expose_dashboard_and_same_origin_refresh():
    feed = LiveFeed(lambda: {}, 15, "gpu-host", "test", None)
    handler = partial(DashboardHandler, feed=feed)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)

        def request(method, path, **headers):
            connection.request(method, path, headers=headers)
            response = connection.getresponse()
            return response.status, response.read()

        try:
            status, body = request("GET", "/api/status")
            assert status == 200
            assert json.loads(body)["source"] == "gpu-host"
            assert request("GET", "/")[0] == 200
            assert request("GET", "/replay")[0] == 200
            assert json.loads(request("GET", "/api/replay/reports")[1]) == {"reports": []}
            assert request("GET", "/api/replay/games?report=missing")[0] == 404
            assert request("GET", "/api/status", Host="untrusted.example")[0] == 403
            assert request("GET", "/runs/league/last.pt")[0] == 404
            assert request("POST", "/api/refresh", Origin="http://untrusted.example")[0] == 403
            origin = f"http://127.0.0.1:{server.server_port}"
            assert request("POST", "/api/refresh", Origin=origin)[0] == 202
        finally:
            connection.close()
            server.shutdown()
            worker.join(timeout=2)


def test_large_history_is_compressed_and_unmodified_status_requires_no_body():
    feed = LiveFeed(lambda: {}, 15, "gpu-host", "test", None)
    feed.snapshot = {"history": [{"iteration": i, "notes": "position" * 60} for i in range(1, 20)]}
    handler = partial(DashboardHandler, feed=feed)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
        try:
            connection.request("GET", "/api/status", headers={"Accept-Encoding": "gzip"})
            first = connection.getresponse()
            assert first.getheader("Content-Encoding") == "gzip"
            tag = first.getheader("ETag")
            status = json.loads(gzip.decompress(first.read()))
            assert status["ui_revision"].isdigit()
            assert status["data"]["history"][-1]["iteration"] == 19
            connection.request("GET", "/api/status", headers={"If-None-Match": tag})
            same = connection.getresponse()
            assert same.status == 304
            assert same.read() == b""
        finally:
            connection.close()
            server.shutdown()
            worker.join(timeout=2)
