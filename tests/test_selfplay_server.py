"""Exercise the streaming self-play worker with the native engine and a small CPU model."""

from dataclasses import asdict
from itertools import count
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from threading import Event, Thread, enumerate as active_threads
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jieqi_rl import jqe_data, selfplay
from jieqi_rl.fast_search import FastEngine, FastGame, SearchConfig
from jieqi_rl.game import Game, action_code
from jieqi_rl.model import ModelConfig, PolicyValueNet, encode_observation
from test_fast_search import _assert_encoding, _check_offsets


@pytest.fixture
def single_torch_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original)


def _small_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(441)
        return PolicyValueNet(ModelConfig.small()).eval()


def _save_checkpoint(path, model, step):
    with path.open("wb") as handle:
        torch.save({"model_config": asdict(model.config), "model": model.state_dict(), "step": step}, handle)


@pytest.fixture
def checkpoint(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    path = run / "last.pt"
    _save_checkpoint(path, _small_model(), 17)
    return path


def _worker_args(run, output):
    return [
        "--run", str(run), "--out", str(output), "--worker", "3", "--threads", "2",
        "--games-per-engine", "2", "--games-per-shard", "5", "--shards", "2",
        "--simulations", "5", "--candidates", "3", "--fast-simulations", "2",
        "--fast-candidates", "2", "--full-fraction", "0.5", "--opening-plies", "2",
        "--max-plies", "3", "--batch-size", "8", "--max-batch-rows", "16",
        "--batch-wait-ms", "1", "--device", "cpu", "--seed", "994",
    ]


def test_worker_accepts_compiled_pipeline_and_rejects_explicit_graph_capture(tmp_path, monkeypatch):
    settings = []
    monkeypatch.setattr(selfplay, "_run_worker", lambda args, _: settings.append(args))
    flags = [*_worker_args(tmp_path, tmp_path / "out"), "--device", "cuda", "--compile", "--inference-pipeline"]
    assert selfplay.main(flags) == 0
    assert settings[0].compile and settings[0].inference_pipeline
    with pytest.raises(SystemExit):
        selfplay.main([*flags, "--cuda-graphs"])


def test_adaptive_batching_requires_the_cuda_pipeline(tmp_path, monkeypatch):
    settings = []
    monkeypatch.setattr(selfplay, "_run_worker", lambda args, _: settings.append(args))
    flags = [*_worker_args(tmp_path, tmp_path / "out"), "--adaptive-batching", "--device", "cuda"]
    with pytest.raises(SystemExit):
        selfplay.main(flags)
    assert selfplay.main([*flags, "--inference-pipeline"]) == 0
    assert settings[0].adaptive_batching


def test_adaptive_pipeline_uses_available_lanes_and_delivers_the_original_checkpoint(monkeypatch):
    first = selfplay._Checkpoint((1, 2, 3), 10, "first", 100)
    second = selfplay._Checkpoint((4, 2, 3), 11, "second", 200)
    state = selfplay._WorkerState(1)
    args = SimpleNamespace(inference_pipeline=True, adaptive_batching=True, max_batch_rows=11,
                           compile=False, cuda_graphs=False, graph_row_multiple=16,
                           graph_legal_multiple=8, graph_cache_size=2, threads=6, batch_wait_ms=30_000)
    server = selfplay._InferenceServer(state, first, torch.device("cuda"), args)
    clock = selfplay.time.monotonic()
    requests = [[lane] * 2 for lane in range(6)]
    works = [selfplay._InferenceRequest(request, clock) for request in requests]
    server.pending.extend(works)
    batches = []
    completed = []
    final_batch_finished = Event()

    class Evaluator:
        def __init__(self, *args, **kwargs):
            self.queries = [0, 0]

        def submit(self, model, requests):
            index = len(batches)
            if index == 0:
                server.offer_checkpoint(second)
            batches.append((model, requests))
            return index, len(requests)

        def ready(self, submitted):
            index, _ = submitted
            self.queries[index] += 1
            return self.queries[index] >= 2 + index

        def finish(self, submitted):
            index, count = submitted
            completed.append(index)
            if index == 1:
                final_batch_finished.set()
            return [(np.zeros((2, 1)), np.zeros(2)) for _ in range(count)]

    monkeypatch.setattr(selfplay, "_BatchEvaluator", Evaluator)
    thread = Thread(target=state.run, args=(server.serve,))
    thread.start()
    try:
        # The last batch has no waiting successor and must still complete promptly.
        assert final_batch_finished.wait(2)
    finally:
        state.close()
        thread.join(timeout=2)
    assert not thread.is_alive()
    assert state.error is None
    assert batches == [("first", requests[:5]), ("second", requests[5:])]
    assert completed == [0, 1]
    assert [work.reply[2] for work in works] == [0] * 5 + [1]
    assert server.labels == [(10, 100), (11, 200)]
    assert (server.stats().rows, server.stats().requests) == (12, 6)


def test_batch_row_cap_keeps_older_requests_ahead_of_smaller_requests():
    state = selfplay._WorkerState(1)
    checkpoint = selfplay._Checkpoint((1, 2, 3), 10, None)
    args = SimpleNamespace(max_batch_rows=4, batch_wait_ms=5)
    server = selfplay._InferenceServer(state, checkpoint, torch.device("cuda"), args)
    arrived = selfplay.time.monotonic()
    works = [selfplay._InferenceRequest([None] * rows, arrived) for rows in (3, 2, 1)]
    server.pending.extend(works)

    first, rows, _, _ = server._next_batch(3, ready=lambda: True)
    assert (first, rows) == (works[:1], 3)
    second, rows, _, _ = server._next_batch(3, ready=lambda: True)
    assert (second, rows) == (works[1:], 3)


def test_merged_predictions_preserve_each_requests_packed_order(single_torch_thread):
    device = torch.device("cpu")
    model = _small_model()
    # The small model's default outcome readout is zero. Make the comparison sensitive to the WDL head.
    with torch.no_grad():
        model.outcome[-1].weight.copy_(model.value[-1].weight)
        model.outcome[-1].bias.copy_(torch.tensor([0.5, 0.0, -0.25]))
    with FastGame(3) as initial, FastGame(127) as shallow, FastGame(0) as long, \
            FastEngine(capacity=2, selfplay=False) as first, FastEngine(capacity=1, selfplay=False) as second:
        shallow.step(action_code("b2b9"))
        rng = Random(14)
        for _ in range(72):
            long.step(rng.choice(long.legal_actions))
        first.add_search(initial)
        first.add_search(shallow)
        second.add_search(long)
        requests = [first.request(), second.request()]
        assert [len(request) for request in requests] == [2, 1]
        assert sorted(np.concatenate([request.history_counts for request in requests])) == [0, 1, 64]
        widths = [request.legal_actions.shape[1] for request in requests]
        assert widths[0] != widths[1]
        expected = [selfplay.encoded_search_predictions(model, request, device) for request in requests]
        assert np.any(expected[0][1] != 0)
        calls = []
        hook = model.register_forward_pre_hook(lambda _, args: calls.append(tuple(args[0].legal_actions.shape)))
        try:
            evaluator = selfplay._BatchEvaluator(device, max_batch_rows=8)
            actual = evaluator.evaluate(model, requests)
        finally:
            hook.remove()
        assert calls == [(3, max(widths))]
        for predictions, baseline in zip(actual, expected, strict=True):
            for tensor, reference in zip(predictions, baseline, strict=True):
                assert tensor.dtype == np.float32
                np.testing.assert_allclose(tensor, reference, rtol=2e-5, atol=2e-6)


def _read_replayable_shard(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {name: data[name] for name in data.files if name != "meta"}
    assert meta["format"] == "selfplay-1"
    positions, games = len(arrays["board"]), len(arrays["game_seed"])
    assert len(arrays["legal"]) == len(arrays["policy"])
    _check_offsets(arrays["history"], arrays["history_offsets"], positions, allow_empty=True)
    _check_offsets(arrays["legal"], arrays["legal_offsets"], positions)
    _check_offsets(arrays["game_actions"], arrays["game_action_offsets"], games)
    np.testing.assert_array_equal(
        arrays["result"], arrays["game_outcome"][arrays["game"]] * np.where(arrays["black_to_move"], -1, 1),
    )
    for game_id, seed in enumerate(arrays["game_seed"]):
        indices = np.flatnonzero(arrays["game"] == game_id)
        indices = indices[np.argsort(arrays["ply"][indices])]
        start, stop = arrays["game_action_offsets"][game_id:game_id + 2]
        assert arrays["ply"][indices].tolist() == list(range(stop - start))
        with Game(int(seed)) as replay:
            for index, action in zip(indices, arrays["game_actions"][start:stop], strict=True):
                row = jqe_data.observation_at(arrays, index)
                _assert_encoding(row, encode_observation(replay.observe()))
                lo, hi = arrays["legal_offsets"][index:index + 2]
                policy = arrays["policy"][lo:hi].astype(np.float32)
                assert np.all(np.isfinite(policy)) and np.all(policy >= 0)
                assert policy.sum() == pytest.approx(1, abs=0.001)
                assert action == arrays["selected"][index] and action in row.legal_actions
                replay.step(int(action))
            assert arrays["game_capped"][game_id] == (replay.outcome is None)
            assert arrays["game_outcome"][game_id] == (replay.outcome or 0)
    steps = arrays["checkpoint_step"]
    assert steps.shape == (positions,) and steps.dtype == np.int32
    assert (meta["checkpoint_step_min"], meta["checkpoint_step_max"]) == (steps.min(), steps.max())
    return meta, arrays


def test_lanes_refill_across_shards_and_resume_numbering(checkpoint, tmp_path, monkeypatch, capsys,
                                                       single_torch_thread):
    engines = []

    class CountingEngine(FastEngine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.started = 0
            engines.append(self)

        def add_game(self, *args, **kwargs):
            game_id = super().add_game(*args, **kwargs)
            self.started += 1
            return game_id

    monkeypatch.setattr(selfplay, "FastEngine", CountingEngine)
    out = tmp_path / "out"
    args = _worker_args(checkpoint.parent, out)
    assert selfplay.main(args) == 0
    assert len(engines) == 2
    assert all(engine.started > engine.capacity == 2 for engine in engines)
    assert selfplay.main([*args, "--shards", "1"]) == 0

    metrics = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [entry["shard"] for entry in metrics] == [0, 1, 2]
    assert all(entry["games"] == 5 and entry["positions"] == 15 for entry in metrics)
    assert all(entry["positions_per_second"] > 0 and entry["simulations_per_second"] > 0 for entry in metrics)
    assert metrics[0]["batches_per_second"] > 0
    for entry in metrics:
        assert 0 <= entry["mean_batch_rows"] <= 16
        assert entry["batches_per_second"] >= 0 and entry["mean_inference_ms"] >= 0
        assert 0 <= entry["lane_wait_fraction"] <= 1
        assert (entry["red"], entry["black"], entry["draws"], entry["capped"]) == (0, 0, 5, 5)
        assert (entry["checkpoint_step_min"], entry["checkpoint_step_max"]) == (17, 17)
    shards = sorted(out.glob("worker-003/shard-*.npz"))
    assert [path.name for path in shards] == [f"shard-{shard:06d}.npz" for shard in range(3)]
    assert not list(out.rglob("*.partial"))
    seeds = set()
    for path in shards:
        meta, arrays = _read_replayable_shard(path)
        assert meta["checkpoint_step"] == 17
        assert (meta["compile"], meta["cuda_graphs"], meta["inference_pipeline"]) == (False, False, False)
        assert len(arrays["game_seed"]) == 5
        assert np.all(arrays["checkpoint_step"] == 17)
        seeds.update(map(int, arrays["game_seed"]))
    assert len(seeds) == 15


def test_checkpoint_reload_labels_root_when_leaves_use_the_replacement(checkpoint, tmp_path, monkeypatch,
                                                                  single_torch_thread):
    replacement = checkpoint.with_name("replacement.pt")
    model = _small_model()
    with torch.no_grad():
        model.outcome[-1].bias[0] = 2
    _save_checkpoint(replacement, model, 22)
    initial = checkpoint.stat()
    os.utime(replacement, ns=(initial.st_atime_ns, initial.st_mtime_ns))
    assert replacement.stat().st_size == initial.st_size
    assert replacement.stat().st_mtime_ns == initial.st_mtime_ns

    offered = Event()
    calls = []
    offer_checkpoint = selfplay._InferenceServer.offer_checkpoint
    forward = PolicyValueNet.forward

    def observe_offer(server, loaded):
        offer_checkpoint(server, loaded)
        if loaded.step == 22:
            offered.set()

    def swap_after_first_root(network, batch, **kwargs):
        step = 22 if network.outcome[-1].bias[0].item() else 17
        calls.append((int(batch.history_valid.sum()), step))
        if len(calls) == 1:
            os.replace(replacement, checkpoint)
            assert offered.wait(10), "The replacement was never offered while inference was active"
        return forward(network, batch, **kwargs)

    monkeypatch.setattr(selfplay._InferenceServer, "offer_checkpoint", observe_offer)
    monkeypatch.setattr(PolicyValueNet, "forward", swap_after_first_root)
    out = tmp_path / "out"
    assert selfplay.main([
        *_worker_args(checkpoint.parent, out), "--threads", "1", "--games-per-engine", "1",
        "--games-per-shard", "1", "--shards", "1", "--simulations", "1", "--candidates", "1",
        "--full-fraction", "1", "--reload-seconds", "0.01",
    ]) == 0
    assert calls[:3] == [(0, 17), (1, 22), (1, 22)]
    path, = out.glob("worker-003/shard-*.npz")
    _, arrays = _read_replayable_shard(path)
    assert arrays["checkpoint_step"].tolist() == [17, 22, 22]


def test_split_native_roots_keep_individual_steps_and_refill_before_the_next_round():
    config = SearchConfig(simulations=1, candidates=1, max_plies=2)
    with FastEngine(config, capacity=2, request_capacity=1, streaming=True) as engine:
        def answer(ply, step):
            request = engine.request()
            assert request.history_counts.tolist() == [ply]
            engine.respond(np.zeros(request.legal_actions.shape, np.float32), np.zeros(1, np.float32),
                           checkpoint_step=step)

        first = engine.add_game(3)
        answer(0, 10)
        second = engine.add_game(127)
        answer(1, 90)

        # Both roots belong to the same round, but the one-row request cap makes
        # it possible for a checkpoint swap to fall between their evaluations.
        answer(1, 20)
        answer(0, 21)
        answer(2, 90)
        answer(1, 90)
        assert len(engine.request()) == 0
        positions, games = engine.harvest()
        assert [game.game_id for game in games] == [first]
        assert {(position.game_id, position.ply): position.checkpoint_step for position in positions} == {
            (first, 0): 10, (first, 1): 20, (second, 0): 21,
        }

        engine.add_game(692)
        assert engine.active_games == 2
        answer(1, 30)
        answer(0, 31)


def _run_fault_scenario(where, checkpoint):
    """Run in a child process so a shutdown regression can be killed by the outer test."""
    original = RuntimeError(f"{where} failure")
    forward_entered = Event()
    lane_failed = Event()
    lane_numbers = count()
    forward = PolicyValueNet.forward

    class BrokenLane(FastEngine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.lane = next(lane_numbers)

        def request(self):
            if self.lane == 1:
                assert forward_entered.wait(10), "The other lane never entered inference"
                lane_failed.set()
                raise original
            return super().request()

    def fail_while_lanes_wait(network, batch, **kwargs):
        if where == "server":
            assert len(batch.board) == 2, "Both lanes must be waiting for the server response"
            raise original
        forward_entered.set()
        assert lane_failed.wait(10), "The other lane never failed"
        return forward(network, batch, **kwargs)

    threads_before = set(active_threads())
    with pytest.MonkeyPatch.context() as patch, pytest.raises(RuntimeError) as raised:
        if where == "lane":
            patch.setattr(selfplay, "FastEngine", BrokenLane)
        patch.setattr(PolicyValueNet, "forward", fail_while_lanes_wait)
        selfplay.main([
            *_worker_args(checkpoint.parent, checkpoint.parent / "out"), "--games-per-engine", "1",
            "--batch-size", "2", "--max-batch-rows", "2",
            "--batch-wait-ms", "1000" if where == "server" else "1",
        ])
    assert raised.value is original
    assert set(active_threads()) == threads_before


@pytest.mark.parametrize("where", ["lane", "server"])
def test_fault_stops_worker_and_propagates_original_error(where, checkpoint):
    process = subprocess.run([
        sys.executable, "-c",
        "import sys; from pathlib import Path; sys.path.insert(0, 'tests'); "
        "from test_selfplay_server import _run_fault_scenario; _run_fault_scenario(sys.argv[1], Path(sys.argv[2]))",
        where, str(checkpoint),
    ], cwd=Path(__file__).resolve().parents[1], timeout=30, capture_output=True, text=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    assert process.returncode == 0, process.stderr
