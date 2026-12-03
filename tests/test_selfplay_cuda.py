"""CUDA coverage for self-play graph replay and overlapped inference."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from jieqi_rl import selfplay
from jieqi_rl.fast_search import EncodedBatch, _RowBuffer
from jieqi_rl.model import ACTIONS, HISTORY_LENGTH, ModelConfig, PolicyValueNet, SQUARES
from test_selfplay_server import _read_replayable_shard, _worker_args, checkpoint


@pytest.fixture(autouse=True)
def require_cuda_bf16():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires CUDA with native bfloat16 support")


def _request(seed, rows, width):
    rng = np.random.default_rng(seed)
    source = _RowBuffer(rows)
    source.board[:] = rng.integers(0, 27, source.board.shape, dtype=np.uint8)
    source.global_features[:] = rng.random(source.global_features.shape, dtype=np.float32)
    source.black_to_move[:] = np.resize([False, True], rows)
    source.history_counts[:] = np.resize([0, 1, HISTORY_LENGTH - 1, HISTORY_LENGTH, 12], rows)
    for field, upper in enumerate((SQUARES, SQUARES, 2, 8, 9, 2)):
        column = source.history[:, :, field]
        column[:] = rng.integers(0, upper, column.shape, dtype=np.uint8)
        for row, count in enumerate(source.history_counts):
            column[row, count:] = upper - 1
    source.legal_counts[:] = width - np.arange(rows) % 5
    source.legal.fill(ACTIONS)
    for row, count in enumerate(source.legal_counts):
        source.legal[row, :count] = rng.choice(ACTIONS, size=count, replace=False)
    return EncodedBatch(source, rows)


def _requests(seed, rows=19, width=47):
    return [_request(seed, 8, 37), _request(seed + 1, rows - 8, width)]


@pytest.fixture
def cuda_model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(225)
        model = PolicyValueNet(ModelConfig(
            width=64, layers=2, heads=1, ffn_width=128,
            history_width=32, history_heads=1, action_width=32,
        )).eval()
        with torch.no_grad():
            model.outcome[-1].weight.normal_(std=0.1)
            model.outcome[-1].bias.copy_(torch.tensor([0.35, 0.1, -0.25]))
    return model.to("cuda")


def _assert_matches(actual, expected, requests, *, rtol=0, atol=0):
    for (logits, values), (ref_logits, ref_values), request in zip(actual, expected, requests, strict=True):
        assert logits.dtype == values.dtype == np.float32
        assert logits.shape == request.legal_actions.shape
        assert values.shape == (len(request),)
        padding = request.legal_actions == ACTIONS
        np.testing.assert_array_equal(np.isneginf(logits), padding)
        assert np.isfinite(logits[~padding]).all() and np.isfinite(values).all()
        np.testing.assert_allclose(logits[~padding], ref_logits[~padding], rtol=rtol, atol=atol)
        np.testing.assert_allclose(values, ref_values, rtol=rtol, atol=atol)


def _graph_reference(eager, model, requests, rows, width):
    # Keep the matmul shapes identical to graph replay. The extra rows are independent games.
    extra = _request(901, rows - sum(map(len, requests)), width)
    reference = eager.evaluate(model, [*requests, extra])[:-1]
    # An independently encoded, unpadded request can select different BF16 kernels on CUDA.
    direct = [selfplay.encoded_search_predictions(model, request, "cuda") for request in requests]
    _assert_matches(reference, direct, requests, rtol=0.016, atol=torch.finfo(torch.bfloat16).eps)
    return reference


def _watch_replays(monkeypatch):
    replays = []
    replay = torch.cuda.CUDAGraph.replay

    def record(graph):
        replays.append(id(graph))
        replay(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", record)
    return replays


def _replacement(model):
    replacement = deepcopy(model)
    with torch.no_grad():
        replacement.outcome[-1].bias[0] += 1.5
    return replacement


def test_cuda_graphs_update_inputs_and_model(cuda_model, monkeypatch):
    replays = _watch_replays(monkeypatch)
    eager = selfplay._BatchEvaluator("cuda", max_batch_rows=30)
    graphs = selfplay._BatchEvaluator(
        "cuda", max_batch_rows=30, cuda_graphs=True, graph_row_multiple=16, graph_cache_size=2,
    )
    # All requests hit the same bucket. Its row count is clipped at the nonmultiple cap.
    for index in range(5):
        requests = _requests(2 * index, rows=17 + index, width=45 + index % 3)
        expected = _graph_reference(eager, cuda_model, requests, 30, 48)
        actual = graphs.evaluate(cuda_model, requests)
        _assert_matches(actual, expected, requests)
    assert len(replays) >= 2
    assert len(set(replays)) == 1
    assert np.any(np.abs(actual[0][1]) > 0.01)
    retained = [(logits.copy(), values.copy()) for logits, values in actual]

    replacement = _replacement(cuda_model)
    expected = _graph_reference(eager, replacement, requests, 30, 48)
    assert np.min(expected[0][1] - actual[0][1]) > 0.1
    replay_count = len(replays)
    for _ in range(5):
        _assert_matches(graphs.evaluate(replacement, requests), expected, requests)
    assert len(replays) > replay_count
    for (logits, values), (old_logits, old_values) in zip(actual, retained, strict=True):
        np.testing.assert_array_equal(logits, old_logits)
        np.testing.assert_array_equal(values, old_values)


@pytest.mark.parametrize("cuda_graphs", [False, True])
def test_cuda_pipeline_keeps_inflight_inputs_and_returned_outputs_separate(cuda_model, cuda_graphs, monkeypatch):
    replays = _watch_replays(monkeypatch)
    eager = selfplay._BatchEvaluator("cuda", max_batch_rows=32)
    pipeline = selfplay._BatchEvaluator(
        "cuda", max_batch_rows=32, cuda_graphs=cuda_graphs,
        graph_row_multiple=16, graph_cache_size=2, pipeline=True,
    )
    batches = [_requests(34), _requests(47, rows=24, width=45), _requests(74, rows=18, width=46)]
    def reference(model, requests):
        if cuda_graphs:
            return _graph_reference(eager, model, requests, 32, 48)
        return eager.evaluate(model, requests)

    expected = [reference(cuda_model, requests) for requests in batches]
    replacement = _replacement(cuda_model)
    new_requests = _requests(83, rows=23, width=45)
    new_expected = reference(replacement, new_requests)
    if cuda_graphs:
        for _ in range(5):
            pipeline.evaluate(cuda_model, batches[0])
    replay_count = len(replays)

    first = pipeline.submit(cuda_model, batches[0])
    second = pipeline.submit(cuda_model, batches[1])
    first_reply = pipeline.finish(first)
    _assert_matches(first_reply, expected[0], batches[0])
    retained = [(logits.copy(), values.copy()) for logits, values in first_reply]
    third = pipeline.submit(cuda_model, batches[2])
    _assert_matches(pipeline.finish(second), expected[1], batches[1])
    if cuda_graphs:
        assert len(replays) - replay_count == len(batches)
        assert len(set(replays[replay_count:])) == 1
    fourth = pipeline.submit(replacement, new_requests)
    _assert_matches(pipeline.finish(third), expected[2], batches[2])
    _assert_matches(pipeline.finish(fourth), new_expected, new_requests)
    for (logits, values), (old_logits, old_values) in zip(first_reply, retained, strict=True):
        np.testing.assert_array_equal(logits, old_logits)
        np.testing.assert_array_equal(values, old_values)


def test_compiled_pipeline_uses_actual_shapes_and_handles_model_replacement(cuda_model, monkeypatch):
    shapes = []

    def compile_forward(forward, *, dynamic):
        assert dynamic

        def checked(model, batch):
            shapes.append(tuple(batch.legal_actions.shape))
            return forward(model, batch)

        return checked

    monkeypatch.setattr(torch, "compile", compile_forward)
    pipeline = selfplay._BatchEvaluator("cuda", max_batch_rows=48, compile_model=True, pipeline=True)
    eager = selfplay._BatchEvaluator("cuda", max_batch_rows=48)
    new_model = _replacement(cuda_model)
    a, b = _requests(12, rows=19, width=45), _requests(29, rows=25, width=51)
    first = pipeline.submit(cuda_model, a)
    second = pipeline.submit(new_model, b)
    assert shapes == [(19, 45), (25, 51)]
    _assert_matches(pipeline.finish(first), eager.evaluate(cuda_model, a), a)
    _assert_matches(pipeline.finish(second), eager.evaluate(new_model, b), b)


def test_cuda_worker_writes_replayable_shard_with_optimized_inference(checkpoint, tmp_path):
    out = tmp_path / "cuda_out"
    assert selfplay.main([
        *_worker_args(checkpoint.parent, out), "--device", "cuda", "--threads", "4", "--shards", "1",
        "--cuda-graphs", "--graph-row-multiple", "8", "--graph-cache-size", "2", "--inference-pipeline",
    ]) == 0
    path, = out.glob("worker-003/shard-*.npz")
    meta, arrays = _read_replayable_shard(path)
    assert meta["checkpoint_step"] == 17
    assert len(arrays["checkpoint_step"]) == 15
    assert np.all(arrays["checkpoint_step"] == 17)
