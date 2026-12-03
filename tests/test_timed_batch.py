from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from jieqi_rl import timed_batch


def test_timed_batch_preserves_per_lane_replies(monkeypatch):
    batches = []

    class Evaluator:
        def __init__(self, *args, **kwargs):
            pass

        def evaluate(self, model, requests):
            batches.append(requests)
            return [tuple(value * 2 for value in request) for request in requests]

    monkeypatch.setattr(timed_batch, "_BatchEvaluator", Evaluator)
    monkeypatch.setattr(timed_batch, "_BATCH_WAIT_SECONDS", 1.0)
    with timed_batch.batched_move_evaluator(None, torch.device("cpu"), 4) as evaluate:
        with ThreadPoolExecutor(max_workers=2) as lanes:
            first = lanes.submit(evaluate, (1, 2))
            second = lanes.submit(evaluate, (3, 4))
            assert first.result(timeout=2) == (2, 4)
            assert second.result(timeout=2) == (6, 8)
        with pytest.raises(ValueError, match="between 1 and 4"):
            evaluate((1, 2, 3, 4, 5))

    assert len(batches) == 1
    assert sorted(batches[0]) == [(1, 2), (3, 4)]
    with pytest.raises(RuntimeError, match="has closed"):
        evaluate((1,))


def test_timed_batch_inference_error_reaches_all_lanes(monkeypatch):
    class Evaluator:
        def __init__(self, *args, **kwargs):
            pass

        def evaluate(self, model, requests):
            raise RuntimeError("inference failed")

    monkeypatch.setattr(timed_batch, "_BatchEvaluator", Evaluator)
    monkeypatch.setattr(timed_batch, "_BATCH_WAIT_SECONDS", 1.0)
    with timed_batch.batched_move_evaluator(None, torch.device("cpu"), 2) as evaluate:
        with ThreadPoolExecutor(max_workers=2) as lanes:
            submitted = [lanes.submit(evaluate, (i,)) for i in range(2)]
            for reply in submitted:
                with pytest.raises(RuntimeError, match="inference failed"):
                    reply.result(timeout=2)
        with pytest.raises(RuntimeError, match="inference failed"):
            evaluate((0,))
