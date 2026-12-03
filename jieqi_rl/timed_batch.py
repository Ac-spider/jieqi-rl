"""Coalesce independent timed-search requests for an immutable model."""

from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from threading import Condition, Thread
from time import monotonic

from .selfplay import _BatchEvaluator


_BATCH_WAIT_SECONDS = 0.00075


@contextmanager
def batched_move_evaluator(model, device, max_rows):
    """Serve each lane's borrowed request until it can advance its native search."""
    if max_rows < 1:
        raise ValueError("Maximum batch rows must be positive")
    condition = Condition()
    pending = deque()
    closed = False
    failure = None

    def evaluate(request):
        if not 1 <= len(request) <= max_rows:
            raise ValueError(f"Search requests must contain between 1 and {max_rows} rows")
        reply = Future()
        with condition:
            if failure is not None:
                raise failure
            if closed:
                raise RuntimeError("Timed inference has closed")
            pending.append((request, reply, monotonic()))
            condition.notify()
        return reply.result()

    def next_batch():
        with condition:
            condition.wait_for(lambda: closed or pending)
            if not pending:
                return []
            deadline = pending[0][2] + _BATCH_WAIT_SECONDS
            batch = []
            rows = 0
            while rows < max_rows:
                if pending:
                    count = len(pending[0][0])
                    if rows + count > max_rows:
                        break
                    batch.append(pending.popleft())
                    rows += count
                else:
                    remaining = deadline - monotonic()
                    if closed or remaining <= 0:
                        break
                    condition.wait(remaining)
            return batch

    def run():
        nonlocal failure
        batch = []
        try:
            evaluator = _BatchEvaluator(device, max_rows, cuda_graphs=device.type == "cuda", graph_row_multiple=1,
                                        graph_legal_multiple=64, graph_cache_size=16)
            while batch := next_batch():
                predictions = evaluator.evaluate(model, [request for request, _, _ in batch])
                if len(predictions) != len(batch):
                    raise RuntimeError("Timed inference returned the wrong number of replies")
                for (_, reply, _), prediction in zip(batch, predictions, strict=True):
                    reply.set_result(prediction)
        except BaseException as error:
            with condition:
                failure = error
                outstanding = batch + list(pending)
                pending.clear()
            for _, reply, _ in outstanding:
                if not reply.done():
                    reply.set_exception(error)

    worker = Thread(target=run, name="timed-inference")
    worker.start()
    try:
        yield evaluate
    finally:
        with condition:
            closed = True
            condition.notify_all()
        worker.join()
