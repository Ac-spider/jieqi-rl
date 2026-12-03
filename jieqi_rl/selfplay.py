"""Stream complete native self-play games through one batched inference server.

Each position records the checkpoint step and the weight digest (``actor_id``) of
its root evaluation. Later leaf evaluations in the same search can use a newer
checkpoint. Steps restart in every run, so only the digest identifies an actor.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import operator
import os
from pathlib import Path
from threading import Condition, Event, Thread
import time

import numpy as np
import torch

from .fast_search import (
    POLICY_TARGET_VERSION, EncodedBatch, FastEngine, FinishedGame, PlayedPosition, SearchConfig, _MAX_LEGAL,
)
from .game import EVENT_BYTES
from .jqe_data import _offsets
from .model import (
    ACTIONS, GLOBAL_FEATURES, HISTORY_LENGTH, SQUARES, ModelConfig, ModelInput, PolicyValueNet,
    expected_outcome, load_policy_state,
)
from .search_graphs import GraphAdmission, GraphStats

FORMAT = "selfplay-1"
_HISTORY_COLUMNS = np.arange(HISTORY_LENGTH)
_UNKNOWN_STEP = -1


def _predict(model: PolicyValueNet, batch: ModelInput) -> torch.Tensor:
    device_type = batch.board.device.type
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
        moves, _, wdl = model(batch, include_outcome=True, packed_policy=True)
    return torch.cat((moves.float(), expected_outcome(wdl)[:, None]), dim=1)


@torch.inference_mode()
def encoded_search_predictions(
    model: PolicyValueNet, request: EncodedBatch, device: torch.device | str,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate one native request with the same packed policy and WDL heads as Actor."""
    device = torch.device(device)
    relative = _HISTORY_COLUMNS - (HISTORY_LENGTH - request.history_counts[:, None])
    valid = relative >= 0
    history = request.history[np.arange(len(request))[:, None], relative.clip(min=0)]
    history[~valid] = 0

    def tensor(array: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.from_numpy(array).to(device=device, dtype=dtype)

    batch = ModelInput(
        tensor(request.board, torch.long), tensor(request.global_features), tensor(history, torch.long),
        tensor(valid), tensor(request.black_to_move, torch.bool), tensor(request.legal_actions, torch.long),
    )
    packed = _predict(model, batch).cpu().numpy()
    return packed[:, :-1], packed[:, -1]


def _bucket(size: int, limit: int) -> int:
    return min(limit, max(32, 1 << (size - 1).bit_length()))


class _StagingBuffers:
    def __init__(self, max_batch_rows: int, cuda: bool, copy_device: torch.device | None):
        def host(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, pin_memory=cuda)

        self.fields = (
            ("board", host((max_batch_rows, SQUARES), torch.uint8)),
            ("global_features", host((max_batch_rows, GLOBAL_FEATURES), torch.float32)),
            ("history", host((max_batch_rows, HISTORY_LENGTH, EVENT_BYTES), torch.uint8)),
            ("history_counts", host((max_batch_rows,), torch.int16)),
            ("black_to_move", host((max_batch_rows,), torch.bool)),
        )
        self.legal = host((max_batch_rows * _MAX_LEGAL,), torch.int16)
        self.output = host((max_batch_rows * (_MAX_LEGAL + 1),), torch.float32) if cuda else None
        self.device_inputs = (
            tuple(torch.empty_like(buffer, device=copy_device) for _, buffer in self.fields)
            + (torch.empty_like(self.legal, device=copy_device),)
        ) if copy_device is not None else None

    def stage(
        self, requests: Sequence[EncodedBatch], row_count: int, rows: int, width: int,
    ) -> tuple[tuple[torch.Tensor, ...], list[tuple[int, int, int]]]:
        fields = [(name, buffer[:rows]) for name, buffer in self.fields]
        host_views = [(name, buffer.numpy()) for name, buffer in fields]
        legal = self.legal[:rows * width].view(rows, width)
        legal_view = legal.numpy()
        slices = []
        first = 0
        for request in requests:
            last = first + len(request)
            request_width = request.legal_actions.shape[1]
            for name, view in host_views:
                view[first:last] = getattr(request, name)
            legal_view[first:last, :request_width] = request.legal_actions
            legal_view[first:last, request_width:] = ACTIONS
            slices.append((first, last, request_width))
            first = last
        if row_count < rows:
            for _, view in host_views:
                view[row_count:] = 0
            legal_view[row_count:] = ACTIONS

        return tuple(buffer for _, buffer in fields) + (legal,), slices


def _fine_bucket(size: int, multiple: int, limit: int) -> int:
    return min(limit, ((size + multiple - 1) // multiple) * multiple)


@dataclass(slots=True)
class _CapturedForward:
    graph: torch.cuda.CUDAGraph
    inputs: tuple[torch.Tensor, ...]
    output: torch.Tensor


@dataclass(slots=True)
class _SubmittedBatch:
    slot: int
    slices: list[tuple[int, int, int]]
    rows: int
    output: torch.Tensor
    # Keep storage used by side streams and captured graphs alive until the reply completes.
    model: PolicyValueNet
    inputs: tuple[torch.Tensor, ...]
    packed: torch.Tensor
    captured: _CapturedForward | None


class _BatchEvaluator:
    """Stage compact inputs and return independent, strided packed output slices."""

    def __init__(
        self, device: torch.device | str, max_batch_rows: int, compile_model: bool = False, *,
        cuda_graphs: bool = False, graph_row_multiple: int = 16, graph_legal_multiple: int = 8, graph_cache_size: int = 2,
        pipeline: bool = False, graph_log_stats: bool = False,
    ):
        self.device = torch.device(device)
        self.max_batch_rows = max_batch_rows
        # The pipelined evaluator compiles one dynamic forward for the actual row and move counts.
        # Rounding a nearly full lane up to the next power of two also pads its expensive transformer forward.
        self.bucket_compiled_inputs = compile_model and not pipeline
        self.predict = torch.compile(_predict, dynamic=True) if compile_model else _predict
        self.cuda = self.device.type == "cuda"
        self.history_columns = torch.arange(HISTORY_LENGTH, device=self.device)
        self.cuda_graphs = cuda_graphs
        self.graph_row_multiple = graph_row_multiple
        self.graph_legal_multiple = graph_legal_multiple
        self.captures: OrderedDict[tuple[int, int], _CapturedForward] = OrderedDict()
        self.graph_admission = GraphAdmission(graph_cache_size)
        self.graph_stats = GraphStats() if cuda_graphs and graph_log_stats else None
        self.graph_model: PolicyValueNet | None = None
        self.buffers = [
            _StagingBuffers(max_batch_rows, self.cuda, self.device if pipeline else None)
            for _ in range(2 if pipeline else 1)
        ]
        self.free_slots = deque(range(len(self.buffers)))
        self.compute_stream = torch.cuda.Stream(device=self.device) if cuda_graphs or pipeline else None
        self.copy_streams = [torch.cuda.Stream(device=self.device) for _ in self.buffers] if pipeline else []
        self.done = [torch.cuda.Event() for _ in self.buffers] if self.compute_stream is not None else []
        if self.compute_stream is not None:
            initial = torch.cuda.current_stream(self.device)
            self.compute_stream.wait_stream(initial)
            for stream in self.copy_streams:
                stream.wait_stream(initial)

    def _forward(self, model: PolicyValueNet, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
        board, features, history, counts, black, actions = inputs
        relative = self.history_columns - (HISTORY_LENGTH - counts[:, None])
        valid = relative >= 0
        indexes = relative.clamp_min_(0).unsqueeze(-1).expand(-1, -1, EVENT_BYTES)
        history = history.gather(1, indexes).masked_fill_(~valid.unsqueeze(-1), 0)
        batch = ModelInput(board.int(), features, history.int(), valid, black, actions.long())
        return self.predict(model, batch)

    def clear_graphs(self) -> None:
        self.captures.clear()
        self.graph_admission.clear()
        self.graph_model = None

    def _capture_or_forward(
        self, model: PolicyValueNet, inputs: tuple[torch.Tensor, ...], shape: tuple[int, int],
    ) -> tuple[torch.Tensor, _CapturedForward | None]:
        admit, victim = self.graph_admission.admit(shape, self.captures)
        if not admit:
            return self._forward(model, inputs), None
        if victim is not None:
            del self.captures[victim]
            if self.graph_stats is not None:
                self.graph_stats.graph_evictions += 1
        started = time.perf_counter() if self.graph_stats is not None else 0.0
        if self.copy_streams:
            # Both staging slots can feed this graph. Capture independent addresses.
            inputs = tuple(tensor.clone() for tensor in inputs)
        # Keep independent pools because requests can visit buckets in any order.
        graph = torch.cuda.CUDAGraph()
        # The background checkpoint loader can transfer unrelated tensors.
        with torch.cuda.graph(graph, stream=self.compute_stream, capture_error_mode="thread_local"):
            output = self._forward(model, inputs)
        captured = _CapturedForward(graph, inputs, output)
        self.captures[shape] = captured
        if self.graph_stats is not None:
            self.graph_stats.graph_captures += 1
            self.graph_stats.graph_capture_ms += 1000 * (time.perf_counter() - started)
        graph.replay()
        return output, captured

    @torch.inference_mode()
    def submit(self, model: PolicyValueNet, requests: Sequence[EncodedBatch]) -> _SubmittedBatch:
        row_count = sum(map(len, requests))
        width = max(request.legal_actions.shape[1] for request in requests)
        rows = row_count
        if self.bucket_compiled_inputs:
            rows = _bucket(rows, self.max_batch_rows)
            width = _bucket(width, _MAX_LEGAL)
        elif self.cuda_graphs:
            rows = _fine_bucket(rows, self.graph_row_multiple, self.max_batch_rows)
            width = _fine_bucket(width, self.graph_legal_multiple, _MAX_LEGAL)
            if model is not self.graph_model:
                self.clear_graphs()
                self.graph_model = model
                if self.graph_stats is not None:
                    self.graph_stats.graph_checkpoints += 1
        shape = rows, width
        captured = self.captures.get(shape)
        if self.cuda_graphs:
            self.graph_admission.record(shape)
        hit = captured is not None

        slot = self.free_slots.popleft()
        buffers = self.buffers[slot]
        host_inputs, slices = buffers.stage(requests, row_count, rows, width)
        caller = torch.cuda.current_stream(self.device) if self.cuda else None
        compute = self.compute_stream if self.compute_stream is not None else caller
        copy = self.copy_streams[slot] if self.copy_streams else compute
        if self.compute_stream is not None:
            compute.wait_stream(caller)
        with torch.cuda.stream(copy) if copy is not None else nullcontext():
            if buffers.device_inputs is not None:
                inputs = tuple(buffer[:rows] for buffer in buffers.device_inputs[:-1]) + (
                    buffers.device_inputs[-1][:rows * width].view(rows, width),
                )
            elif captured is not None:
                inputs = captured.inputs
            else:
                inputs = None
            if inputs is None:
                inputs = tuple(buffer.to(device=self.device, non_blocking=self.cuda) for buffer in host_inputs)
            else:
                for device_input, host in zip(inputs, host_inputs, strict=True):
                    device_input.copy_(host, non_blocking=True)
        if self.copy_streams:
            compute.wait_stream(copy)

        with torch.cuda.stream(compute) if compute is not None else nullcontext():
            if captured is not None:
                self.captures.move_to_end(shape)
                if self.copy_streams:
                    for static, dynamic in zip(captured.inputs, inputs, strict=True):
                        static.copy_(dynamic)
                captured.graph.replay()
                packed = captured.output
            elif self.cuda_graphs:
                packed, captured = self._capture_or_forward(model, inputs, shape)
            else:
                packed = self._forward(model, inputs)
            if captured is not None and self.copy_streams:
                # The next replay may reuse the graph output while this reply is copying.
                packed = packed.clone()

        output = packed
        if buffers.output is not None:
            output = buffers.output[:rows * (width + 1)].view(rows, width + 1)
            if self.copy_streams:
                copy.wait_stream(compute)
            with torch.cuda.stream(copy):
                output.copy_(packed, non_blocking=True)
                if self.done:
                    self.done[slot].record(copy)
        if self.graph_stats is not None:
            stats = self.graph_stats
            stats.graph_hits += hit
            stats.graph_misses += not hit
            stats.graph_input_rows += row_count
            stats.graph_padding_rows += rows - row_count
            batches = stats.graph_hits + stats.graph_misses
            first_capture = captured is not None and not hit and stats.graph_captures == 1
            if first_capture or batches % 1024 == 0:
                stats.emit(self.device, len(self.captures))
        return _SubmittedBatch(slot, slices, row_count, output, model, inputs, packed, captured)

    def finish(self, submitted: _SubmittedBatch) -> list[tuple[np.ndarray, np.ndarray]]:
        if self.cuda:
            if self.done:
                self.done[submitted.slot].synchronize()
            else:
                torch.cuda.current_stream(self.device).synchronize()
            # Lanes may still be consuming the previous reply when staging is reused.
            output_array = submitted.output[:submitted.rows].numpy().copy()
        else:
            output_array = submitted.output.numpy()
        self.free_slots.append(submitted.slot)
        return [(output_array[lo:hi, :w], output_array[lo:hi, -1]) for lo, hi, w in submitted.slices]

    def ready(self, submitted: _SubmittedBatch) -> bool:
        return self.done[submitted.slot].query()

    def evaluate(
        self, model: PolicyValueNet, requests: Sequence[EncodedBatch],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        return self.finish(self.submit(model, requests))


@dataclass(frozen=True, slots=True)
class _Checkpoint:
    identity: tuple[int, int, int]
    step: int | None
    model: PolicyValueNet
    actor_id: int = 0

    @property
    def mtime_ns(self) -> int:
        return self.identity[0]


def _identity(stat: os.stat_result) -> tuple[int, int, int]:
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def actor_digest(weights: dict, model_config: dict) -> int:
    """A positive 63-bit digest of a checkpoint's stored weights and model config, equal for a learner snapshot
    and every copy of it. The stored tensors are hashed, not the built model: optional heads missing from an old
    checkpoint are initialised at random on load and would give each worker its own ID. The config is included
    because equal weights under, say, another attention head count compute a different net."""
    digest = hashlib.blake2b(digest_size=8)
    digest.update(json.dumps(model_config, sort_keys=True).encode())
    for name, tensor in sorted(weights.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return int.from_bytes(digest.digest(), "little") >> 1 or 1


def _load_checkpoint(path: Path, device: torch.device, previous: _Checkpoint | None) -> _Checkpoint:
    if previous is not None and _identity(path.stat()) == previous.identity:
        return previous
    # The learner atomically replaces last.pt. Tie the fingerprint to the opened
    # snapshot so a replacement during deserialization is picked up on the next poll.
    with path.open("rb") as handle:
        identity = _identity(os.fstat(handle.fileno()))
        if previous is not None and identity == previous.identity:
            return previous
        state = torch.load(handle, map_location="cpu", weights_only=True)
    step = state.get("step", state.get("iteration"))
    if step is not None:
        step = operator.index(step)
        if not 0 <= step <= np.iinfo(np.int32).max:
            raise ValueError("Checkpoint step must fit in a nonnegative int32")
    model = PolicyValueNet(ModelConfig(**state["model_config"]))
    load_policy_state(model, state["model"])
    actor_id = actor_digest(state["model"], state["model_config"])
    stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        model.to(device, non_blocking=stream is not None).eval()
        model.prepare_bf16_search()
    if stream is not None:
        stream.synchronize()
    return _Checkpoint(identity, step, model, actor_id)


@dataclass(slots=True)
class _GameRecord:
    game: FinishedGame
    positions: list[PlayedPosition]


class _WorkerState:
    """Coordinate shutdown and bound the completed games waiting on disk I/O."""

    def __init__(self, game_queue_size: int):
        self.condition = Condition()
        self.stop = Event()
        self.error: BaseException | None = None
        self.games: deque[_GameRecord] = deque()
        self.game_queue_size = game_queue_size

    def close(self, error: BaseException | None = None) -> None:
        with self.condition:
            if self.error is None:
                self.error = error
            self.stop.set()
            self.condition.notify_all()

    def run(self, target, *args) -> None:
        try:
            target(*args)
        except BaseException as error:
            self.close(error)

    def publish(self, records: list[_GameRecord]) -> None:
        with self.condition:
            for record in records:
                self.condition.wait_for(lambda: self.stop.is_set() or len(self.games) < self.game_queue_size)
                if self.stop.is_set():
                    return
                self.games.append(record)
                self.condition.notify_all()

    def take(self, count: int) -> list[_GameRecord]:
        with self.condition:
            self.condition.wait_for(lambda: self.stop.is_set() or len(self.games) >= count)
            if self.stop.is_set():
                return []
            games = [self.games.popleft() for _ in range(count)]
            self.condition.notify_all()
            return games


@dataclass(slots=True, eq=False)
class _InferenceRequest:
    batch: EncodedBatch
    arrived: float
    reply: tuple[np.ndarray, np.ndarray, int] | None = None


@dataclass(frozen=True, slots=True)
class _ServerStats:
    at: float
    batches: int
    rows: int
    inference_seconds: float
    wait_seconds: float
    requests: int
    queue_seconds: float


class _InferenceServer:
    def __init__(self, state: _WorkerState, checkpoint: _Checkpoint, device: torch.device, args: argparse.Namespace):
        self.state = state
        self.device = device
        self.args = args
        self.pending: deque[_InferenceRequest] = deque()
        self.waiting: set[_InferenceRequest] = set()
        self.checkpoint = checkpoint
        self.checkpoint_mtimes = {checkpoint.step: checkpoint.mtime_ns}
        # The native engine tags each root with the index of the checkpoint that evaluated it.
        self.labels = [self._label(checkpoint)]
        self.batches = self.rows = 0
        self.inference_seconds = self.wait_seconds = 0.0
        self.requests = 0
        self.queue_seconds = 0.0

    def offer_checkpoint(self, checkpoint: _Checkpoint) -> None:
        with self.state.condition:
            old = self.checkpoint_mtimes.get(checkpoint.step, checkpoint.mtime_ns)
            self.checkpoint_mtimes[checkpoint.step] = checkpoint.mtime_ns if old == checkpoint.mtime_ns else None
            self.checkpoint = checkpoint
            self.labels.append(self._label(checkpoint))

    @staticmethod
    def _label(checkpoint: _Checkpoint) -> tuple[int, int]:
        return _UNKNOWN_STEP if checkpoint.step is None else checkpoint.step, checkpoint.actor_id

    def label(self, position: PlayedPosition) -> PlayedPosition:
        """Replace the engine's checkpoint tag with that checkpoint's step and actor ID."""
        step, actor_id = self.labels[position.checkpoint_step]
        return replace(position, checkpoint_step=step, actor_id=actor_id)

    def checkpoint_mtime(self, step: int | None) -> int | None:
        with self.state.condition:
            return self.checkpoint_mtimes.get(step)

    def stats(self) -> _ServerStats:
        with self.state.condition:
            now = time.monotonic()
            wait = self.wait_seconds + sum(now - work.arrived for work in self.waiting)
            return _ServerStats(now, self.batches, self.rows, self.inference_seconds, wait,
                                self.requests, self.queue_seconds)

    def evaluate(self, request: EncodedBatch) -> tuple[np.ndarray, np.ndarray, int] | None:
        with self.state.condition:
            if self.state.stop.is_set():
                return None
            work = _InferenceRequest(request, time.monotonic())
            self.pending.append(work)
            self.waiting.add(work)
            self.state.condition.notify_all()
            self.state.condition.wait_for(lambda: self.state.stop.is_set() or work.reply is not None)
            self.waiting.remove(work)
            self.wait_seconds += time.monotonic() - work.arrived
            return None if self.state.stop.is_set() else work.reply

    def _next_batch(
        self, request_limit: int, *, in_flight: bool = False, ready: Callable[[], bool] | None = None,
    ) -> tuple[list[_InferenceRequest], int, _Checkpoint, int]:
        with self.state.condition:
            wait_seconds = self.args.batch_wait_ms / 1000
            deadline = time.monotonic() + wait_seconds if in_flight else math.inf
            batch = []
            rows = 0
            while not self.state.stop.is_set():
                if self.pending:
                    first = self.pending[0]
                    if not batch:
                        deadline = min(deadline, first.arrived + wait_seconds)
                    count = len(first.batch)
                    if rows + count > self.args.max_batch_rows:
                        break
                    batch.append(self.pending.popleft())
                    rows += count
                    if rows == self.args.max_batch_rows or len(batch) == request_limit:
                        break
                else:
                    # While a batch is in flight there is no condition notification from
                    # CUDA. Poll only during the bounded coalescing window so a completed
                    # batch can release its lanes even if no more requests arrive.
                    if ready is not None and ready():
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if ready is not None:
                        remaining = min(remaining, 0.00025)
                    self.state.condition.wait(None if math.isinf(remaining) else remaining)
            return batch, rows, self.checkpoint, len(self.labels) - 1

    def serve(self) -> None:
        pipeline = self.args.inference_pipeline
        adaptive = self.args.adaptive_batching
        evaluator = _BatchEvaluator(
            self.device, self.args.max_batch_rows, self.args.compile, cuda_graphs=self.args.cuda_graphs,
            graph_row_multiple=self.args.graph_row_multiple, graph_cache_size=self.args.graph_cache_size,
            graph_legal_multiple=self.args.graph_legal_multiple, graph_log_stats=self.args.cuda_graphs, pipeline=pipeline,
        )
        # Reserve lanes for a second batch. With the same lane count this can reduce rows per batch.
        request_limit = (self.args.threads + 1) // 2 if pipeline else self.args.threads
        active = deque()

        def complete() -> None:
            submitted, batch, rows, tag, started = active.popleft()
            replies = evaluator.finish(submitted)
            duration = time.monotonic() - started
            with self.state.condition:
                self.batches += 1
                self.rows += rows
                self.inference_seconds += duration
                self.requests += len(batch)
                self.queue_seconds += sum(started - work.arrived for work in batch)
                for work, (logits, values) in zip(batch, replies, strict=True):
                    work.reply = logits, values, tag
                self.state.condition.notify_all()

        def ready() -> bool:
            return not active or evaluator.ready(active[0][0])

        try:
            while not self.state.stop.is_set():
                if not active or not ready():
                    if adaptive:
                        # Each lane has at most one request outstanding. Idle dispatch leaves
                        # one lane able to feed the other slot; with a batch in flight, use all
                        # lanes that could still contribute to the next batch.
                        occupied = len(active[0][1]) if active else 1
                        request_limit = self.args.threads - occupied
                    batch, rows, checkpoint, tag = self._next_batch(
                        request_limit, in_flight=bool(active), ready=ready if adaptive and active else None,
                    )
                    if self.state.stop.is_set():
                        break
                    if batch:
                        started = time.monotonic()
                        submitted = evaluator.submit(checkpoint.model, [work.batch for work in batch])
                        active.append((submitted, batch, rows, tag, started))
                        if pipeline and len(active) == 1:
                            continue
                if active:
                    complete()
        except BaseException as error:
            self.state.close(error)
            raise
        finally:
            for submitted, *_ in active:
                evaluator.finish(submitted)


def _reload_checkpoints(
    path: Path, device: torch.device, server: _InferenceServer, seconds: float,
) -> None:
    checkpoint = server.checkpoint
    while not server.state.stop.wait(seconds):
        try:
            loaded = _load_checkpoint(path, device, checkpoint)
        except FileNotFoundError:
            # Keep serving the last good model if a publisher is between files.
            continue
        if loaded is not checkpoint:
            server.offer_checkpoint(loaded)
            checkpoint = loaded


def _play_lane(
    seeds: np.random.SeedSequence,
    capacity: int,
    config: SearchConfig,
    server: _InferenceServer,
) -> None:
    deals, search = seeds.spawn(2)
    deal_rng = np.random.default_rng(deals)
    engine_seed = int(search.generate_state(1, dtype=np.uint64)[0])
    # The native wave can be sliced further if the server cap is below --batch-size.
    request_capacity = server.args.max_batch_rows if server.args.max_batch_rows < config.batch_size else None
    state = server.state
    with FastEngine(config, capacity=capacity, seed=engine_seed, request_capacity=request_capacity,
                    streaming=True) as engine:
        pending: dict[int, list[PlayedPosition]] = {}
        for _ in range(capacity):
            if state.stop.is_set():
                return
            pending[engine.add_game(deal_rng.bit_generator.random_raw())] = []
        while not state.stop.is_set():
            request = engine.request()
            positions, games = engine.harvest()
            for position in positions:
                pending[position.game_id].append(server.label(position))
            if games:
                records = []
                for game in games:
                    records.append(_GameRecord(game, pending.pop(game.game_id)))
                    pending[engine.add_game(deal_rng.bit_generator.random_raw())] = []
                state.publish(records)
            if len(request):
                reply = server.evaluate(request)
                if reply is None:
                    return
                logits, values, tag = reply
                engine.respond(logits, values, checkpoint_step=tag)
            if not len(request) and not positions and not games:
                raise RuntimeError("The native self-play engine stopped making progress")


def _write_shard(path: Path, games: list[_GameRecord], meta: dict) -> int:
    """Write complete games using the compact jqe_data layout plus search targets."""
    rows = [(index, position) for index, record in enumerate(games) for position in record.positions]
    encoded = [position.observation for _, position in rows]
    arrays = dict(
        board=np.stack([row.board for row in encoded]),
        global_features=np.stack([row.global_features for row in encoded]),
        history=np.concatenate([row.history for row in encoded]),
        history_offsets=_offsets([len(row.history) for row in encoded]),
        legal=np.concatenate([row.legal_actions for row in encoded]),
        legal_offsets=_offsets([len(row.legal_actions) for row in encoded]),
        black_to_move=np.array([row.black_to_move for row in encoded], dtype=np.bool_),
        ply=np.array([position.ply for _, position in rows], dtype=np.int16),
        result=np.array([
            games[index].game.outcome * (-1 if position.observation.black_to_move else 1)
            for index, position in rows
        ], dtype=np.int8),
        game=np.array([index for index, _ in rows], dtype=np.int32),
        game_seed=np.array([record.game.seed for record in games], dtype=np.uint64),
        game_actions=np.concatenate([record.game.actions for record in games], dtype=np.int16),
        game_action_offsets=_offsets([len(record.game.actions) for record in games]),
        game_outcome=np.array([record.game.outcome for record in games], dtype=np.int8),
        game_capped=np.array([record.game.capped for record in games], dtype=np.bool_),
        policy=np.concatenate([position.policy for _, position in rows], dtype=np.float16),
        full=np.array([position.full for _, position in rows], dtype=np.bool_),
        root_value=np.array([position.root_value for _, position in rows], dtype=np.float16),
        selected=np.array([position.selected_action for _, position in rows], dtype=np.int16),
        checkpoint_step=np.array([position.checkpoint_step for _, position in rows], dtype=np.int32),
        actor_id=np.array([position.actor_id for _, position in rows], dtype=np.int64),
        # Root statistics behind the policy target, per legal move like the policy (Q is NaN where unvisited).
        visits=np.concatenate([position.visits for _, position in rows]).astype(np.uint16),
        action_q=np.concatenate([position.action_q for _, position in rows], dtype=np.float16),
        policy_target_version=np.array(POLICY_TARGET_VERSION, dtype=np.int8),
        meta=np.array(json.dumps(dict(meta, format=FORMAT, history_length=HISTORY_LENGTH,
                                      policy_target_version=POLICY_TARGET_VERSION), sort_keys=True)),
    )
    temporary = path.with_name(path.name + ".partial")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(rows)


def _write_shards(directory: Path, shard: int, args: argparse.Namespace, config: SearchConfig,
                  server: _InferenceServer, previous: _ServerStats) -> None:
    stop_at = None if args.shards is None else shard + args.shards
    settings = dict(asdict(config), worker=args.worker, seed=args.seed, threads=args.threads,
                    games_per_engine=args.games_per_engine, games_per_shard=args.games_per_shard,
                    device=str(server.device), compile=args.compile, cuda_graphs=args.cuda_graphs,
                    inference_pipeline=args.inference_pipeline, adaptive_batching=args.adaptive_batching)
    while stop_at is None or shard < stop_at:
        games = server.state.take(args.games_per_shard)
        if not games:
            return
        steps = {position.checkpoint_step for game in games for position in game.positions}
        min_step, max_step = min(steps), max(steps)
        step = min_step if min_step == max_step and min_step != _UNKNOWN_STEP else None
        checkpoint = dict(checkpoint_step=step, checkpoint_step_min=min_step, checkpoint_step_max=max_step)
        mtime = server.checkpoint_mtime(step) if len(steps) == 1 else None
        positions = _write_shard(directory / f"shard-{shard:06d}.npz", games,
                                 dict(settings, **checkpoint, checkpoint_mtime_ns=mtime, shard=shard))
        simulations = sum(position.simulations for game in games for position in game.positions)
        current = server.stats()
        seconds = current.at - previous.at
        batches = current.batches - previous.batches
        requests = current.requests - previous.requests
        outcomes = [record.game.outcome for record in games]
        print(json.dumps(dict(
            event="shard", worker=args.worker, shard=shard, **checkpoint,
            games=len(games), positions=positions, simulations=simulations, seconds=round(seconds, 3),
            positions_per_second=round(positions / seconds, 3),
            simulations_per_second=round(simulations / seconds, 3),
            mean_batch_rows=round((current.rows - previous.rows) / batches, 2) if batches else 0.0,
            batches_per_second=round(batches / seconds, 2),
            mean_batch_requests=round(requests / batches, 2) if batches else 0.0,
            mean_queue_ms=round(1000 * (current.queue_seconds - previous.queue_seconds) / requests, 2)
            if requests else 0.0,
            mean_inference_ms=round(1000 * (current.inference_seconds - previous.inference_seconds) / batches, 2)
            if batches else 0.0,
            lane_wait_fraction=round((current.wait_seconds - previous.wait_seconds) / (args.threads * seconds), 4),
            red=outcomes.count(1), black=outcomes.count(-1), draws=outcomes.count(0),
            capped=sum(record.game.capped for record in games),
        )), flush=True)
        previous = current
        shard += 1


def _run_worker(args: argparse.Namespace, config: SearchConfig) -> None:
    device = torch.device(args.device)
    if device.type == "cpu":
        # The server now owns all model forwards. Use the lane count for intra-op parallelism.
        torch.set_num_threads(args.threads)
    path = args.run / "last.pt"
    directory = args.out / f"worker-{args.worker:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    completed = (int(path.stem[6:]) for path in directory.glob("shard-*.npz") if path.stem[6:].isdigit())
    shard = max(completed, default=-1) + 1
    state = _WorkerState(2 * args.games_per_shard)
    server = _InferenceServer(state, _load_checkpoint(path, device, None), device, args)
    # A new starting shard gives restarts a fresh stream. Each lane draws from its own
    # child stream so OS scheduling does not change which deals that lane receives.
    lane_seeds = np.random.SeedSequence([args.seed, args.worker, shard]).spawn(args.threads)
    threads = [
        Thread(name="selfplay-server", target=state.run, args=(server.serve,)),
        Thread(name="selfplay-reload", target=state.run,
               args=(_reload_checkpoints, path, device, server, args.reload_seconds)),
        *(Thread(name=f"selfplay-lane-{index}", target=state.run,
                 args=(_play_lane, seeds, args.games_per_engine, config, server))
          for index, seeds in enumerate(lane_seeds)),
    ]
    started = []
    previous = server.stats()
    try:
        for thread in threads:
            thread.start()
            started.append(thread)
        _write_shards(directory, shard, args, config, server, previous)
    except BaseException as error:
        state.close(error)
    finally:
        state.close()
        for thread in started:
            thread.join()
    if state.error is not None:
        raise state.error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = SearchConfig()
    parser.add_argument("--run", type=Path, required=True, help="directory containing last.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--games-per-engine", type=int, default=128)
    parser.add_argument("--simulations", type=int, default=defaults.simulations)
    parser.add_argument("--candidates", type=int, default=defaults.candidates)
    parser.add_argument("--fast-simulations", type=int, default=defaults.fast_simulations)
    parser.add_argument("--fast-candidates", type=int, default=defaults.fast_candidates)
    parser.add_argument("--full-fraction", type=float, default=defaults.full_fraction)
    parser.add_argument("--opening-plies", type=int, default=defaults.opening_plies)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--max-plies", type=int, default=defaults.max_plies)
    parser.add_argument("--games-per-shard", type=int, default=64)
    parser.add_argument("--shards", type=int, help="number of new shards to write before stopping")
    parser.add_argument("--reload-seconds", type=float, default=30, help="checkpoint polling interval")
    parser.add_argument("--max-batch-rows", type=int, default=4096, help="maximum merged inference batch rows")
    parser.add_argument("--batch-wait-ms", type=float, default=2, help="maximum batching delay from the first arrival")
    parser.add_argument("--compile", action="store_true",
                        help="compile inference (variable input shapes with the pipeline, bucketed otherwise)")
    parser.add_argument("--cuda-graphs", action="store_true", help="capture frequently used CUDA inference shapes")
    parser.add_argument("--graph-row-multiple", type=int, default=16, help="CUDA graph row bucket granularity")
    parser.add_argument("--graph-legal-multiple", type=int, default=8, help="CUDA graph legal-action bucket granularity")
    parser.add_argument("--graph-cache-size", type=int, default=2, help="maximum cached CUDA graphs per worker")
    parser.add_argument("--inference-pipeline", action="store_true",
                        help="allow two CUDA batches in flight, with at most half the lanes per batch (rounded up)")
    parser.add_argument("--adaptive-batching", action="store_true",
                        help="coalesce requests while CUDA is busy using all available lanes; requires the pipeline")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--c-visit", type=float, default=defaults.c_visit)
    parser.add_argument("--c-scale", type=float, default=defaults.c_scale)
    parser.add_argument("--gumbel-scale", type=float, default=defaults.gumbel_scale)
    parser.add_argument("--c-puct", type=float, default=defaults.c_puct)
    parser.add_argument("--max-simulations", type=int, default=defaults.max_simulations)
    parser.add_argument("--adaptive-margin", type=float, default=defaults.adaptive_margin)
    parser.add_argument("--batch-size", type=int, default=512, help="maximum inference request rows per engine")
    parser.add_argument("--tactical", action="store_true", default=defaults.tactical,
                        help="look for rule-proven terminal outcomes at the root")
    # On for self-play; SearchConfig leaves it off so evaluations keep the plain search unless asked.
    parser.add_argument("--stratified-reveals", action=argparse.BooleanOptionalAction, default=True,
                        help="stratify identities revealed by root moves of hidden pieces across worlds")
    args = parser.parse_args(argv)
    if min(args.threads, args.games_per_engine, args.games_per_shard) < 1:
        parser.error("threads, games per engine and games per shard must be positive")
    if min(args.batch_size, args.max_batch_rows) < 1:
        parser.error("batch size and max batch rows must be positive")
    if min(args.graph_row_multiple, args.graph_legal_multiple, args.graph_cache_size) < 1:
        parser.error("graph row multiple, legal-action multiple and cache size must be positive")
    if (args.cuda_graphs or args.inference_pipeline) and torch.device(args.device).type != "cuda":
        parser.error("CUDA graphs and the inference pipeline require a CUDA device")
    if args.compile and args.cuda_graphs:
        parser.error("--compile cannot be combined with explicit --cuda-graphs")
    if args.inference_pipeline and args.threads < 2:
        parser.error("--inference-pipeline requires at least two lanes")
    if args.adaptive_batching and not args.inference_pipeline:
        parser.error("--adaptive-batching requires --inference-pipeline")
    if not math.isfinite(args.reload_seconds) or args.reload_seconds <= 0:
        parser.error("reload seconds must be finite and positive")
    if not math.isfinite(args.batch_wait_ms) or args.batch_wait_ms < 0:
        parser.error("batch wait ms must be finite and nonnegative")
    if min(args.worker, args.seed) < 0 or (args.shards is not None and args.shards < 1):
        parser.error("worker and seed must be nonnegative and shards must be positive")
    if not 1 <= args.max_plies <= np.iinfo(np.int16).max:
        parser.error("max plies must be in [1, 32767]")
    if max(args.simulations, args.max_simulations or 0, args.fast_simulations) > np.iinfo(np.uint16).max:
        parser.error("shards store root visits as uint16, so the search budget must stay below 65536")
    config = SearchConfig(**{name: getattr(args, name) for name in asdict(defaults)})
    try:
        _run_worker(args, config)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
