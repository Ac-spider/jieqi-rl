"""Stream complete native self-play games through one batched inference server.

Each position records the checkpoint step and the weight digest (``actor_id``) of
its root evaluation. Later leaf evaluations in the same search can use a newer
checkpoint. Steps restart in every run, so only the digest identifies an actor.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from collections.abc import Sequence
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
    POLICY_TARGET_VERSION, EncodedBatch, FastEngine, FastGame, FinishedGame, PlayedPosition, SearchConfig, _MAX_LEGAL,
)
from .game import EVENT_BYTES, Setup
from .jqe_data import _offsets
from .model import (
    ACTIONS, GLOBAL_FEATURES, HISTORY_LENGTH, SQUARES, ModelConfig, ModelInput, PolicyValueNet,
    expected_outcome, load_policy_state,
)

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
        pipeline: bool = False,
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
        self.graph_cache_size = graph_cache_size
        self.captures: OrderedDict[tuple[int, int], _CapturedForward] = OrderedDict()
        self.warmups: OrderedDict[tuple[int, int], int] = OrderedDict()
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
        self.warmups.clear()
        self.graph_model = None

    def _capture_or_forward(
        self, model: PolicyValueNet, inputs: tuple[torch.Tensor, ...], shape: tuple[int, int],
    ) -> tuple[torch.Tensor, _CapturedForward | None]:
        warmups = self.warmups.pop(shape, 0)
        if warmups < 2:
            self.warmups[shape] = warmups + 1
            if len(self.warmups) > 32:
                self.warmups.popitem(last=False)
            return self._forward(model, inputs), None
        if len(self.captures) == self.graph_cache_size:
            self.captures.popitem(last=False)
            self.warmups.clear()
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
        shape = rows, width
        captured = self.captures.get(shape)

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
    # Explicit initial deal (90-character truth string) when the game did not start from its seed's deal,
    # e.g. a Go-Exploit start whose face-down pieces were reshuffled. Empty: replay from game.seed.
    setup: str = ""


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
            return _ServerStats(now, self.batches, self.rows, self.inference_seconds, wait)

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
        self, request_limit: int, *, in_flight: bool = False,
    ) -> tuple[list[_InferenceRequest], int, _Checkpoint, int]:
        with self.state.condition:
            wait_seconds = self.args.batch_wait_ms / 1000
            deadline = time.monotonic() + wait_seconds if in_flight else math.inf
            self.state.condition.wait_for(
                lambda: self.state.stop.is_set() or self.pending, timeout=wait_seconds if in_flight else None,
            )
            batch = []
            rows = 0
            if self.pending and not self.state.stop.is_set():
                deadline = min(deadline, self.pending[0].arrived + wait_seconds)
                while not self.state.stop.is_set():
                    if self.pending:
                        count = len(self.pending[0].batch)
                        if rows + count > self.args.max_batch_rows:
                            break
                        batch.append(self.pending.popleft())
                        rows += count
                        if rows == self.args.max_batch_rows or len(batch) == request_limit:
                            break
                    else:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self.state.condition.wait(remaining)
            return batch, rows, self.checkpoint, len(self.labels) - 1

    def serve(self) -> None:
        pipeline = self.args.inference_pipeline
        evaluator = _BatchEvaluator(
            self.device, self.args.max_batch_rows, self.args.compile, cuda_graphs=self.args.cuda_graphs,
            graph_row_multiple=self.args.graph_row_multiple, graph_cache_size=self.args.graph_cache_size,
            pipeline=pipeline,
        )
        # Reserve lanes for a second batch. With the same lane count this can reduce rows per batch.
        request_limit = (self.args.threads + 1) // 2 if pipeline else self.args.threads
        active = deque()
        try:
            while not self.state.stop.is_set():
                if not active or not evaluator.ready(active[0][0]):
                    batch, rows, checkpoint, tag = self._next_batch(request_limit, in_flight=bool(active))
                    if self.state.stop.is_set():
                        break
                    if batch:
                        started = time.monotonic()
                        submitted = evaluator.submit(checkpoint.model, [work.batch for work in batch])
                        active.append((submitted, batch, rows, tag, started))
                        if pipeline and len(active) == 1:
                            continue
                submitted, batch, rows, tag, started = active.popleft()
                replies = evaluator.finish(submitted)
                del submitted
                duration = time.monotonic() - started
                with self.state.condition:
                    self.batches += 1
                    self.rows += rows
                    self.inference_seconds += duration
                    for work, (logits, values) in zip(batch, replies, strict=True):
                        work.reply = logits, values, tag
                    self.state.condition.notify_all()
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


def setup_from_truth(truth: str) -> Setup:
    from jieqi.setup import EXPLICIT
    return Setup.from_record(dict(generator=EXPLICIT, seed=None, mirrored=False, board_truth=truth))


def reshuffled_setup(base: Setup, public_board: str, rng: np.random.Generator) -> Setup:
    """The deal ``base`` with the identities of the pieces still face down permuted within each colour.

    A Jieqi piece stays on its starting point until its first move reveals it, so a face-down piece on the
    board still sits where the deal put it. Permuting those identities (``X`` red, ``x`` black in the public
    board) gives another deal under which the same moves are legal and every revealed or captured identity,
    including the private knowledge of a capturer, is unchanged: the native ``reshuffle_live`` as a new deal.
    """
    board = list(base.board)
    for mark in "Xx":
        squares = [square for square, char in enumerate(public_board) if char == mark]
        pieces = [board[square] for square in squares]
        for square, index in zip(squares, rng.permutation(len(pieces))):
            board[square] = pieces[index]
    return Setup(tuple(board))


_FLIPPED_SQUARES = np.array([(9 - square // 9) * 9 + square % 9 for square in range(90)], dtype=np.intp)
_FIRST_DARK_CODE = 15  # model._board_codes: dark pieces take embedding IDs 15..26 (as learner.chance_moves)


def chance_move(position: PlayedPosition) -> bool:
    """The move played at ``position`` flips a dark piece or captures one (learner.chance_moves for one row)."""
    action = int(position.selected_action)
    origin, destination = action // 90, action % 90
    if position.observation.black_to_move:  # boards are stored in mover-relative squares
        origin, destination = _FLIPPED_SQUARES[origin], _FLIPPED_SQUARES[destination]
    board = position.observation.board
    return bool(board[origin] >= _FIRST_DARK_CODE or board[destination] >= _FIRST_DARK_CODE)


def fork_surprise(position: PlayedPosition, by_ply: dict[int, PlayedPosition]) -> float:
    """|V(t+2) - Q(t, played)| from the mover's view: how far the root value two plies later moved from the
    searched Q of the move played (go_exploit_archive.py source D). 0 when either move is a reveal or a dark
    capture (chance, not a misjudgment), when the next two plies are missing, or the Q is not stored."""
    reply, later = by_ply.get(position.ply + 1), by_ply.get(position.ply + 2)
    if reply is None or later is None or position.action_q is None or position.visits is None:
        return 0.0
    if chance_move(position) or chance_move(reply):
        return 0.0
    hit = np.flatnonzero(np.asarray(position.observation.legal_actions) == int(position.selected_action))
    if not len(hit) or position.visits[hit[0]] <= 0:
        return 0.0
    q = float(position.action_q[hit[0]])
    return abs(float(later.root_value) - q) if math.isfinite(q) else 0.0


class _StartSampler:
    """Choose how a lane's next game starts: a fresh deal, an archived start state, or a fork.

    Go-Exploit (Trudeau and Bowling 2023): with probability ``--start-fraction`` a game continues from a state
    drawn from ``--start-archive`` (JSON lines with ``seed`` and ``actions``). Fork: with probability
    ``--fork-fraction`` a game continues one of this lane's recent games from a full-search position between
    ``--fork-min-ply`` and ``--fork-max-ply``, after a move other than the one played there, drawn from that
    position's search policy. Both keep the prefix in the record; only new positions are trained on.
    """

    def __init__(self, args: argparse.Namespace, rng: np.random.Generator, archive: "_StartArchive | None"):
        self.args, self.rng, self.source = args, rng, archive
        self.recent: deque[_GameRecord] = deque(maxlen=32)
        self.counts = dict(fresh=0, archive=0, fork=0, side=0)
        self.fork_stats = dict(forks=0, chosen=0.0, mean=0.0, ply=0.0)
        self.side: deque[tuple[int, list[int], str, int]] = deque(maxlen=4096)
        self.setups: dict[int, str] = {}  # game ID -> explicit deal of games not replayable from their seed

    def remember(self, record: _GameRecord) -> None:
        if self.args.fork_fraction > 0:
            self.recent.append(record)
        if self.args.side_fraction > 0:
            # KataGo side branches (Wu 2019, appendix D): at a few positions try another move, search the
            # position it leads to once (twice for a quarter of them) and keep that as a capped sample.
            played = record.game.actions
            for position in record.positions:
                if position.full and position.ply < len(played) and self.rng.random() < self.args.side_fraction:
                    alternative = self._alternative(position, int(played[position.ply]))
                    if alternative is not None:
                        extra = 2 if self.rng.random() < self.args.side_continue else 1
                        self.side.append((int(record.game.seed), [*map(int, played[:position.ply]), alternative],
                                          record.setup, extra))

    def _alternative(self, position: PlayedPosition, played: int) -> int | None:
        """A move other than ``played``, drawn from the position's search policy with KataGo's temperature mix
        (70% temperature 1, 25% temperature 2, 5% uniform over the legal moves)."""
        legal = np.asarray(position.observation.legal_actions)
        u = self.rng.random()
        weights = (np.ones(len(legal)) if u >= 0.95 else
                   np.asarray(position.policy, dtype=np.float64) ** (1.0 if u < 0.70 else 0.5))
        weights[legal == played] = 0.0
        total = weights.sum()
        if not np.isfinite(total) or total <= 1e-6:
            return None
        return int(self.rng.choice(legal, p=weights / total))

    def _start(self, engine: FastEngine, seed: int, actions: list[int], setup: str = "",
               reshuffle: bool = False, extra_plies: int = 0) -> int | None:
        base = setup_from_truth(setup) if setup else Setup.from_seed(seed)
        with FastGame._replay(base, actions) as game:
            if game.outcome is not None:
                return None
            if reshuffle:
                base = reshuffled_setup(base, game.public_board, self.rng)
            else:
                return self._add(engine, game, seed, actions, setup, extra_plies)
        # A reshuffled deal is a different game: give it a fresh label and keep its deal for replays.
        label = int(self.rng.integers(1, 2**63, dtype=np.uint64)) | (1 << 63)
        with FastGame._replay(base, actions) as game:
            return self._add(engine, game, label, actions, base.truth_string())

    def _add(self, engine: FastEngine, game: FastGame, seed: int, actions: list[int], setup: str,
             extra_plies: int = 0) -> int:
        # Side branches search every position they make; other starts give their first moves a full search.
        full = extra_plies if extra_plies > 0 else self.args.start_full_plies
        game_id = engine.add_game_from(game, seed, actions, extra_plies=extra_plies, full_plies=full)
        if setup:
            self.setups[game_id] = setup
        return game_id

    def setup_of(self, game_id: int) -> str:
        return self.setups.pop(game_id, "")

    def _fork(self, engine: FastEngine) -> int | None:
        record = self.recent[int(self.rng.integers(len(self.recent)))]
        played = record.game.actions
        args = self.args
        choices = [p for p in record.positions
                   if p.full and args.fork_min_ply <= p.ply <= args.fork_max_ply and p.ply < len(played)]
        if not choices:
            return None
        if args.fork_priority == "surprise":
            # Fork where the search misjudged (Prioritized Level Replay, Jiang et al. 2021, section 3: score
            # levels by the magnitude of the TD error): weight each point by the luck-free two-ply TD error.
            by_ply = {p.ply: p for p in record.positions}
            weights = np.array([fork_surprise(p, by_ply) for p in choices]) + args.fork_floor
            pick = int(self.rng.choice(len(choices), p=weights / weights.sum()))
            position = choices[pick]
            stats = self.fork_stats
            stats["forks"] += 1
            stats["chosen"] += weights[pick] - args.fork_floor
            stats["mean"] += weights.mean() - args.fork_floor
            stats["ply"] += position.ply
            if stats["forks"] % 500 == 0:
                n = stats["forks"]
                print(json.dumps(dict(event="fork_stats", forks=n, chosen_surprise=round(stats["chosen"] / n, 4),
                                      mean_surprise=round(stats["mean"] / n, 4), mean_ply=round(stats["ply"] / n, 1),
                                      starts=self.counts)), flush=True)
        else:
            position = choices[int(self.rng.integers(len(choices)))]
        alternative = None
        if args.fork_alternative == "searched":
            alternative = self._searched_alternative(position, int(played[position.ply]))
        if alternative is None:
            alternative = self._alternative(position, int(played[position.ply]))
        if alternative is None:
            return None
        return self._start(engine, int(record.game.seed), [*map(int, played[:position.ply]), alternative],
                           record.setup)

    def _searched_alternative(self, position: PlayedPosition, played: int) -> int | None:
        """Another move the root search visited, drawn from the search policy: the realistic alternatives rather
        than the policy tail (KataGo's side-branch mix includes uniform moves, which mostly lose at once)."""
        if position.visits is None:
            return None
        legal = np.asarray(position.observation.legal_actions)
        weights = np.asarray(position.policy, dtype=np.float64) * (np.asarray(position.visits) > 0)
        weights[legal == played] = 0.0
        total = weights.sum()
        if not np.isfinite(total) or total <= 1e-6:
            return None
        return int(self.rng.choice(legal, p=weights / total))

    def add(self, engine: FastEngine, deal_rng: np.random.Generator) -> int:
        args = self.args
        game_id = None
        while self.side and game_id is None:  # side branches are one or two searches; run them first
            seed, actions, setup, extra = self.side.popleft()
            game_id, kind = self._start(engine, seed, actions, setup, extra_plies=extra), "side"
        if game_id is not None:
            self.counts[kind] += 1
            return game_id
        u = self.rng.random()
        archive = self.source.get() if self.source is not None else []
        if archive and u < args.start_fraction:
            seed, actions, setup = archive[int(self.rng.integers(len(archive)))]
            game_id, kind = self._start(engine, seed, actions, setup, reshuffle=args.reshuffle_hidden), "archive"
        elif self.recent and u < args.start_fraction + args.fork_fraction:
            game_id, kind = self._fork(engine), "fork"
        if game_id is None:
            game_id, kind = engine.add_game(deal_rng.bit_generator.random_raw()), "fresh"
        self.counts[kind] += 1
        return game_id


class _StartArchive:
    """The Go-Exploit archive file, shared by the lanes and reread when its mtime changes (checked once a minute).
    A rebuild is written atomically, so a lane sees either the old or the new list."""

    def __init__(self, path: Path | None, check_seconds: float = 60.0):
        self.path, self.check_seconds = path, check_seconds
        self.states: list[tuple[int, list[int], str]] = []
        self.mtime = None
        self.checked = 0.0
        self.lock = Condition()
        if path is not None:
            self.refresh(force=True)

    def refresh(self, force: bool = False) -> None:
        now = time.monotonic()
        if self.path is None or (not force and now - self.checked < self.check_seconds):
            return
        with self.lock:
            self.checked = now
            try:
                mtime = self.path.stat().st_mtime_ns
                if mtime != self.mtime:
                    self.states, self.mtime = _load_start_archive(self.path), mtime
                    print(json.dumps(dict(event="start_archive", states=len(self.states), path=str(self.path))),
                          flush=True)
            except (OSError, ValueError) as error:
                if force:
                    raise
                print(json.dumps(dict(event="start_archive_error", error=str(error)[:200])), flush=True)

    def get(self) -> list[tuple[int, list[int], str]]:
        self.refresh()
        return self.states


def _load_start_archive(path: Path | None) -> list[tuple[int, list[int], str]]:
    if path is None:
        return []
    archive = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            archive.append((int(row["seed"]), [int(a) for a in row["actions"]], row.get("setup", "")))
    if not archive:
        raise ValueError(f"{path} holds no start states")
    return archive


def _play_lane(
    seeds: np.random.SeedSequence,
    capacity: int,
    config: SearchConfig,
    server: _InferenceServer,
    archive: "_StartArchive | None" = None,
) -> None:
    deals, search, starts = seeds.spawn(3)
    deal_rng = np.random.default_rng(deals)
    sampler = _StartSampler(server.args, np.random.default_rng(starts), archive)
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
            pending[sampler.add(engine, deal_rng)] = []
        while not state.stop.is_set():
            request = engine.request()
            positions, games = engine.harvest()
            for position in positions:
                pending[position.game_id].append(server.label(position))
            if games:
                records = []
                for game in games:
                    record = _GameRecord(game, pending.pop(game.game_id), sampler.setup_of(game.game_id))
                    records.append(record)
                    sampler.remember(record)
                    pending[sampler.add(engine, deal_rng)] = []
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
        # Explicit deals of games not replayable from game_seed (empty otherwise); see _GameRecord.setup.
        game_setup=np.array([record.setup.encode("ascii") for record in games], dtype="S90"),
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
                    inference_pipeline=args.inference_pipeline)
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
        outcomes = [record.game.outcome for record in games]
        print(json.dumps(dict(
            event="shard", worker=args.worker, shard=shard, **checkpoint,
            games=len(games), positions=positions, simulations=simulations, seconds=round(seconds, 3),
            positions_per_second=round(positions / seconds, 3),
            simulations_per_second=round(simulations / seconds, 3),
            mean_batch_rows=round((current.rows - previous.rows) / batches, 2) if batches else 0.0,
            batches_per_second=round(batches / seconds, 2),
            mean_inference_ms=round(1000 * (current.inference_seconds - previous.inference_seconds) / batches, 2)
            if batches else 0.0,
            lane_wait_fraction=round((current.wait_seconds - previous.wait_seconds) / (args.threads * seconds), 4),
            red=outcomes.count(1), black=outcomes.count(-1), draws=outcomes.count(0),
            capped=sum(record.game.capped for record in games),
        )), flush=True)
        previous = current
        shard += 1


def _run_worker(args: argparse.Namespace, config: SearchConfig) -> None:
    # Load the native library once, before the lanes start: lanes loading it concurrently can get two CDLL
    # objects, and add_game_from then rejects a game made through the other one (cluster, 2026-12-01).
    from .fast_search import _library_path, _load_library
    _load_library(_library_path())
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
    archive = _StartArchive(args.start_archive)
    server = _InferenceServer(state, _load_checkpoint(path, device, None), device, args)
    # A new starting shard gives restarts a fresh stream. Each lane draws from its own
    # child stream so OS scheduling does not change which deals that lane receives.
    lane_seeds = np.random.SeedSequence([args.seed, args.worker, shard]).spawn(args.threads)
    threads = [
        Thread(name="selfplay-server", target=state.run, args=(server.serve,)),
        Thread(name="selfplay-reload", target=state.run,
               args=(_reload_checkpoints, path, device, server, args.reload_seconds)),
        *(Thread(name=f"selfplay-lane-{index}", target=state.run,
                 args=(_play_lane, seeds, args.games_per_engine, config, server, archive))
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
    parser.add_argument("--compile", action="store_true", help="compile inference (variable input shapes with the pipeline, bucketed otherwise)")
    parser.add_argument("--cuda-graphs", action="store_true", help="capture frequently used CUDA inference shapes")
    parser.add_argument("--graph-row-multiple", type=int, default=16, help="CUDA graph row bucket granularity")
    parser.add_argument("--graph-cache-size", type=int, default=2, help="maximum cached CUDA graphs per worker")
    parser.add_argument("--inference-pipeline", action="store_true",
                        help="allow two CUDA batches in flight, with at most half the lanes per batch (rounded up)")
    parser.add_argument("--start-archive", type=Path, help="Go-Exploit start states: JSON lines with seed and actions")
    parser.add_argument("--start-fraction", type=float, default=0.0, help="share of games started from the archive")
    parser.add_argument("--reshuffle-hidden", action=argparse.BooleanOptionalAction, default=True,
                        help="permute the face-down identities of each archived start within each colour")
    parser.add_argument("--fork-fraction", type=float, default=0.0,
                        help="share of games forked from a recent game of the lane at a different move")
    parser.add_argument("--side-fraction", type=float, default=0.0,
                        help="share of full-search positions that spawn a KataGo side branch (KataGo: 0.025)")
    parser.add_argument("--side-continue", type=float, default=0.25,
                        help="share of side branches searched for one more move")
    parser.add_argument("--fork-priority", choices=("uniform", "surprise"), default="uniform",
                        help="surprise: fork points drawn in proportion to the luck-free two-ply TD error "
                             "|V(t+2) - Q(t, played)| plus --fork-floor (fork where the search misjudged)")
    parser.add_argument("--fork-floor", type=float, default=0.02)
    parser.add_argument("--fork-alternative", choices=("policy", "searched"), default="policy",
                        help="searched: the other move comes from the search policy over the visited root moves")
    parser.add_argument("--fork-min-ply", type=int, default=10)
    parser.add_argument("--fork-max-ply", type=int, default=90)
    parser.add_argument("--start-full-plies", type=int, default=0,
                        help="archive starts and forks: the first N moves get a full search (the start position is "
                             "the one worth a policy target; fast searches train no policy)")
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
    parser.add_argument("--stratified-captures", action=argparse.BooleanOptionalAction,
                        default=defaults.stratified_captures, help="balance dark capture identities within root rounds")
    parser.add_argument("--capture-revisits-only", action=argparse.BooleanOptionalAction, default=False,
                        help="stratify dark victims on repeat visits to the opponent child only")
    parser.add_argument("--paired-private-histories", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tree-keys", type=int, choices=(0, 1, 2), default=defaults.tree_keys,
                        help="0 mover views (original), 1 public opponent nodes, 2 root-relative views")
    parser.add_argument("--fpu-reduction", type=float, default=defaults.fpu_reduction,
                        help="interior first-play urgency; negative keeps 0 for unvisited moves")
    parser.add_argument("--value-offset", type=float, default=defaults.value_offset,
                        help="added to every network value from its mover's side inside the search")
    parser.add_argument("--reveal-expectation", type=int, default=defaults.reveal_expectation,
                        help="flips 1..N plies below the root: first visit backs up the mean over identities")
    args = parser.parse_args(argv)
    if min(args.threads, args.games_per_engine, args.games_per_shard) < 1:
        parser.error("threads, games per engine and games per shard must be positive")
    if min(args.batch_size, args.max_batch_rows) < 1:
        parser.error("batch size and max batch rows must be positive")
    if min(args.graph_row_multiple, args.graph_cache_size) < 1:
        parser.error("graph row multiple and cache size must be positive")
    if (args.cuda_graphs or args.inference_pipeline) and torch.device(args.device).type != "cuda":
        parser.error("CUDA graphs and the inference pipeline require a CUDA device")
    if args.compile and args.cuda_graphs:
        parser.error("--compile cannot be combined with explicit --cuda-graphs")
    if args.inference_pipeline and args.threads < 2:
        parser.error("--inference-pipeline requires at least two lanes")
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
