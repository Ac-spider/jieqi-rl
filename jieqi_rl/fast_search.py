"""Native Jieqi search with network inference supplied by Python."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
import ctypes as ct
from dataclasses import dataclass
from functools import cache
import operator
import os
from pathlib import Path
import sys

import numpy as np

from .az_search import RootBudget, SearchResult
from .encoded_observation import ACTIONS, GLOBAL_FEATURES, HISTORY_LENGTH, SQUARES, EncodedObservation
from .game import EVENT_BYTES, Game, Setup


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Search settings shared by the self-play and single-root engines."""

    simulations: int = 64
    candidates: int = 4
    fast_simulations: int = 16
    fast_candidates: int = 2
    full_fraction: float = 1.0
    opening_plies: int = 0
    temperature: float = 1.0
    max_plies: int = 300
    c_visit: float = 50.0
    c_scale: float = 0.1
    gumbel_scale: float = 1.0
    c_puct: float = 1.5
    max_simulations: int | None = None
    adaptive_margin: float = 0.15
    batch_size: int = 128
    tactical: bool = False
    # Root moves of hidden pieces reveal identities from a stratified sequence over the worlds of one search,
    # rather than one independent draw per world, so few reveals per candidate no longer decide its Q by luck.
    # Off by default so arenas and benchmarks keep the plain search unless they ask; self-play turns it on.
    stratified_reveals: bool = False
    # Balance the identities of enemy dark victims over each group of root worlds.
    stratified_captures: bool = False
    # Request the revisit-only sampler (takes precedence over stratified_captures).
    capture_revisits_only: bool = False
    paired_private_histories: bool = False
    # Tree keys: 0 keys every node by its mover's own view (the original search); 1 keys the opponent's nodes
    # by the public history; 2 keys every node by its mover's view with private captures from before the root
    # masked. 1 and 2 let worlds that differ only in which of the mover's hidden pieces the opponent took share
    # one opponent node instead of opening a fresh node per world.
    tree_keys: int = 0
    # Interior PUCT first-play urgency: negative keeps 0 for unvisited moves (the original search); otherwise an
    # unvisited move scores the node's network value minus fpu_reduction * sqrt(visited prior mass).
    fpu_reduction: float = -1.0
    # Added to every network value from its mover's side before it enters the tree (clamped to [-1, 1]). A value
    # head pessimistic for the side to move by b makes odd-ply leaves look better than even ones by 2b; an
    # offset of b cancels that. 0 keeps the network's values.
    value_offset: float = 0.0
    # Reveal expectation: the first visit of a flip 1..N plies below the root evaluates every identity the piece
    # can have and backs up their probability-weighted mean (a chance layer); 0 keeps one sampled identity.
    reveal_expectation: int = 0


@dataclass(frozen=True, slots=True)
class PlayedPosition:
    observation: EncodedObservation
    policy: np.ndarray
    root_value: float
    full: bool
    selected_action: int
    game_id: int
    ply: int
    simulations: int
    checkpoint_step: int = -1
    # Root visits per legal action, and the mover-side Q of each visited action (NaN when unvisited).
    visits: np.ndarray | None = None
    action_q: np.ndarray | None = None
    actor_id: int = 0  # the root evaluator's weight digest, set by the self-play worker


@dataclass(frozen=True, slots=True)
class FinishedGame:
    game_id: int
    seed: int
    actions: np.ndarray
    outcome: int
    capped: bool


class EncodedBatch(Sequence[EncodedObservation]):
    """Borrowed request views, valid until the engine's next request.

    History and legal rows are left-aligned. Counts mark each row's valid prefix.
    The legal matrix width is the largest count in this batch, padded with ACTIONS.
    History cells outside the valid prefix are unspecified.
    """

    def __init__(self, source: _RowBuffer, count: int):
        self.board = source.board[:count]
        self.global_features = source.global_features[:count]
        self.history = source.history[:count]
        self.history_counts = source.history_counts[:count]
        self.black_to_move = source.black_to_move[:count]
        self.legal_counts = source.legal_counts[:count]
        self.legal_actions = source.legal[:count, :int(self.legal_counts.max(initial=0))]

    def __len__(self) -> int:
        return len(self.board)

    def __getitem__(self, index: int | slice) -> EncodedObservation | list[EncodedObservation]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return EncodedObservation(
            self.board[index], self.global_features[index],
            self.history[index, :int(self.history_counts[index])], bool(self.black_to_move[index]),
            self.legal_actions[index, :int(self.legal_counts[index])],
        )


def _integer(value: int, low: int, high: int, name: str) -> int:
    value = operator.index(value)
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return value


def _seed(value: int) -> int:
    return _integer(value, 0, 2**64 - 1, "seed")


def _setup(setup_or_seed: Setup | int) -> Setup:
    return setup_or_seed if isinstance(setup_or_seed, Setup) else Setup.from_seed(_seed(setup_or_seed))


def _library_path() -> Path:
    name = {"win32": "jieqi_selfplay.dll", "darwin": "libjieqi_selfplay.dylib"}.get(
        sys.platform, "libjieqi_selfplay.so",
    )
    default = Path(__file__).resolve().parents[1] / ".deps" / "referee" / name
    return Path(os.environ.get("JIEQI_SELFPLAY_LIBRARY", default)).resolve()


def _float_buffer(array: np.ndarray) -> np.ndarray:
    """Pass aligned strided logits and values directly, including interleaved Actor output."""
    array = np.require(array, dtype=np.float32, requirements=["A"])
    if any(stride < 0 or stride % array.itemsize for stride in array.strides):
        array = array.copy(order="C")
    return array


def _element_strides(array: np.ndarray) -> tuple[int, ...]:
    return tuple(stride // array.itemsize for stride in array.strides)


_UINT8 = ct.c_uint8
_INT8 = ct.c_int8
_INT16 = ct.c_int16
_INT32 = ct.c_int32
_UINT32 = ct.c_uint32
_UINT64 = ct.c_uint64
_SIZE = ct.c_size_t
_PTR = ct.c_void_p
_MAX_INT32 = 2**31 - 1
_MAX_LEGAL = 16 * 17
_ONGOING = 2
# ABI 2 completes unvisited actions in the search policy with v_mix; ABI 1 used the raw network value.
# ABI 3 adds stratified reveals for root moves of hidden pieces (SearchConfig.stratified_reveals).
# ABI 4 adds stratified_captures to the native config.
# ABI 5 adds paired_private_histories and capture_revisits_only.
# ABI 6 adds tree_keys, fpu_reduction and value_offset; ABI 7 adds reveal_expectation.
_ABI_VERSION = 7
POLICY_TARGET_VERSION = 2


class _Rows(ct.Structure):
    _fields_ = [
        ("board", _PTR), ("global_features", _PTR), ("history", _PTR),
        ("black_to_move", _PTR), ("legal", _PTR), ("history_count", _PTR),
        ("legal_count", _PTR), ("capacity", _SIZE), ("legal_stride", _SIZE),
    ]


class _State(ct.Structure):
    _fields_ = [
        ("ply", _UINT32), ("no_capture_plies", _UINT32), ("occurrences", _UINT32),
        ("outcome", _INT8), ("turn", _UINT8), ("in_check", _UINT8),
    ]


class _Budget(ct.Structure):
    _fields_ = [("simulations", _INT32), ("candidates", _INT32), ("max_simulations", _INT32)]


class _Config(ct.Structure):
    _fields_ = [
        ("full", _Budget), ("fast", _Budget), ("opening_plies", _INT32),
        ("max_plies", _INT32), ("batch_size", _INT32), ("full_fraction", ct.c_double),
        ("temperature", ct.c_double), ("c_visit", ct.c_double), ("c_scale", ct.c_double),
        ("gumbel_scale", ct.c_double), ("c_puct", ct.c_double), ("adaptive_margin", ct.c_double),
        ("tactical", _UINT8), ("selfplay", _UINT8), ("stratified_reveals", _UINT8), ("stratified_captures", _UINT8),
        ("paired_private_histories", _UINT8), ("capture_revisits_only", _UINT8), ("tree_keys", _UINT8),
        ("fpu_reduction", ct.c_double), ("value_offset", ct.c_double), ("reveal_expectation", _UINT8),
    ]


class _Position(ct.Structure):
    _fields_ = [
        ("game_id", _UINT64), ("ply", _UINT32), ("trace_count", _UINT32),
        ("value", ct.c_float), ("selected", _INT16), ("proven", _INT8), ("full", _UINT8),
    ]


class _Finished(ct.Structure):
    _fields_ = [
        ("game_id", _UINT64), ("seed", _UINT64), ("action_count", _SIZE),
        ("outcome", _INT8), ("capped", _UINT8),
    ]


def _budget(simulations: int, candidates: int, maximum: int | None) -> _Budget:
    return _Budget(
        _integer(simulations, 1, _MAX_INT32, "simulations"),
        _integer(candidates, 1, _MAX_INT32, "candidates"),
        0 if maximum is None else _integer(maximum, simulations, _MAX_INT32, "max_simulations"),
    )


class _RowBuffer:
    def __init__(self, capacity: int):
        self.board = np.empty((capacity, SQUARES), dtype=np.uint8)
        self.global_features = np.empty((capacity, GLOBAL_FEATURES), dtype=np.float32)
        self.history = np.empty((capacity, HISTORY_LENGTH, EVENT_BYTES), dtype=np.uint8)
        self.black_to_move = np.empty(capacity, dtype=np.bool_)
        self.legal = np.empty((capacity, _MAX_LEGAL), dtype=np.int16)
        self.history_counts = np.empty(capacity, dtype=np.uint16)
        self.legal_counts = np.empty(capacity, dtype=np.uint16)
        self.rows = _Rows(
            self.board.ctypes.data, self.global_features.ctypes.data, self.history.ctypes.data,
            self.black_to_move.ctypes.data, self.legal.ctypes.data, self.history_counts.ctypes.data,
            self.legal_counts.ctypes.data, capacity, _MAX_LEGAL,
        )


@cache
def _load_library(path: Path) -> ct.CDLL:
    if not path.is_file():
        raise FileNotFoundError(f"Missing self-play library {path}. Run python scripts/build_selfplay.py.")
    lib = ct.CDLL(str(path))
    lib.js_abi_version.argtypes = []
    lib.js_abi_version.restype = _UINT32
    if lib.js_abi_version() != _ABI_VERSION:
        raise RuntimeError(f"Incompatible self-play library {path}. Run python scripts/build_selfplay.py.")

    pointer = ct.POINTER
    text = ct.c_char_p
    signatures = {
        "game_create": [text, pointer(_PTR)],
        "game_step": [_PTR, _INT16],
        "game_state": [_PTR, pointer(_State)],
        "game_encode": [_PTR, ct.c_int, pointer(_Rows)],
        "game_truth": [_PTR, _PTR],
        "game_public": [_PTR, _PTR],
        "game_packed": [_PTR, ct.c_int, _PTR, _SIZE],
        "game_redeal": [_PTR, _UINT64, pointer(_PTR)],
        "game_assign_dark": [_PTR, ct.c_int, _UINT8, _UINT64, pointer(_PTR)],
        "engine_create": [pointer(_Config), _UINT64, pointer(_PTR)],
        "engine_add_game": [_PTR, text, _UINT64, pointer(_UINT64)],
        "engine_add_search": [_PTR, _PTR, pointer(_Budget), _PTR, _SIZE, _UINT8, pointer(_UINT64)],
        "engine_request": [_PTR, pointer(_Rows), pointer(_SIZE)],
        "engine_respond": [_PTR, _PTR, _SIZE, _SIZE, _SIZE, _SIZE, _PTR, _SIZE],
        "engine_position": [_PTR, pointer(_Rows), pointer(_Position), _PTR, _PTR, _PTR, pointer(_UINT8)],
        "engine_block": [_PTR, _SIZE, pointer(_UINT32), pointer(_SIZE), _PTR, _PTR, _SIZE],
        "engine_pop_position": [_PTR],
        "engine_finished": [_PTR, pointer(_Finished), _PTR, _SIZE, pointer(_UINT8)],
        "engine_stats": [_PTR, pointer(_UINT64), pointer(_SIZE)],
    }
    streaming_signatures = {
        "engine_stream_request": signatures["engine_request"],
        "engine_stream_respond": [*signatures["engine_respond"], _INT32],
        "engine_stream_pop_position": [_PTR, pointer(_INT32)],
    }
    if hasattr(lib, "js_engine_add_game_from"):  # optional: libraries before Go-Exploit lack it
        signatures["engine_add_game_from"] = [_PTR, _PTR, _UINT64, _PTR, _SIZE, _UINT32, _UINT8, pointer(_UINT64)]
    # The streaming ABI extends version 1. Nonstreaming callers can still use an older library.
    signatures.update({name: args for name, args in streaming_signatures.items() if hasattr(lib, f"js_{name}")})
    for name, args in signatures.items():
        function = getattr(lib, f"js_{name}")
        function.argtypes = [*args, _PTR, _SIZE]
        function.restype = ct.c_int
    for name in ("js_game_destroy", "js_engine_destroy"):
        function = getattr(lib, name)
        function.argtypes = [_PTR]
        function.restype = None
    return lib


class _Handle:
    _kind: str

    def __init__(self) -> None:
        self._lib = _load_library(_library_path())
        self._error = ct.create_string_buffer(512)
        self._handle = _PTR()

    def _open(self) -> _PTR:
        if not self._handle:
            raise RuntimeError(f"{type(self).__name__} is closed")
        return self._handle

    def _call(self, operation: str, *args) -> None:
        function = getattr(self._lib, f"js_{self._kind}_{operation}")
        if function(*args, self._error, len(self._error)):
            raise RuntimeError(self._error.value.decode("utf-8", errors="replace"))

    def close(self) -> None:
        if handle := getattr(self, "_handle", None):
            self._handle = _PTR()
            getattr(self._lib, f"js_{self._kind}_destroy")(handle)

    def __del__(self) -> None:
        self.close()

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *_):
        self.close()


class FastGame(_Handle):
    """A native game initialized with a standard Jieqi deal and exact hidden identities."""

    _kind = "game"

    def __init__(self, setup_or_seed: Setup | int):
        super().__init__()
        self._cached_state: _State | None = None
        self._call("create", _setup(setup_or_seed).truth_string().encode("ascii"), ct.byref(self._handle))

    @classmethod
    def from_seed(cls, seed: int, actions: Sequence[int] = ()) -> FastGame:
        return cls._replay(seed, actions)

    @classmethod
    def from_game(
        cls, game: Game, *, seed: int | None = None, actions: Sequence[int] | None = None,
    ) -> FastGame:
        """Mirror a live Python game from its deal and action history."""
        # Game has no public deal accessor. Its initial setup can also carry an explicit deal.
        setup = game._record.setup if seed is None else seed
        if actions is None:
            actions = tuple(move.origin * SQUARES + move.destination for move in game.observe().history)
        return cls._replay(setup, actions)

    @classmethod
    def _replay(cls, setup: Setup | int, actions: Sequence[int]) -> FastGame:
        native = cls(setup)
        try:
            for action in actions:
                native.step(action)
        except BaseException:
            native.close()
            raise
        return native

    def step(self, action: int) -> None:
        action = _integer(action, 0, ACTIONS - 1, "action")
        self._call("step", self._open(), action)
        self._cached_state = None

    def _state(self) -> _State:
        handle = self._open()
        if self._cached_state is None:
            result = _State()
            self._call("state", handle, ct.byref(result))
            self._cached_state = result
        return self._cached_state

    @property
    def turn(self) -> int:
        return self._state().turn

    @property
    def ply(self) -> int:
        return self._state().ply

    @property
    def outcome(self) -> int | None:
        result = self._state().outcome
        return None if result == _ONGOING else result

    @property
    def no_capture_plies(self) -> int:
        return self._state().no_capture_plies

    @property
    def in_check(self) -> bool:
        return bool(self._state().in_check)

    @property
    def position_occurrences(self) -> int:
        return self._state().occurrences

    def encode(self, viewer: int | None = None) -> EncodedObservation:
        """Encode the mover's view. Another viewer may be selected for diagnostics."""
        viewer = -1 if viewer is None else _integer(viewer, 0, 1, "viewer")
        output = _RowBuffer(1)
        self._call("encode", self._open(), viewer, ct.byref(output.rows))
        return EncodedBatch(output, 1)[0]

    @property
    def legal_actions(self) -> tuple[int, ...]:
        return tuple(self.encode().legal_actions.tolist())

    def _board(self, operation: str) -> str:
        buffer = ct.create_string_buffer(SQUARES)
        self._call(operation, self._open(), buffer)
        return buffer.raw.decode("ascii")

    @property
    def truth(self) -> str:
        """Referee-only board with all dark identities visible."""
        return self._board("truth")

    @property
    def public_board(self) -> str:
        return self._board("public")

    def packed_history(self, viewer: int) -> bytes:
        """Absolute coordinates, with CAPTURER_ONLY visibility for the specified player."""
        viewer = _integer(viewer, 0, 1, "viewer")
        buffer = ct.create_string_buffer(self.ply * EVENT_BYTES)
        self._call("packed", self._open(), viewer, buffer, len(buffer))
        return buffer.raw

    def redeal(self, seed: int) -> FastGame:
        """Sample a new deal conditioned on everything the mover can see."""
        world = type(self).__new__(type(self))
        world._lib = self._lib
        world._error = ct.create_string_buffer(512)
        world._handle = _PTR()
        world._cached_state = self._state()
        self._call("redeal", self._open(), _seed(seed), ct.byref(world._handle))
        return world

    def assign_dark(self, square: int, identity: int, seed: int = 0) -> FastGame:
        """A copy where the mover's hidden piece on square has identity 1-6, swapped with another of its holders."""
        world = type(self).__new__(type(self))
        world._lib = self._lib
        world._error = ct.create_string_buffer(512)
        world._handle = _PTR()
        world._cached_state = self._state()
        self._call("assign_dark", self._open(), _integer(square, 0, 89, "square"),
                   _integer(identity, 1, 6, "identity"), _seed(seed), ct.byref(world._handle))
        return world


SearchBlock = tuple[tuple[int, ...], int, tuple[float, ...]]


@dataclass(frozen=True, slots=True)
class SearchReport:
    game_id: int
    result: SearchResult
    # Entries are (root action slots, shared world ID, backed-up root-side returns).
    trace: tuple[SearchBlock, ...]


class FastEngine(_Handle):
    """Drive concurrent native searches on one thread using request, respond and harvest.

    ``capacity`` is the number of live games or evaluation roots. ``request_capacity``
    optionally splits a network batch into smaller requests without changing the search
    wave. Requests contain at most ``config.batch_size`` rows. Each engine belongs to
    one caller at a time. Native work releases the GIL.

    With ``streaming=True``, a request also yields zero rows when finished games
    leave slots to refill before the next round. Harvest before requesting again.
    """

    _kind = "engine"

    def __init__(
        self, config: SearchConfig = SearchConfig(), *, capacity: int = 1, seed: int = 0,
        selfplay: bool = True, request_capacity: int | None = None, streaming: bool = False,
    ):
        super().__init__()
        if streaming and not selfplay:
            raise ValueError("Streaming requires a self-play engine")
        if streaming and not hasattr(self._lib, "js_engine_stream_request"):
            raise RuntimeError("The self-play library lacks streaming support. Run python scripts/build_selfplay.py.")
        self.capacity = _integer(capacity, 1, _MAX_INT32, "capacity")
        self.config = config
        self._selfplay = selfplay
        self._streaming = streaming
        full = _budget(config.simulations, config.candidates, config.max_simulations)
        fast = _budget(config.fast_simulations, config.fast_candidates, None)
        native = _Config(
            full, fast, _integer(config.opening_plies, 0, _MAX_INT32, "opening_plies"),
            _integer(config.max_plies, 1, _MAX_INT32, "max_plies"),
            _integer(config.batch_size, 1, _MAX_INT32, "batch_size"), config.full_fraction,
            config.temperature, config.c_visit, config.c_scale, config.gumbel_scale, config.c_puct,
            config.adaptive_margin, bool(config.tactical), bool(selfplay), bool(config.stratified_reveals),
            bool(config.stratified_captures), bool(config.paired_private_histories), bool(config.capture_revisits_only),
            _integer(config.tree_keys, 0, 2, "tree_keys"), float(config.fpu_reduction), float(config.value_offset),
            _integer(config.reveal_expectation, 0, 64, "reveal_expectation"),
        )
        if request_capacity is None:
            width = max(min(full.simulations, full.candidates), min(fast.simulations, fast.candidates))
            request_capacity = self.capacity * min(width, _MAX_LEGAL)
        request_capacity = _integer(min(request_capacity, native.batch_size), 1, _MAX_INT32, "request_capacity")
        self._call("create", ct.byref(native), _seed(seed), ct.byref(self._handle))
        self._requests = _RowBuffer(request_capacity)
        self._request_count = _SIZE()
        self._pending_width = 0
        self._position_rows = _RowBuffer(1)
        self._policy = np.empty(_MAX_LEGAL, dtype=np.float32)
        self._visits = np.empty(_MAX_LEGAL, dtype=np.int32)
        self._action_q = np.empty(_MAX_LEGAL, dtype=np.float64)
        self._finished_actions = np.empty(config.max_plies, dtype=np.int16) if selfplay else None

    def _check_slot(self) -> None:
        if self.active_games >= self.capacity:
            raise RuntimeError("All engine slots are occupied")

    def add_game(self, setup_or_seed: Setup | int, seed: int | None = None) -> int:
        """Start a new game in a free slot and return its engine-local ID.

        A seeded setup carries its seed. An explicit unseeded setup takes a seed label
        from the caller for the finished-game record.
        """
        if not self._selfplay:
            raise RuntimeError("add_game requires a self-play engine")
        self._check_slot()
        setup = _setup(setup_or_seed)
        if seed is None:
            seed = setup.seed
        if seed is None:
            raise ValueError("Provide a seed label for an explicit unseeded setup")
        game_id = _UINT64()
        self._call("add_game", self._open(), setup.truth_string().encode("ascii"), _seed(seed), ct.byref(game_id))
        return game_id.value

    def add_game_from(self, game: FastGame, seed: int, actions: Sequence[int], *, extra_plies: int = 0,
                      full_plies: int = 0) -> int:
        """Continue a self-play game from a copy of ``game``, reached from deal ``seed`` by ``actions``.

        The finished record keeps ``actions`` as its first moves, so it replays from the seed. Only the
        positions searched from this point on are emitted (Go-Exploit start states and game forks).
        ``extra_plies`` > 0 ends the game, recorded as capped, after that many moves (a side branch, whose value
        target is then its own search value); the first ``full_plies`` moves from here get a full search.
        """
        if not self._selfplay:
            raise RuntimeError("add_game_from requires a self-play engine")
        if not hasattr(self._lib, "js_engine_add_game_from"):
            raise RuntimeError("The self-play library lacks add_game_from. Run python scripts/build_selfplay.py.")
        if game._lib is not self._lib:
            raise ValueError("The game and engine must use the same native library")
        self._check_slot()
        prefix = np.ascontiguousarray(actions, dtype=np.int16)
        game_id = _UINT64()
        self._call("add_game_from", self._open(), game._open(), _seed(seed),
                   prefix.ctypes.data if len(prefix) else None, len(prefix),
                   _integer(extra_plies, 0, 2**32 - 1, "extra_plies"), _integer(full_plies, 0, 255, "full_plies"),
                   ct.byref(game_id))
        return game_id.value

    def add_search(
        self, game: FastGame, *, budget: RootBudget | None = None, noise: np.ndarray | None = None,
        record_trace: bool = False,
    ) -> int:
        """Queue a search on a copy of ``game`` and return its engine-local ID."""
        if self._selfplay:
            raise RuntimeError("add_search requires an evaluation engine")
        if game._lib is not self._lib:
            raise ValueError("The game and engine must use the same native library")
        self._check_slot()
        native = None if budget is None else _budget(budget.simulations, budget.candidates, budget.max_simulations)
        if noise is not None:
            noise = np.require(noise, dtype=np.float64, requirements=["A", "C"])
            if noise.ndim != 1:
                raise ValueError("noise must contain one value per root legal action")
        game_id = _UINT64()
        self._call(
            "add_search", self._open(), game._open(), None if native is None else ct.byref(native),
            None if noise is None else noise.ctypes.data, 0 if noise is None else len(noise),
            bool(record_trace), ct.byref(game_id),
        )
        return game_id.value

    def request(self) -> EncodedBatch:
        """Advance wave processing and borrow the rows that need network evaluation."""
        operation = "stream_request" if self._streaming else "request"
        self._call(operation, self._open(), ct.byref(self._requests.rows), ct.byref(self._request_count))
        batch = EncodedBatch(self._requests, self._request_count.value)
        self._pending_width = batch.legal_actions.shape[1]
        return batch

    def respond(self, logits: np.ndarray, values: np.ndarray, *, checkpoint_step: int = -1) -> None:
        """Supply packed logits and mover-side expected outcomes, tagging any streaming roots."""
        handle = self._open()
        rows = self._request_count.value
        if not rows:
            raise RuntimeError("No network request is pending")
        logits, values = _float_buffer(logits), _float_buffer(values)
        if (logits.ndim != 2 or logits.shape[0] != rows or logits.shape[1] < self._pending_width
                or values.shape != (rows,)):
            raise ValueError("Expected packed logits for all requested legal moves and one value per row")
        args = (handle, logits.ctypes.data, rows, logits.shape[1], *_element_strides(logits),
                values.ctypes.data, *_element_strides(values))
        if self._streaming:
            self._call("stream_respond", *args, _integer(checkpoint_step, -1, _MAX_INT32, "checkpoint_step"))
        else:
            if checkpoint_step != -1:
                raise ValueError("Checkpoint steps require a streaming engine")
            self._call("respond", *args)
        self._request_count.value = 0

    def _peek_position(self) -> _Position | None:
        info, found = _Position(), _UINT8()
        self._call(
            "position", self._open(), ct.byref(self._position_rows.rows), ct.byref(info),
            self._policy.ctypes.data, self._visits.ctypes.data,
            self._action_q.ctypes.data, ct.byref(found),
        )
        return info if found.value else None

    def harvest(self) -> tuple[list[PlayedPosition], list[FinishedGame]]:
        """Drain played positions and finished games into independently owned buffers."""
        if not self._selfplay:
            raise RuntimeError("harvest requires a self-play engine")
        handle = self._open()
        checkpoint_step = _INT32(-1)
        pop_args = ("stream_pop_position", handle, ct.byref(checkpoint_step)) if self._streaming else (
            "pop_position", handle,
        )
        positions: list[PlayedPosition] = []
        while (info := self._peek_position()) is not None:
            row = EncodedBatch(self._position_rows, 1)[0]
            count = len(row.legal_actions)
            self._call(*pop_args)
            visits = self._visits[:count].copy()
            positions.append(PlayedPosition(
                row, self._policy[:count], info.value, bool(info.full), info.selected,
                info.game_id, info.ply, int(visits.sum()), checkpoint_step.value,
                visits, self._action_q[:count].astype(np.float32),
            ))
            self._position_rows = _RowBuffer(1)
            self._policy = np.empty(_MAX_LEGAL, dtype=np.float32)

        games: list[FinishedGame] = []
        info, found = _Finished(), _UINT8()
        while True:
            actions = self._finished_actions
            self._call("finished", handle, ct.byref(info), actions.ctypes.data, len(actions), ct.byref(found))
            if not found.value:
                return positions, games
            games.append(FinishedGame(info.game_id, info.seed, actions[:info.action_count], info.outcome, bool(info.capped)))
            self._finished_actions = np.empty(len(actions), dtype=np.int16)

    def harvest_search(self) -> SearchReport | None:
        """Pop the next completed evaluation root and its requested block trace."""
        if self._selfplay:
            raise RuntimeError("harvest_search requires an evaluation engine")
        handle = self._open()
        if (info := self._peek_position()) is None:
            return None
        count = int(self._position_rows.legal_counts[0])
        result = SearchResult(
            tuple(self._position_rows.legal[0, :count].tolist()), tuple(self._visits[:count].tolist()), info.value,
            tuple(self._policy[:count].tolist()), info.selected,
            tuple(None if np.isnan(value) else value for value in self._action_q[:count].tolist()),
            None if info.proven == _ONGOING else info.proven,
        )
        trace: list[SearchBlock] = []
        if info.trace_count:
            slots = np.empty(count, dtype=np.int32)
            returns = np.empty(count, dtype=np.float64)
            world, size = _UINT32(), _SIZE()
            for block in range(info.trace_count):
                self._call("block", handle, block, ct.byref(world), ct.byref(size), slots.ctypes.data,
                           returns.ctypes.data, count)
                trace.append((tuple(slots[:size.value].tolist()), world.value, tuple(returns[:size.value].tolist())))
        self._call("pop_position", handle)
        return SearchReport(info.game_id, result, tuple(trace))

    def _stats(self) -> tuple[int, int]:
        simulations, active = _UINT64(), _SIZE()
        self._call("stats", self._open(), ct.byref(simulations), ct.byref(active))
        return simulations.value, active.value

    @property
    def active_games(self) -> int:
        return self._stats()[1]

    @property
    def simulations(self) -> int:
        return self._stats()[0]


EncodedEvaluator = Callable[[EncodedBatch], tuple[np.ndarray, np.ndarray]]


class FastSearch:
    """Evaluate or play a single live game with an encoded, packed evaluator."""

    def __init__(
        self, evaluator: EncodedEvaluator, config: SearchConfig = SearchConfig(gumbel_scale=0.0, tactical=True),
        *, seed: int = 0,
    ):
        self.evaluator = evaluator
        self.config = config
        self._next_seed = _seed(seed)
        self.last_trace: tuple[SearchBlock, ...] = ()

    def evaluate(
        self, game: Game | FastGame, *, seed: int | None = None, actions: Sequence[int] | None = None,
        budget: RootBudget | None = None, noise: np.ndarray | None = None, record_trace: bool = False,
    ) -> SearchResult:
        """Search a native game or replay a Python game from its setup and moves."""
        self.last_trace = ()
        if isinstance(game, FastGame):
            if seed is not None or actions is not None:
                raise ValueError("seed and actions are only used when mirroring a Python game")
            source = nullcontext(game)
        else:
            source = FastGame.from_game(game, seed=seed, actions=actions)

        with source as native, FastEngine(self.config, seed=self._next_seed, selfplay=False) as engine:
            self._next_seed = (self._next_seed + 1) % 2**64
            engine.add_search(native, budget=budget, noise=noise, record_trace=record_trace)
            while batch := engine.request():
                engine.respond(*self.evaluator(batch))
            report = engine.harvest_search()
            if report is None:
                raise RuntimeError("The engine returned no search result")
            self.last_trace = report.trace
            return report.result

    def action(self, game: Game | FastGame) -> int:
        """Select the Gumbel bracket winner for a live game."""
        selected = self.evaluate(game).selected_action
        if selected is None:
            raise RuntimeError("Search returned no action")
        return selected

    __call__ = action
