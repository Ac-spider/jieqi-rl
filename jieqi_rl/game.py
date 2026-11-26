"""Fixed-deal referee and player-only observations for training and search."""

from collections import Counter
import ctypes as ct
from dataclasses import dataclass, field, replace
from functools import cache
import os
from pathlib import Path
from random import Random
import sys


_ROOT = Path(__file__).resolve().parents[1]
_SOURCE = Path(os.environ.get("JIEQI_REFEREE_ROOT", _ROOT / ".deps" / "jqe")).resolve()
if not (_SOURCE / "jieqi" / "native.py").is_file():
    raise ImportError("Run python scripts/bootstrap_referee.py to fetch the pinned Jieqi referee.")
sys.path.insert(0, str(_SOURCE))
from jieqi.native import BasicStatus, GameStatus, NativeGame, NativeRules  # noqa: E402
from jieqi.records import CaptureVisibility, ObservedMove, PoolKnowledge, RefereeRecord  # noqa: E402
from jieqi.records import Observation as RefereeObservation  # noqa: E402
from jieqi.setup import (  # noqa: E402
    INVENTORY, POOL_KINDS, Color, Kind, Piece, Setup, coordinate,
    dark_role as _dark_role, square, start_squares,
)


_COLORS = (Color.RED, Color.BLACK)
_KIND_INDEX = {kind: index for index, kind in enumerate(POOL_KINDS)}
# Compact history codes shared with the model. Kind is a StrEnum, so either key type works.
KIND_CODES = {kind: code for code, kind in enumerate("RNBACPK", start=1)}
UNKNOWN_CAPTURE = 8  # Something was captured, but this viewer never learns what.
EVENT_BYTES = 6
_OUTCOMES = {
    GameStatus.ONGOING: None,
    GameStatus.DRAW: 0,
    GameStatus.RED_LOSES: -1,
    GameStatus.BLACK_LOSES: 1,
}


@cache
def dark_role(index: int) -> Kind:
    """Nominal first-move kind inferred from a dark piece's start square."""
    return _dark_role(Color.RED if index < 45 else Color.BLACK, index)


def action_token(action: int) -> str:
    if type(action) is not int or not 0 <= action < 8100:
        raise ValueError("expected a source/destination action in [0, 8100)")
    origin, destination = divmod(action, 90)
    return coordinate(origin) + coordinate(destination)


def action_code(token: str) -> int:
    if len(token) != 4:
        raise ValueError("expected exactly four move coordinates")
    return square(token[:2]) * 90 + square(token[2:])


def pack_event(move: ObservedMove) -> bytes:
    """One observed move as origin, destination, black actor, reveal, capture and dark-capture bytes."""
    captured = KIND_CODES.get(move.captured_identity, 0)
    if move.captured and not captured:
        captured = UNKNOWN_CAPTURE
    return bytes((
        move.origin, move.destination, move.actor == "black",
        KIND_CODES.get(move.revealed_mover, 0), captured, move.captured_was_hidden,
    ))


@dataclass(frozen=True, slots=True)
class Observation:
    """Observable history plus absolute-board coordinates and draw counters."""

    turn: int
    board: str
    history: tuple[ObservedMove, ...]
    pools: tuple[PoolKnowledge, PoolKnowledge]
    no_capture_plies: int
    legal_actions: tuple[int, ...]
    in_check: bool = False
    position_occurrences: int = 1
    viewer: int | None = None
    # ``history`` packed with pack_event as the game advances, so encoders need not walk it again.
    packed_history: bytes | None = field(default=None, compare=False, repr=False)

    def protocol_moves(self, pad_reveals: bool = False) -> tuple[str, ...]:
        tokens = []
        for event in self.history:
            token = event.protocol_token()
            if pad_reveals and event.revealed_mover is not None and len(token) == 5:
                token += "x"
            tokens.append(token)
        return tuple(tokens)

    def pikafish_fen(self) -> str:
        viewer = self.turn if self.viewer is None else self.viewer
        upstream = RefereeObservation(
            _COLORS[viewer], _COLORS[self.turn], self.board, self.pools,
            self.history, self.no_capture_plies, CaptureVisibility.CAPTURER_ONLY,
        )
        return upstream.pikafish_fen()


def _legal_actions(rules: NativeRules, board: str, side: Color) -> tuple[int, ...]:
    """Read ABI v4 move IDs directly, without round-tripping through coordinates."""
    output = (ct.c_uint16 * 8100)()
    count = ct.c_size_t()
    rules._call("jq_legal_moves", *rules._board_args(board, side), output, len(output), ct.byref(count))
    if count.value > len(output):
        raise RuntimeError("native move count exceeded output capacity")
    return tuple(output[:count.value])


@cache
def load_rules() -> NativeRules:
    if sys.platform == "win32":
        name = "jieqi_rules.dll"
    elif sys.platform == "darwin":
        name = "libjieqi_rules.dylib"
    else:
        name = "libjieqi_rules.so"
    library = Path(os.environ.get("JIEQI_NATIVE_LIBRARY", _ROOT / ".deps" / "referee" / name))
    if not library.is_file():
        raise FileNotFoundError(f"Missing referee library {library}; run python scripts/bootstrap_referee.py.")
    return NativeRules(library)


class _ForkableNativeGame(NativeGame):
    def __init__(self, rules: NativeRules, initial_board: str, no_capture_plies: int = 0):
        self._initial_board = initial_board
        self._initial_no_capture_plies = no_capture_plies
        clone = getattr(rules._lib, "jrl_game_clone", None)
        self._can_clone = clone is not None
        if clone is not None:
            clone.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_char), ct.c_size_t]
            clone.restype = ct.c_int
        tactics = getattr(rules._lib, "jrl_tactical_outcomes", None)
        self._can_tactics = tactics is not None
        if tactics is not None:
            tactics.argtypes = [
                ct.c_void_p, ct.POINTER(ct.c_uint16), ct.c_size_t, ct.c_char_p, ct.c_size_t,
                ct.c_char_p, ct.c_size_t, ct.POINTER(ct.c_int8), ct.POINTER(ct.c_char), ct.c_size_t,
            ]
            tactics.restype = ct.c_int
        super().__init__(rules, initial_board, Color.RED, no_capture_plies)

    def fork(self, history: tuple[ObservedMove, ...]):
        source = self._open()
        if not self._can_clone:
            # An unextended upstream ABI can reconstruct the same public repetition ledger.
            game = self.__class__(self._rules, self._initial_board, self._initial_no_capture_plies)
            try:
                for move in history:
                    token = coordinate(move.origin) + coordinate(move.destination)
                    game.advance(token, move.revealed_mover)
            except BaseException:
                game.close()
                raise
            return game

        game = self.__class__.__new__(self.__class__)
        game._rules, game._handle = self._rules, ct.c_void_p()
        game._initial_board, game._can_clone = self._initial_board, self._can_clone
        game._initial_no_capture_plies = self._initial_no_capture_plies
        game._can_tactics = self._can_tactics
        self._rules._call("jrl_game_clone", source, ct.byref(game._handle))
        return game

    def tactical_outcomes(
        self, view: Observation, occurrences: dict[tuple[str, Color], int]
    ) -> tuple[int | None, ...]:
        if not view.legal_actions:
            return ()
        if not self._can_tactics:
            return _tactical_outcomes(self._rules, self, occurrences, view)
        opponent = _COLORS[1 - view.turn]
        repeated = "".join(board for (board, side), count in occurrences.items()
                           if side == opponent and count >= 2).encode("ascii")
        reveals = "".join(_possible_reveals(view)).encode("ascii")
        count = len(view.legal_actions)
        actions = (ct.c_uint16 * count)(*view.legal_actions)
        output = (ct.c_int8 * count)()
        self._rules._call("jrl_tactical_outcomes", self._open(), actions, count,
                          reveals, len(reveals), repeated, len(repeated) // 90, output)
        return tuple(None if value == 2 else value for value in output)


class Game:
    """The native referee owns legal moves and adjudication, including repetition."""

    def __init__(self, seed: int, *, rules: NativeRules | None = None):
        self._start(Setup.from_seed(seed), rules)

    def _start(self, setup: Setup, rules: NativeRules | None = None) -> None:
        self._rules = load_rules() if rules is None else rules
        self._record = RefereeRecord.start(setup)
        public_board = "".join(piece.code() if piece else "." for piece in setup.board)
        self._native = _ForkableNativeGame(self._rules, public_board)
        self._snapshot = self._native.snapshot()
        self._occurrences = {(public_board, Color.RED): 1}
        initial_pools = tuple(PoolKnowledge(color, INVENTORY, sum(INVENTORY), 0) for color in _COLORS)
        self._pools = (initial_pools, initial_pools)
        self._histories = ((), ())
        self._packed = (b"", b"")
        self._observations = {}
        self._legality = None

    @property
    def turn(self) -> int:
        return int(self._snapshot.turn is Color.BLACK)

    @property
    def outcome(self) -> int | None:
        """Completed result from the red player's perspective."""
        return _OUTCOMES[self._snapshot.status]

    @property
    def truth(self) -> str:
        """The board with every dark piece's identity shown. Referee-only: never give it to a player."""
        return "".join(piece.code(reveal=True) if piece else "." for piece in self._record.board)

    def observe(self, viewer: int | None = None) -> Observation:
        self._native._open()
        viewer = self.turn if viewer is None else viewer
        if type(viewer) is not int or viewer not in (0, 1):
            raise ValueError("viewer must be 0 (red) or 1 (black)")
        if viewer not in self._observations:
            snapshot = self._snapshot
            if self._legality is None:
                legal = _legal_actions(self._rules, snapshot.board, snapshot.turn) if self.outcome is None else ()
                self._legality = legal, self._rules.in_check(snapshot.board, snapshot.turn)
            legal, in_check = self._legality
            self._observations[viewer] = Observation(
                turn=self.turn, board=snapshot.board, history=self._histories[viewer], pools=self._pools[viewer],
                no_capture_plies=snapshot.no_capture_plies, legal_actions=legal, in_check=in_check,
                position_occurrences=self._occurrences[(snapshot.board, snapshot.turn)], viewer=viewer,
                packed_history=self._packed[viewer],
            )
        return self._observations[viewer]

    def tactical_outcomes(self) -> tuple[int | None, ...]:
        """Exact immediate results in mover perspective, aligned with legal actions."""
        return self._native.tactical_outcomes(self.observe(), self._occurrences)

    def step(self, action: int) -> None:
        if self.outcome is not None:
            raise ValueError("cannot move after the game ends")
        token = action_token(action)
        candidate = self._record.record_unchecked_move(token)
        event = candidate.history[-1]
        views = tuple(event.for_player(color, candidate.visibility) for color in _COLORS)
        pools = tuple(_advance_pools(old, view, self.turn) for old, view in zip(self._pools, views))
        self._native.advance(token, event.revealed_mover)
        try:
            snapshot = self._native.snapshot()
        except BaseException:
            self.close()
            raise
        key = snapshot.board, snapshot.turn
        self._occurrences[key] = self._occurrences.get(key, 0) + 1
        self._record, self._snapshot = candidate, snapshot
        self._pools = pools
        self._histories = tuple(history + (view,) for history, view in zip(self._histories, views))
        self._packed = tuple(packed + pack_event(view) for packed, view in zip(self._packed, views))
        self._observations.clear()
        self._legality = None

    def fork(self):
        """Fork a hypothetical world, copying the public history with the project build."""
        game = self.__class__.__new__(self.__class__)
        game._native = self._native.fork(self._histories[0])
        game._rules, game._record, game._snapshot = self._rules, self._record, self._snapshot
        game._pools, game._histories, game._packed = self._pools, self._histories, self._packed
        game._occurrences = self._occurrences.copy()
        game._observations = self._observations.copy()
        game._legality = self._legality
        return game

    def redeal(self, rng: Random):
        """Resample everything the side to move cannot know.

        The result equals ``from_observation(self.observe(), rng)``. The public game is
        shared with a native fork. Only the hidden identities change: pieces that are
        still dark, and the mover's dark pieces whose captured identity only the opponent saw.
        """
        viewer, opponent = self.turn, 1 - self.turn
        history = self._histories[viewer]
        setup = _sample_setup(history, rng)
        record = self._record
        board = [setup.board[index] if piece is not None and piece.hidden else piece
                 for index, piece in enumerate(record.board)]
        truth, theirs = list(record.history), list(self._histories[opponent])
        packed = bytearray(self._packed[opponent])
        own = self._pools[viewer][viewer]
        candidates = list(own.candidates)
        for index, event in enumerate(history):
            if event.captured_was_hidden and event.captured_identity is None:
                piece = setup.board[event.destination]
                truth[index] = replace(truth[index], captured_piece=piece)
                theirs[index] = replace(theirs[index], captured_identity=piece.kind)
                packed[index * EVENT_BYTES + 4] = KIND_CODES[piece.kind]
                candidates[_KIND_INDEX[piece.kind]] -= 1
        # The opponent saw every one of those captures, so nothing of the mover's pool is unknown to it.
        their_view = PoolKnowledge(own.color, tuple(candidates), own.live_hidden_count, 0)

        def per_viewer(mine, other):
            return (mine, other) if viewer == 0 else (other, mine)

        game = self.__class__.__new__(self.__class__)
        game._native = self._native.fork(self._histories[0])
        game._rules, game._snapshot = self._rules, self._snapshot
        game._record = RefereeRecord(setup, tuple(board), tuple(truth), record.visibility, record.no_capture_plies)
        game._pools = per_viewer(self._pools[viewer], per_viewer(their_view, self._pools[opponent][opponent]))
        game._histories = per_viewer(history, tuple(theirs))
        game._packed = per_viewer(self._packed[viewer], bytes(packed))
        game._occurrences = self._occurrences.copy()
        game._observations = {key: view for key, view in self._observations.items() if key == viewer}
        game._legality = self._legality
        return game

    @classmethod
    def from_observation(cls, obs: Observation, rng: Random):
        """Sample all unknown initial squares, including privately captured ones."""
        viewer = obs.turn if obs.viewer is None else obs.viewer
        if viewer != obs.turn:
            raise ValueError("search requires the side-to-move observation")
        game = cls.__new__(cls)
        game._start(_sample_setup(obs.history, rng))
        try:
            for event in obs.history:
                game.step(event.origin * 90 + event.destination)
            if game.observe() != replace(obs, viewer=viewer):
                raise ValueError("the observation is inconsistent with its public and private history")
        except BaseException:
            game.close()
            raise
        return game

    def close(self) -> None:
        self._native.close()

    def __enter__(self):
        self._native._open()
        return self

    def __exit__(self, *_):
        self.close()


def _possible_reveals(view: Observation) -> tuple[Kind, ...]:
    return tuple(kind for kind, count in zip(POOL_KINDS, view.pools[view.turn].candidates) if count)


def _tactical_outcomes(
    rules: NativeRules,
    native: _ForkableNativeGame,
    occurrences: dict[tuple[str, Color], int],
    view: Observation,
) -> tuple[int | None, ...]:
    """A proof must hold for every feasible reveal, including currently unknown captures."""
    side = _COLORS[view.turn]
    opponent = side.opponent
    sign = -1 if view.turn else 1
    identities = _possible_reveals(view)
    outcomes = []
    for action in view.legal_actions:
        origin, destination = divmod(action, 90)
        token = action_token(action)
        capture = view.board[destination] != "."
        no_capture_plies = 0 if capture else view.no_capture_plies + 1
        reveals = identities if view.board[origin] in "Xx" else (None,)
        proven = None
        for reveal in reveals:
            board = rules.apply(view.board, side, token, reveal)
            # The native repetition boundary resets on a capture or reveal.
            # Two earlier matches are necessary for a quiet move to trigger it.
            if not capture and reveal is None and occurrences.get((board, opponent), 0) >= 2:
                with native.fork(view.history) as branch:
                    branch.advance(token)
                    absolute = _OUTCOMES[branch.snapshot().status]
                result = None if absolute is None else sign * absolute
            else:
                status = rules.basic_status(board, opponent, no_capture_plies)
                result = _BASIC_ROOT_RESULTS[status]
            # One continuing or disagreeing outcome admits no exact terminal proof.
            if result is None or (proven is not None and result != proven):
                proven = None
                break
            proven = result
        outcomes.append(proven)
    return tuple(outcomes)


_BASIC_ROOT_RESULTS = {
    BasicStatus.ONGOING: None,
    BasicStatus.LOSS_FOR_SIDE_TO_MOVE: 1,
    BasicStatus.NO_CAPTURE_DRAW: 0,
}


def _advance_pools(
    pools: tuple[PoolKnowledge, PoolKnowledge], view: ObservedMove, actor: int
) -> tuple[PoolKnowledge, PoolKnowledge]:
    def remove_dark(pool: PoolKnowledge, identity: Kind | None) -> PoolKnowledge:
        if identity is None:
            return replace(pool, live_hidden_count=pool.live_hidden_count - 1,
                           unknown_captured_count=pool.unknown_captured_count + 1)
        counts = list(pool.candidates)
        counts[_KIND_INDEX[identity]] -= 1
        return replace(pool, candidates=tuple(counts), live_hidden_count=pool.live_hidden_count - 1)

    updated = list(pools)
    if view.revealed_mover is not None:
        updated[actor] = remove_dark(pools[actor], view.revealed_mover)
    if view.captured_was_hidden:
        defender = 1 - actor
        updated[defender] = remove_dark(pools[defender], view.captured_identity)
    return updated[0], updated[1]


def _sample_setup(history: tuple[ObservedMove, ...], rng: Random) -> Setup:
    known: dict[int, Kind] = {}

    def record_identity(index: int, identity: Kind) -> None:
        if index in known:
            raise ValueError("a starting square cannot reveal two hidden identities")
        known[index] = identity

    for event in history:
        if event.revealed_mover is not None:
            record_identity(event.origin, event.revealed_mover)
        if event.captured_was_hidden and event.captured_identity is not None:
            record_identity(event.destination, event.captured_identity)

    pieces = [None] * 90
    for color, king in ((Color.RED, 4), (Color.BLACK, 85)):
        pieces[king] = Piece(color, Kind.KING, False)
        starts = start_squares(color)
        remaining = Counter(dict(zip(POOL_KINDS, INVENTORY)))
        for index in starts:
            if index in known:
                identity = known.pop(index)
                remaining[identity] -= 1
                pieces[index] = Piece(color, identity, True)
        if any(amount < 0 for amount in remaining.values()):
            raise ValueError("observed hidden identities exceed the initial inventory")
        unknown = list(remaining.elements())
        rng.shuffle(unknown)
        for index in starts:
            if pieces[index] is None:
                pieces[index] = Piece(color, unknown.pop(), True)
    if known:
        raise ValueError("a hidden identity was reported away from its starting square")
    return Setup(tuple(pieces))
