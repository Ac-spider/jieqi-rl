"""Exact terminal proofs compare independent branches and the scalar referee."""

from collections import Counter
from contextlib import contextmanager
from random import Random

from jieqi_rl.game import (
    Game, Observation, _ForkableNativeGame, _tactical_outcomes, action_code, load_rules,
)
from jieqi.records import ObservedMove, PoolKnowledge
from jieqi.setup import Color, square


@contextmanager
def fixture(pieces, moves=(), *, candidates=(0, 0, 0, 0, 0, 0), idle=0):
    """A public rules fixture. Synthetic material is supported by jqe."""
    board = ["."] * 90
    for point, piece in pieces.items():
        board[square(point)] = piece
    rules = load_rules()
    with _ForkableNativeGame(rules, "".join(board), idle) as native:
        snapshot = native.snapshot()
        occurrences = Counter({(snapshot.board, snapshot.turn): 1})
        history = []
        for move in moves:
            origin, destination = divmod(action_code(move), 90)
            history.append(ObservedMove(origin, destination, snapshot.turn, None, False, False, None))
            native.advance(move)
            snapshot = native.snapshot()
            occurrences[snapshot.board, snapshot.turn] += 1
        view = Observation(
            turn=int(snapshot.turn is Color.BLACK),
            board=snapshot.board, history=tuple(history),
            pools=(
                PoolKnowledge(Color.RED, candidates, snapshot.board.count("X"), sum(candidates) - snapshot.board.count("X")),
                PoolKnowledge(Color.BLACK, (0, 0, 0, 0, 0, 0), 0, 0),
            ),
            no_capture_plies=snapshot.no_capture_plies,
            legal_actions=tuple(map(action_code, rules.legal_moves(snapshot.board, snapshot.turn))),
        )
        yield native, occurrences, view


def check_move(native, occurrences, view, move, expected):
    actual = native.tactical_outcomes(view, occurrences)
    reference = _tactical_outcomes(load_rules(), native, occurrences, view)
    assert actual == reference
    assert actual[view.legal_actions.index(action_code(move))] == expected


def test_bright_mate_is_proved():
    with fixture({"e0": "K", "e9": "k", "a0": "R", "h8": "R", "e4": "P"}) as args:
        check_move(*args, "a0a9", 1)


def test_stalemate_wins_at_no_capture_limit():
    board = {"d0": "K", "e9": "k", "d8": "R", "f7": "R"}
    with fixture(board, idle=79) as args:
        check_move(*args, "f7f8", 1)
        native, _, _ = args
        with native.fork(()) as played:
            played.advance("f7f8")
            snapshot = played.snapshot()
            assert not load_rules().in_check(snapshot.board, Color.BLACK)


def test_dark_move_requires_every_possible_reveal_to_agree():
    board = {"e0": "K", "e9": "k", "a0": "X", "h8": "R", "e4": "P"}
    with fixture(board, candidates=(1, 0, 0, 0, 0, 0)) as args:
        check_move(*args, "a0a9", 1)
    # A rook reveal is mate. With a soldier on a9, Black can move e9d9.
    with fixture(board, candidates=(1, 0, 0, 0, 0, 1)) as args:
        check_move(*args, "a0a9", None)
    # At the clock boundary both reveal alternatives end the game, but one
    # wins and one draws. Neither result is guaranteed.
    with fixture(board, candidates=(1, 0, 0, 0, 0, 1), idle=79) as args:
        check_move(*args, "a0a9", None)
    with fixture(board, candidates=(0, 0, 0, 0, 0, 1), idle=79) as args:
        check_move(*args, "a0a9", 0)


def test_third_repetition_uses_full_native_responsibility():
    # Red checks every turn. The quiet Black move f9e9 triggers Red's loss.
    moves = ("f7e7", "e9f9", "e7f7", "f9e9", "f7e7", "e9f9", "e7f7")
    with fixture({"d0": "K", "e9": "k", "f7": "R"}, moves) as args:
        check_move(*args, "f9e9", 1)
        # Check that querying next states did not modify the native ledger.
        native, _, view = args
        assert native.snapshot().board == view.board
        assert native.snapshot().plies == len(moves)
    # With Black giving every check, the completing Black check loses.
    moves = ("e0f0", "e2f2", "f0e0", "f2e2", "e0f0", "e2f2", "f0e0")
    with fixture({"e0": "K", "d9": "k", "e2": "r"}, moves) as args:
        check_move(*args, "f2e2", -1)


def test_actual_deal_and_private_capture_do_not_change_proofs():
    with Game(127) as game:
        game.step(action_code("b2b9"))
        view = game.observe()
        assert view.history[-1].captured_was_hidden
        assert view.history[-1].captured_identity is None
        root_truth = game.truth
        original = game.tactical_outcomes()
        assert len(original) == len(view.legal_actions)
        rng = Random(592)
        identities = set()
        for _ in range(8):
            with game.redeal(rng) as possible:
                assert possible.observe() == view
                identities.add(possible.observe(0).history[-1].captured_identity)
                assert possible.tactical_outcomes() == original
        assert len(identities) > 1
        assert game.observe() == view
        assert game.truth == root_truth


def test_batched_proofs_match_scalar_path_over_reachable_roots():
    rng = Random(1029)
    for seed in (17, 421):
        with Game(seed) as game:
            for index in range(150):
                view = game.observe()
                if not view.legal_actions:
                    assert game.tactical_outcomes() == ()
                    break
                if index % 5 == 0:
                    assert game.tactical_outcomes() == _tactical_outcomes(
                        game._rules, game._native, game._occurrences, view,
                    )
                game.step(rng.choice(view.legal_actions))
