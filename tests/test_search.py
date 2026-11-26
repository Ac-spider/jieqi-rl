from dataclasses import dataclass
from random import Random

import numpy as np
import pytest

from jieqi_rl import search as search_module
from jieqi_rl.game import Game, action_code, load_rules
from jieqi_rl.search import Search


@dataclass(frozen=True)
class _View:
    root: int
    turn: int
    history: tuple[int, ...] = ()
    viewer: int | None = None
    board: str = "." * 90
    pools: tuple = ()
    reveal: int | None = None

    @property
    def legal_actions(self):
        return (7, 1, 9) if not self.history else (10, 11)


@pytest.fixture
def fake_game(monkeypatch):
    class FakeGame:
        root_moves = []
        continuation_moves = []
        open_handles = 0
        terminal_on_seven = False
        vary_world_scores = False

        def __init__(self, root, world):
            self.root = root
            self.world = world
            self.history = []
            self.outcome = None
            type(self).open_handles += 1

        @classmethod
        def from_observation(cls, observation, rng):
            return cls(observation, rng.randrange(2**32))

        def redeal(self, rng):
            assert not self.history
            return type(self)(self.root, rng.randrange(2**32))

        def fork(self):
            assert not self.history
            return type(self)(self.root, self.world)

        def observe(self):
            assert self.outcome is None
            turn = (self.root.turn + len(self.history)) % 2
            reveal = self.world % 4 if self.vary_world_scores else None
            return _View(self.root.root, turn, tuple(self.history), reveal=reveal)

        def step(self, action):
            if not self.history:
                self.root_moves.append((self.root.root, self.world, action))
                if self.terminal_on_seven and action == 7:
                    self.outcome = -1 if self.vary_world_scores and self.world % 2 == 0 else 1
            else:
                self.continuation_moves.append((self.root.root, self.world, action))
            self.history.append(action)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            type(self).open_handles -= 1

    monkeypatch.setattr(search_module, "Game", FakeGame)
    return FakeGame


def _evaluator(calls):
    def evaluate(observations):
        calls.append(tuple(observations))
        logits = np.zeros((len(observations), 8100), dtype=np.float32)
        logits[:, 80] = 100  # The evaluator's highest logit is illegal.
        logits[:, [7, 9, 11]] = [3, 2, 4]
        values = np.full(len(observations), 0.25, dtype=np.float32)
        return logits, values

    return evaluate


def test_search_shares_worlds_and_batches_only_player_observations(fake_game):
    calls = []
    roots = [_View(0, 0), _View(1, 1)]

    scores = Search(
        _evaluator(calls), candidates=2, worlds=3, depth=1, batch_size=3, rng=Random(7)
    ).evaluate(roots)

    for root in roots:
        moves = [move for move in fake_game.root_moves if move[0] == root.root]
        worlds = [world for _, world, action in moves if action == 7]
        assert worlds == [world for _, world, action in moves if action == 9]
        assert len(set(worlds)) == 3  # One replayed deal, then two redeals of it.
        assert {action for _, _, action in moves} == {7, 9}
    assert all(action == 11 for _, _, action in fake_game.continuation_moves)
    assert len(fake_game.continuation_moves) == 12
    assert [len(batch) for batch in calls] == [2, 3, 1, 3, 1]
    first_continuations = [view for batch in calls[1:3] for view in batch]
    assert set(first_continuations) == {
        _View(0, 1, (7,)), _View(0, 1, (9,)), _View(1, 0, (7,)), _View(1, 0, (9,))
    }
    assert scores == [((7, 0.25), (9, 0.25))] * 2
    assert fake_game.open_handles == 0


def test_terminal_and_leaf_scores_use_the_root_perspective(fake_game):
    fake_game.terminal_on_seven = True
    calls = []
    roots = [_View(0, 0), _View(1, 1)]
    search = Search(_evaluator(calls), candidates=2, worlds=2, depth=0, rng=Random(9))

    assert search.evaluate(roots) == [
        ((7, 1.0), (9, -0.25)),
        ((7, -1.0), (9, -0.25)),
    ]
    assert search.select(roots) == [7, 9]
    assert len(calls[1]) == 2
    assert all(view.history == (9,) for view in calls[1])
    assert fake_game.open_handles == 0


def test_split_uses_single_search_and_weights_odd_worlds_in_both_score_paths(fake_game):
    fake_game.terminal_on_seven = True
    fake_game.vary_world_scores = True
    roots = [_View(0, 0), _View(1, 1)]
    calls = []

    def evaluator(views):
        logits, _ = _evaluator(calls)(views)
        return logits, np.asarray([(view.reveal or 0) / 4 for view in views], dtype=np.float32)

    split = Search(evaluator, candidates=2, worlds=5, depth=0, rng=Random(5))
    first, second = split.evaluate_split(roots)

    assert first == [((7, 1.0), (9, -0.25)), ((7, 1.0), (9, -0.25))]
    assert second == [((7, 1 / 3), (9, -1 / 3)), ((7, 1 / 3), (9, -0.25))]
    assert len(fake_game.root_moves) == 2 * 2 * 5
    assert len(calls) == 2  # A shared root prediction and a shared leaf prediction.
    assert fake_game.open_handles == 0

    unsplit = Search(evaluator, candidates=2, worlds=5, depth=0, rng=Random(5)).evaluate(roots)
    for left, right, combined in zip(first, second, unsplit, strict=True):
        for (left_action, left_score), (right_action, right_score), (action, score) in zip(
            left, right, combined, strict=True
        ):
            assert left_action == right_action == action
            assert score == pytest.approx((2 * left_score + 3 * right_score) / 5)


def test_split_search_requires_at_least_two_worlds():
    with pytest.raises(ValueError, match="at least two worlds"):
        Search(_evaluator([]), worlds=1).evaluate_split([_View(0, 0)])


def test_seeded_search_repeats_samples_and_tie_breaks_by_root_prior(fake_game):
    root = _View(0, 0)

    def run():
        return Search(
            _evaluator([]), candidates=2, worlds=3, depth=1, rng=Random(11), deterministic=False
        ).select([root])

    assert run() == [7]
    first_root_moves = list(fake_game.root_moves)
    first_continuations = list(fake_game.continuation_moves)
    fake_game.root_moves.clear()
    fake_game.continuation_moves.clear()
    assert run() == [7]
    assert fake_game.root_moves == first_root_moves
    assert fake_game.continuation_moves == first_continuations


def test_compact_search_matches_dense_and_requests_only_values_at_leaves(fake_game):
    dense_calls, compact_calls = [], []
    roots = [_View(0, 0), _View(1, 1)]
    expected = Search(
        _evaluator(dense_calls), candidates=2, worlds=3, depth=1,
        batch_size=3, rng=Random(23), deterministic=False,
    ).evaluate(roots)
    root_moves, continuation_moves = list(fake_game.root_moves), list(fake_game.continuation_moves)
    fake_game.root_moves.clear()
    fake_game.continuation_moves.clear()

    def packed(observations, *, policy):
        compact_calls.append((tuple(observations), policy))
        values = np.full(len(observations), 0.25, dtype=np.float32)
        if not policy:
            return None, values
        dense, _ = _evaluator([])(observations)
        # These junk values in the tail must never become candidate actions.
        width = 1 + max(len(view.legal_actions) for view in observations)
        logits = np.full((len(observations), width), 100, dtype=np.float32)
        for index, view in enumerate(observations):
            logits[index, :len(view.legal_actions)] = dense[index, list(view.legal_actions)]
        return logits, values

    result = Search(
        compact_evaluator=packed, candidates=2, worlds=3, depth=1,
        batch_size=3, rng=Random(23), deterministic=False,
    ).evaluate(roots)

    assert result == expected
    assert fake_game.root_moves == root_moves
    assert fake_game.continuation_moves == continuation_moves
    assert [views for views, _ in compact_calls] == dense_calls
    assert [policy for _, policy in compact_calls] == [True, True, True, False, False]
    assert fake_game.open_handles == 0


def test_search_rejects_nonmoving_players_view_before_inference(fake_game):
    calls = []
    with pytest.raises(ValueError, match="side-to-move"):
        Search(_evaluator(calls)).select([_View(0, turn=1, viewer=0)])
    assert calls == []


def test_search_dedup_distinguishes_earlier_history_with_same_board_and_last_move(fake_game):
    first = _View(0, 0, history=(10, 11))
    second = _View(0, 0, history=(12, 11))
    calls = []

    Search(_evaluator(calls), candidates=1, worlds=1, depth=0).select([first, second, first])

    assert calls[0] == (first, second)


def test_native_search_cannot_distinguish_opponents_private_capture():
    try:
        load_rules()
    except FileNotFoundError as error:
        pytest.skip(str(error))

    with Game(0) as first, Game(1) as second:
        first.step(action_code("b2b9"))
        second.step(action_code("b2b9"))

        first_identity = first.observe(0).history[-1].captured_identity
        second_identity = second.observe(0).history[-1].captured_identity
        assert first_identity is not None and second_identity is not None
        assert first_identity != second_identity
        assert first.observe().turn == second.observe().turn == 1
        assert first.observe() == second.observe()

        first_calls, second_calls = [], []
        first_search = Search(_evaluator(first_calls), candidates=2, worlds=8, rng=Random(5))
        second_search = Search(_evaluator(second_calls), candidates=2, worlds=8, rng=Random(5))
        assert first_search.evaluate([first.observe()]) == second_search.evaluate([second.observe()])
        assert first_calls == second_calls
