from types import SimpleNamespace

import pytest

from scripts.critic_action_ranking import ActionPair, choose_action_pairs, ranking_summary, run_action_ranking


def test_ranking_summary_keeps_ties_caps_and_missing_predictions_visible():
    pairs = [
        ActionPair(0, (0, 1), [[1, -1], [0, 0], [None, 0]]),
        ActionPair(1, (1, 0), [[-1, 0], [1, None], [None, None]]),
        ActionPair(2, (0, 1), [[-1, -1], [0, 0]]),
        ActionPair(3, (0, 1), [[1, -1], [1, 0]]),
    ]
    summary = ranking_summary(pairs, {"q": [[0.8, 0.1], [0.2, 0.7], [0.1, 0.8], [0.5, 0.5]],
                                     "search": [[0.1, None], [0.3, 0.2], [None, None], [None, 0.5]]},
                              roots=6, seed=4)
    assert summary["roots_with_pair"] == 4
    assert (summary["complete_layouts"], summary["tied_layouts"]) == (7, 3)
    assert summary["wdl_when_both_complete"]["first"] == {"win": 3, "draw": 2, "loss": 2}
    assert (summary["first_capped"], summary["second_capped"], summary["both_capped"]) == (2, 2, 1)
    q = summary["rankings"]["q"]
    assert (q["score_tied_roots"], q["oracle_tied_roots"], q["non_tied_roots"]) == (1, 1, 2)
    assert q["agreement"] == 0.5
    assert q["mean_preferred_minus_other_wdl"] == 0.0
    assert q["mean_preferred_minus_other_wdl_ci95"] == [-1, 1]
    search = summary["rankings"]["search"]
    assert search["score_coverage"] == 0.25 and search["agreement"] == 1.0
    assert search["agreement_ci95"] is None
    common = summary["rankings_on_common_support"]
    assert common["q"]["scored_roots"] == common["search"]["scored_roots"] == 1
    assert common["q"]["agreement"] == 0 and common["search"]["agreement"] == 1


def test_frozen_branches_use_common_layout_and_policy_rng_and_mover_outcomes():
    played = []
    class Game:
        def __init__(self, root, draw=None):
            self.root = root
            self.draw = draw
            self.action = None
            self.closed = False

        def observe(self):
            return SimpleNamespace(turn=1, legal_actions=(33, 18, 99) if self.root == 0 else (12,))

        def redeal(self, rng):
            return Game(self.root, rng.getrandbits(64))

        def step(self, action):
            self.action = action

        def close(self):
            self.closed = True

    def play(pending, frozen_policy, *, batch_size, max_plies):
        assert frozen_policy is chooser
        assert (batch_size, max_plies) == (2, 40)
        for make in pending:
            game, rng, turn, record = make()
            assert turn == 1
            played.append((game, rng.getrandbits(64)))
            record(1 if game.action == 18 else -1)
            game.close()

    chooser = object()
    summary = run_action_ranking(
        [SimpleNamespace(game=Game(index)) for index in range(2)],
        chooser, play, lambda *items: items, lambda views: [[0.5, 0.7, -0.2], [0.7]],
        {"q": lambda views: [[-0.6, 0.5, 0.9], [0.7]]},
        layouts=4, pool_size=2, max_plies=40, batch_size=2, seed=417,
    )
    assert len(played) == 8
    assert len({game.draw for game, _ in played}) == 4
    for index in range(0, len(played), 2):
        (first, first_rng), (second, second_rng) = played[index:index + 2]
        assert {first.action, second.action} == {18, 33}
        assert first.draw == second.draw and first_rng == second_rng
        assert first.closed and second.closed
    assert summary["roots_with_pair"] == 1
    assert summary["rankings"]["q"]["mean_preferred_minus_other_wdl"] == 2.0


def test_pair_pool_zero_uses_all_legal_slots_and_validates_shortlist():
    views = [SimpleNamespace(legal_actions=(11, 13, 17))]
    logits = [[2.0, 1.0, 0.5]]
    assert {slot for seed in range(20) for slot in choose_action_pairs(
        views, logits, pool_size=0, layouts=1, seed=seed,
    )[0].slots} == {0, 1, 2}
    with pytest.raises(ValueError, match="pool size"):
        choose_action_pairs(views, logits, pool_size=1, layouts=1, seed=0)
