from dataclasses import dataclass
from random import Random
from types import MethodType

import numpy as np
import pytest

from jieqi_rl import az_search
from jieqi_rl.az_search import PUCTSearch, SearchResult
from jieqi_rl.game import Game, action_code, load_rules


@dataclass(frozen=True)
class _View:
    root: int
    turn: int = 0
    history: tuple[int, ...] = ()
    legal_actions: tuple[int, ...] = (9, 7)
    viewer: int | None = None
    board: str = "." * 90
    pools: tuple = ()
    packed_history: bytes | None = None


@pytest.fixture
def toy_game(monkeypatch):
    class ToyGame:
        sampled_worlds = []
        played = []
        open_handles = 0
        terminal = {}
        continuations = (11,)

        def __init__(self, root, world):
            self.root, self.world = root, world
            self.history = ()
            self.outcome = None

        @classmethod
        def from_observation(cls, observation, rng):
            assert observation.viewer is None or observation.viewer == observation.turn
            world = rng.getrandbits(32)
            cls.sampled_worlds.append((observation.root, world))
            return cls(observation, world)

        def redeal(self, rng):
            assert not self.history
            return self.from_observation(self.root, rng)

        def fork(self):
            assert not self.history
            return type(self)(self.root, self.world)

        @property
        def turn(self):
            return (self.root.turn + len(self.history)) % 2

        def observe(self):
            assert self.outcome is None
            actions = self.continuations if self.history else self.root.legal_actions
            return _View(self.root.root, self.turn, self.history, actions, viewer=self.turn)

        def step(self, action):
            assert action in self.observe().legal_actions
            self.history += (action,)
            self.played.append((self.root.root, self.world, self.history))
            self.outcome = self.terminal.get(self.history, 0 if len(self.history) >= 3 else None)

        def __enter__(self):
            type(self).open_handles += 1
            return self

        def __exit__(self, *_):
            type(self).open_handles -= 1

    monkeypatch.setattr(az_search, "Game", ToyGame)
    return ToyGame


def _evaluator(calls, *, preferred=(7, 11), values=lambda view: 0):
    def evaluate(views, *, policy):
        assert policy is True  # A new leaf needs its policy to expand the shared tree.
        calls.append(tuple(views))
        width = max(len(view.legal_actions) for view in views)
        logits = np.full((len(views), width + 1), 100.0, dtype=np.float32)
        for index, view in enumerate(views):
            logits[index, :len(view.legal_actions)] = [3.0 if action in preferred else 0.0
                                                      for action in view.legal_actions]
        return logits, np.asarray([values(view) for view in views], dtype=np.float32)

    return evaluate


@pytest.mark.parametrize("turn", [0, 1])
def test_puct_backs_up_leaf_and_terminal_values_from_the_actor_perspective(toy_game, turn):
    calls = []
    toy_game.terminal = {(7,): -1 if turn == 0 else 1, (9, 11, 11): 1 if turn == 0 else -1}
    evaluator = _evaluator(calls, values=lambda view: {1: -0.5, 2: 0.25}.get(len(view.history), 0.0))

    result, = PUCTSearch(evaluator, simulations=8, c_puct=0, rng=Random(21)).evaluate([_View(0, turn)])

    assert result == SearchResult(actions=(9, 7), visits=(7, 1), value=4.75 / 8,
                                  action_q=(5.75 / 7, -1.0))
    assert [len(group[0].history) for group in calls] == [0, 1, 2]
    assert [group[0].turn for group in calls] == [turn, 1 - turn, turn]
    assert len({world for _, world in toy_game.sampled_worlds}) == 8
    assert toy_game.open_handles == 0


def test_opponent_puct_prefers_its_own_win_in_a_deeper_node(toy_game):
    toy_game.continuations = (10, 11)
    toy_game.terminal = {(9, 11): 1, (9, 10): -1}
    result, = PUCTSearch(_evaluator([]), simulations=7, c_puct=0).evaluate([_View(0, legal_actions=(9,))])

    second_steps = [path for _, _, path in toy_game.played if len(path) == 2]
    assert second_steps == [(9, 11)] + [(9, 10)] * 5
    assert result == SearchResult(actions=(9,), visits=(7,), value=-4 / 7, action_q=(-4 / 7,))


def test_world_factories_keep_the_same_rng_order_terminal_scores_and_budget(toy_game):
    roots = [_View(0, 0), _View(1, 1)]
    toy_game.terminal = {(7,): -1, (9, 11, 11): 1}
    original = PUCTSearch(_evaluator([]), simulations=8, rng=Random(25)).evaluate(roots)
    worlds, played = list(toy_game.sampled_worlds), list(toy_game.played)
    toy_game.sampled_worlds.clear()
    toy_game.played.clear()
    calls = []

    def factory(view):
        def redeal(rng):
            calls.append(view)
            return toy_game.from_observation(view, rng)

        return redeal

    resampled = PUCTSearch(_evaluator([]), simulations=8, rng=Random(25)).evaluate(
        roots, world_factories=[factory(view) for view in roots]
    )
    assert resampled == original
    assert toy_game.sampled_worlds == worlds
    assert toy_game.played == played
    assert calls == roots
    assert toy_game.open_handles == 0


def test_world_factory_must_supply_a_matching_separate_nonterminal_game(toy_game):
    root = _View(0)
    live = toy_game(root, 0)
    search = PUCTSearch(_evaluator([]), simulations=1)
    with pytest.raises(ValueError, match="one callable per root"):
        search.evaluate([root], world_factories=[live])
    with pytest.raises(ValueError, match="separate resampled Game"):
        search.evaluate([root], world_factories=[MethodType(lambda self, rng: self, live)])
    with pytest.raises(ValueError, match="different root observation"):
        search.evaluate([root], world_factories=[lambda rng: toy_game(_View(1), 0)])
    ended = toy_game(root, 0)
    ended.outcome = 0
    with pytest.raises(ValueError, match="terminal game"):
        search.evaluate([root], world_factories=[lambda rng: ended])
    assert toy_game.open_handles == 0


def test_batches_across_roots_and_keeps_explicit_root_callback_rows(toy_game):
    root_calls, leaf_calls = [], []
    observations = [_View(0, legal_actions=(9,)), _View(1, legal_actions=(9,)), _View(0, legal_actions=(9,))]
    search = PUCTSearch(_evaluator(leaf_calls), root_evaluator=_evaluator(root_calls),
                        simulations=6, batch_size=2, rng=Random(4))

    results = search.evaluate(observations)

    assert results == [SearchResult(actions=(9,), visits=(6,), value=0.0, action_q=(0.0,))] * 3
    assert [view for group in root_calls for view in group] == observations
    assert list(map(len, root_calls)) == [2, 1]
    assert list(map(len, leaf_calls)) == [2, 2]  # Exact duplicate leaves share predictions across roots.
    assert len(toy_game.sampled_worlds) == 18


def test_dirichlet_noise_perturbs_only_root_priors(toy_game):
    class ScriptedNoise(Random):
        samples = iter((1.0, 3.0))

        def gammavariate(self, alpha, beta):
            assert alpha == 0.3 and beta == 1.0
            return next(self.samples)

    toy_game.continuations = (10, 11)
    root = _View(0, legal_actions=(7, 9))
    plain, = PUCTSearch(_evaluator([]), simulations=1).evaluate([root])
    noisy, = PUCTSearch(_evaluator([]), simulations=3, c_puct=0, dirichlet_fraction=1,
                        rng=ScriptedNoise(3)).evaluate([root])
    assert plain.visits == (1, 0)
    assert noisy.visits == (0, 3)
    assert any(path == (9, 11) for _, _, path in toy_game.played)


def test_gumbel_halving_compares_candidates_on_the_same_worlds(toy_game):
    toy_game.terminal = {(7,): -1, (9,): 1, (13,): 0, (14,): 0}
    root = _View(0, legal_actions=(14, 13, 9, 7))
    result, = PUCTSearch(_evaluator([], preferred=()), simulations=8, root_selection="gumbel",
                         gumbel_candidates=4, gumbel_scale=0, rng=Random(8)).evaluate([root])

    compared = {}
    for _, world, path in toy_game.played:
        compared.setdefault(world, []).append(path[0])
    assert list(compared.values()) == [[7, 9, 13, 14], [9, 13], [9, 13]]
    assert len(toy_game.sampled_worlds) == 3
    assert result.actions == (14, 13, 9, 7)
    assert result.visits == (1, 3, 3, 1)
    assert result.value == 0.25
    assert result.selected_action == 9
    assert result.policy is not None
    assert result.policy[2] > result.policy[1] == result.policy[0] > result.policy[3]
    assert sum(result.policy) == pytest.approx(1)
    assert toy_game.open_handles == 0


def test_same_world_gumbel_frontier_packs_extra_leaves_without_changing_search_trace(toy_game):
    observations = [
        _View(0, legal_actions=(7, 8, 9, 13)),
        _View(1, turn=1, legal_actions=(8, 9, 13)),
        _View(2, legal_actions=(7, 8, 9, 13)),
    ]
    reports = []
    for batch_size in (1, 24):
        toy_game.terminal = {(7, 11): -1, (8, 11): 1, (9, 11, 11): 1, (13, 11, 11): -1}
        toy_game.sampled_worlds.clear()
        toy_game.played.clear()
        leaf_calls = []
        root_calls = []
        search = PUCTSearch(
            _evaluator(leaf_calls, values=lambda view: 0.125 * (sum(view.history) % 5 - 2)),
            root_evaluator=_evaluator(root_calls), simulations=16, max_simulations=24, adaptive_margin=2,
            root_selection="gumbel", gumbel_candidates=4, gumbel_scale=0.5,
            batch_size=batch_size, paired_diagnostics=True, rng=Random(31),
        )
        reports.append((search.evaluate(observations), list(toy_game.sampled_worlds), list(toy_game.played),
                        total_leaf_size := sum(map(len, leaf_calls))))
        assert toy_game.open_handles == 0
        assert search.last_network_rows == total_leaf_size + len(observations)
        if batch_size > 1:
            # A one-trajectory-per-root frontier can never offer a batch this
            # large, even though these roots have different comparison widths.
            assert max(map(len, leaf_calls)) > len(observations)
    assert reports[0] == reports[1]


def test_gumbel_noise_affects_behavior_but_leaves_unvisited_prior_in_the_target(toy_game):
    class ScriptedNoise(Random):
        noise = iter((0.001, 0.9999))

        def random(self):
            return next(self.noise)

        def gammavariate(self, alpha, beta):
            pytest.fail("Gumbel root must not use Dirichlet noise")

    root = _View(0, legal_actions=(7, 9))
    reports = []
    for noise, rng in ((0, Random(4)), (1, ScriptedNoise(4))):
        report, = PUCTSearch(_evaluator([], preferred=(7,)), root_selection="gumbel",
                             simulations=3, gumbel_candidates=1, gumbel_scale=noise, gumbel_c_scale=0,
                             dirichlet_fraction=0.25, rng=rng).evaluate([root])
        reports.append(report)

    plain, noisy = reports
    assert plain.selected_action == 7 and plain.visits == (3, 0)
    assert noisy.selected_action == 9 and noisy.visits == (0, 3)
    assert plain.action_q == (0.0, None) and noisy.action_q == (None, 0.0)
    assert plain.policy == noisy.policy
    assert plain.policy[0] == pytest.approx(1 / (1 + np.exp(-3)))
    assert plain.policy[1] > 0


@pytest.mark.parametrize("simulations", [1, 2, 3, 5, 7, 9, 16])
def test_gumbel_exact_budgets_mixed_branching_and_batched_leaves(toy_game, simulations):
    root_calls, leaf_calls = [], []
    observations = [_View(0, legal_actions=(7,)), _View(1, legal_actions=(8, 9, 7)),
                    _View(2, legal_actions=(7, 8, 9, 13, 14))]
    search = PUCTSearch(
        _evaluator(leaf_calls), root_evaluator=_evaluator(root_calls), root_selection="gumbel",
        simulations=simulations, batch_size=2, gumbel_candidates=9, gumbel_scale=0, rng=Random(11),
    )

    results = search.evaluate(observations)

    assert list(map(len, root_calls)) == [2, 1]
    assert all(1 <= len(batch) <= 2 for batch in leaf_calls)
    assert len({view.root for batch in leaf_calls for view in batch}) == 3
    for result, view in zip(results, observations, strict=True):
        assert result.actions == view.legal_actions
        assert sum(result.visits) == simulations
        assert result.selected_action in result.actions
        assert result.policy is not None and sum(result.policy) == pytest.approx(1)
        assert len(result.policy) == len(result.actions)
    assert results[0].policy == (1.0,) and results[0].selected_action == 7
    assert toy_game.open_handles == 0


def test_adaptive_comparisons_continue_only_ambiguous_roots_with_paired_worlds(toy_game):
    toy_game.terminal = {(7,): -1, (9,): 1, (13,): 0, (14,): 0}
    roots = [_View(0), _View(1, legal_actions=(13, 14)), _View(2, legal_actions=(13,))]
    results = PUCTSearch(
        _evaluator([], preferred=()), root_selection="gumbel", gumbel_scale=0,
        simulations=5, max_simulations=12, adaptive_margin=0.15,
    ).evaluate(roots)

    clear, ambiguous, forced = results
    assert (clear.simulations, ambiguous.simulations, forced.simulations) == (5, 11, 5)
    assert (clear.selected_action, ambiguous.selected_action, forced.selected_action) == (9, 13, 13)
    assert clear.action_q == (1.0, -1.0) and ambiguous.action_q == (0.0, 0.0)
    ambiguous_worlds = {}
    for root, world, path in toy_game.played:
        if root == 1:
            ambiguous_worlds.setdefault(world, []).append(path[0])
    assert list(ambiguous_worlds.values()) == [[13, 14]] * 5 + [[13]]
    assert all(sum(result.policy) == pytest.approx(1) for result in results)
    assert toy_game.open_handles == 0


def test_paired_quality_tracks_reversals_and_excludes_the_unpaired_tail(toy_game, monkeypatch):
    def step(game, action):
        identity = toy_game.sampled_worlds.index((game.root.root, game.world))
        game.history = (action,)
        # Black would choose differently on the two shared layouts; the final
        # unpaired visit intentionally changes the selected action's raw Q.
        game.outcome = (-1 if action == 7 else 1) * (-1 if identity == 1 else 1)

    monkeypatch.setattr(toy_game, "step", step)
    root = _View(0, turn=1)
    opts = dict(root_selection="gumbel", gumbel_scale=0, simulations=5)
    plain, = PUCTSearch(_evaluator([]), **opts).evaluate([root])
    search = PUCTSearch(_evaluator([]), paired_diagnostics=True, **opts)
    measured, = search.evaluate([root])

    assert measured.selected_action == plain.selected_action == 7
    assert measured.action_q == plain.action_q == (0.0, 1 / 3)
    quality, = search.last_quality
    assert measured.quality == quality
    assert (quality.candidates, quality.legal_actions, quality.initial_worlds, quality.finalist_worlds) == (2, 2, 2, 2)
    assert quality.finalist_delta == 0 and quality.finalist_delta_std == pytest.approx(2 ** 1.5)
    assert (quality.finalist_world_wins, quality.finalist_world_losses) == (1, 1)
    assert (quality.cutoff_split_checks, quality.cutoff_split_reversals) == (1, 1)
    assert search.evaluate([]) == [] and search.last_quality == ()


def test_large_gumbel_bracket_keeps_shared_world_coverage_and_reports_aggregation(toy_game):
    from jieqi_rl.train import GUMBEL_STATS, accumulate_gumbel_quality, gumbel_quality_summary

    actions = tuple(range(7, 16))
    toy_game.terminal = {(action,): 0 for action in actions}
    search = PUCTSearch(
        _evaluator([], preferred=()), root_selection="gumbel", gumbel_scale=0,
        gumbel_candidates=8, simulations=48, max_simulations=64, paired_diagnostics=True,
    )
    result, = search.evaluate([_View(0, legal_actions=actions)])
    assert result.simulations == 64 and result.action_q[-1] is None
    quality, = search.last_quality
    assert (quality.candidates, quality.legal_actions, quality.initial_worlds, quality.finalist_worlds) == (8, 9, 2, 22)
    assert (quality.cutoff_split_checks, quality.cutoff_split_reversals) == (3, 0)
    assert quality.finalist_delta == quality.finalist_delta_std == 0
    stats = dict.fromkeys((f"gumbel/{name}" for name in GUMBEL_STATS), 0)
    assert gumbel_quality_summary(stats) is None
    accumulate_gumbel_quality(stats, quality)
    summary = gumbel_quality_summary(stats)
    assert summary["legal_candidate_coverage"] == pytest.approx(8 / 9)
    assert summary["mean_finalist_paired_worlds"] == 22
    assert summary["cutoff_split_reversal_rate"] == 0


def test_tactical_shortcut_handles_proved_win_forced_move_and_unresolved_draw(toy_game):
    roots = [_View(0), _View(1, legal_actions=(9,)), _View(2), _View(3)]
    root_calls, leaf_calls = [], []
    toy_game.terminal = {(7,): 0, (9,): -1}
    search = PUCTSearch(
        _evaluator(leaf_calls), root_evaluator=_evaluator(root_calls, values=lambda view: 0.25),
        root_selection="gumbel", simulations=4, batch_size=2, gumbel_candidates=1, gumbel_scale=0,
    )
    results = search.evaluate(roots, tactical_factories=[
        lambda: (1, None), lambda: (None,), lambda: (None, 0), lambda: (-1, 0),
    ])

    winning, forced, unresolved, ended = results
    assert winning == SearchResult((9, 7), (0, 0), 1, (1, 0), 9, (None, None), 1)
    assert forced == SearchResult((9,), (0,), 0.25, (1,), 9, (None,))
    assert unresolved.proven_outcome is None and unresolved.simulations == 4
    assert ended == SearchResult((9, 7), (0, 0), 0, (0, 1), 7, (None, None), 0)
    assert [view for batch in root_calls for view in batch] == roots
    assert not leaf_calls
    assert {root for root, _ in toy_game.sampled_worlds} == {2}


def test_certified_result_never_evaluates_or_samples_the_hidden_world(toy_game):
    def unexpected(*args, **kwargs):
        pytest.fail("all branches already proven by the tactical callback")

    search = PUCTSearch(unexpected)
    root = _View(0, turn=1)
    result, = search.evaluate([root], tactical_factories=[lambda: (1, -1)], world_factories=[unexpected])
    assert result.selected_action == 9 and result.value == 1
    assert result.simulations == 0 and result.action_q == (None, None)
    with pytest.raises(ValueError, match="aligned certified outcome"):
        search.evaluate([root], tactical_factories=[lambda: (1,)])
    other_live_root = toy_game(_View(1), 0)
    with pytest.raises(ValueError, match="different root"):
        search.evaluate([root], tactical_factories=[MethodType(lambda self: (1, -1), other_live_root)])


def test_prediction_cache_reuses_exact_clean_rows_and_has_explicit_invalidation(toy_game):
    calls = []
    toy_game.terminal = {(7,): 0, (9,): 0}
    search = PUCTSearch(_evaluator(calls), simulations=1, prediction_cache_size=2)
    root, other, third = _View(0), _View(0, history=(11,)), _View(0, history=(12,))

    first, = search.evaluate([root])
    assert search.evaluate([root]) == [first]
    search.evaluate([other])
    search.evaluate([root])  # Refresh root so the next insert evicts the other history.
    search.evaluate([third])
    search.evaluate([other])
    assert [view for batch in calls for view in batch] == [root, other, third, other]
    search.clear_prediction_cache()
    search.evaluate([other])
    assert calls[-1] == (other,) and len(calls) == 5


def test_cache_reuses_leaf_predictions_but_records_every_explicit_root(toy_game):
    root_calls, leaf_calls = [], []
    root = _View(0, legal_actions=(9,))
    search = PUCTSearch(
        _evaluator(leaf_calls), root_evaluator=_evaluator(root_calls), simulations=1, prediction_cache_size=8,
    )
    assert search.evaluate([root, root]) == search.evaluate([root, root])
    assert root_calls == [(root, root), (root, root)]
    assert len(leaf_calls) == 1 and len(leaf_calls[0]) == 1
    assert (search.last_network_batches, search.last_network_rows, search.last_cache_hits) == (1, 2, 2)


@pytest.mark.parametrize("root_selection", ["puct", "gumbel"])
def test_native_search_does_not_read_capturers_hidden_information(root_selection):
    try:
        load_rules()
    except FileNotFoundError as error:
        pytest.skip(str(error))

    with Game(0) as first, Game(1) as second:
        first.step(action_code("b2b9"))
        second.step(action_code("b2b9"))
        assert first.observe(0).history[-1].captured_identity != second.observe(0).history[-1].captured_identity
        assert first.observe() == second.observe()

        first_calls, second_calls = [], []
        options = dict(simulations=12, root_selection=root_selection)
        a = PUCTSearch(_evaluator(first_calls), rng=Random(7), **options).evaluate([first.observe()])
        b = PUCTSearch(_evaluator(second_calls), rng=Random(7), **options).evaluate([second.observe()])
        assert a == b
        assert first_calls == second_calls
        assert [[view.packed_history for view in group] for group in first_calls] == [
            [view.packed_history for view in group] for group in second_calls
        ]
        assert sum(a[0].visits) == 12

        for game in (first, second):
            calls = []
            root = game.observe()
            result = PUCTSearch(_evaluator(calls), rng=Random(7), **options).evaluate(
                [root], world_factories=[game.redeal]
            )
            assert result == a and calls == first_calls
            assert game.observe() == root


def test_native_world_factory_reuses_the_full_rules_history_without_replay(monkeypatch):
    try:
        load_rules()
    except FileNotFoundError as error:
        pytest.skip(str(error))
    with Game(0) as game:
        game.step(action_code("b2b9"))
        moves = Random(271)
        for _ in range(79):
            game.step(moves.choice(game.observe().legal_actions))
        root = game.observe()
        assert len(root.history) == 80 and root.legal_actions

        def search(calls):
            return PUCTSearch(_evaluator(calls), simulations=20, dirichlet_fraction=0.25, rng=Random(20))

        expected_calls, actual_calls = [], []
        expected = search(expected_calls).evaluate([root])

        def forbid_replay(*args, **kwargs):
            pytest.fail("world factory must not replay the root history")

        monkeypatch.setattr(Game, "from_observation", forbid_replay)
        actual = search(actual_calls).evaluate([root], world_factories=[game.redeal])

        assert actual == expected and actual_calls == expected_calls
        assert [[view.packed_history for view in batch] for batch in actual_calls] == [
            [view.packed_history for view in batch] for batch in expected_calls
        ]
        assert game.observe() == root


def test_invalid_observer_is_rejected_before_prediction(toy_game):
    calls = []
    search = PUCTSearch(_evaluator(calls), simulations=1)
    with pytest.raises(ValueError, match="side-to-move"):
        search.evaluate([_View(0, turn=1, viewer=0)])
    assert search.evaluate([]) == []
    assert not calls


def test_per_root_budgets_cap_fast_roots_and_keep_the_default_elsewhere(toy_game):
    from jieqi_rl.az_search import RootBudget

    roots = [_View(0, legal_actions=(7, 8, 9, 13)), _View(1, legal_actions=(7, 8, 9, 13))]
    search = PUCTSearch(_evaluator([], preferred=()), simulations=8, root_selection="gumbel",
                        gumbel_candidates=4, gumbel_scale=0, rng=Random(3))
    full, fast = search.evaluate(roots, budgets=[None, RootBudget(2, 2, 2)])
    assert sum(full.visits) == 8 and sum(visits > 0 for visits in full.visits) == 4
    assert sum(fast.visits) == 2 and sum(visits > 0 for visits in fast.visits) == 2
    assert full.policy is not None and fast.policy is not None
    with pytest.raises(ValueError, match="one entry per root"):
        search.evaluate(roots, budgets=[None])
    with pytest.raises(ValueError, match="candidates <= simulations"):
        search.evaluate(roots[:1], budgets=[RootBudget(2, 3, 3)])
    with pytest.raises(ValueError, match="Gumbel"):
        PUCTSearch(_evaluator([]), simulations=4, rng=Random(1)).evaluate(roots[:1], budgets=[RootBudget(2, 1, 2)])
