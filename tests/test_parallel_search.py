import multiprocessing as mp
from contextlib import ExitStack
from random import Random

import numpy as np
import pytest

from jieqi_rl.az_search import PUCTSearch
from jieqi_rl.game import Game
from jieqi_rl.model import encode_observation
from jieqi_rl.parallel_search import ParallelPUCTSearch


def predictions(items):
    logits = np.full((len(items), max(len(item.legal_actions) for item in items)), -np.inf, dtype=np.float32)
    for index, item in enumerate(items):
        logits[index, :len(item.legal_actions)] = [-(action % 13) / 13 for action in item.legal_actions]
    return logits, np.zeros(len(items), dtype=np.float32)


def test_single_lane_reuses_canonical_search_and_live_factories():
    with Game(5) as game:
        view = game.observe()
        canonical = PUCTSearch(lambda rows, **_: predictions(rows), simulations=3, rng=Random(7))
        reference = PUCTSearch(lambda rows, **_: predictions(rows), simulations=3, rng=Random(7))
        with ParallelPUCTSearch(canonical, None, workers=1, seed=888) as search:
            assert search.evaluate([view], world_factories=[game.redeal]) == reference.evaluate(
                [view], world_factories=[game.redeal],
            )
            assert search.last_network_rows == reference.last_network_rows
            assert not search._lanes


def test_spawn_lanes_merge_encoded_requests_restore_root_order_and_reuse_processes():
    traces = []

    def encoded_evaluator(rows, *, policy, record_root):
        assert policy
        traces.append((record_root, [tuple(int(slot) for slot in row.legal_actions) for row in rows]))
        return predictions(rows)

    canonical = PUCTSearch(lambda *_args, **_kwargs: pytest.fail("parent evaluated observations"),
                           simulations=5, root_selection="gumbel", gumbel_candidates=3,
                           gumbel_scale=0, paired_diagnostics=True, prediction_cache_size=32, batch_size=64)
    with ExitStack() as stack:
        games = [stack.enter_context(Game(seed)) for seed in range(4)]
        for index, game in enumerate(games):
            view = game.observe()
            game.step(view.legal_actions[index])
        views = [game.observe() for game in games]
        with ParallelPUCTSearch(canonical, encoded_evaluator, workers=2, seed=17, merge_wait=0.1) as search:
            ignored = lambda _rng: pytest.fail("parallel workers must resample from the view")
            results = search.evaluate(views, world_factories=[ignored] * 4)
            assert [root.actions for root in results] == [view.legal_actions for view in views]
            assert all(root.simulations == 5 and sum(root.policy) == pytest.approx(1) for root in results)
            assert search.last_quality == tuple(root.quality for root in results)
            assert len(traces[0][1]) == 4  # Both lanes' root requests shared one model call.
            assert search.last_network_batches == len(traces)
            assert search.last_network_rows == sum(len(rows) for _, rows in traces)
            workers = {process.pid for process, _ in search._lanes}
            traces.clear()

            # Explicit root callbacks are recorded once, in input order even
            # when the active roots are reassigned to persistent lanes.
            canonical.root_evaluator = lambda *_args, **_kwargs: pytest.fail("unencoded explicit root callback")
            order = views[::-1] + [views[2]]
            search.evaluate(order)
            assert [rows for is_root, rows in traces if is_root] == [[view.legal_actions for view in order]]
            assert workers == {process.pid for process, _ in search._lanes}
            search.clear_prediction_cache()
        assert not workers.intersection(child.pid for child in mp.active_children())


def test_parallel_tactical_uses_reconstructed_public_rules_and_handles_worker_exit():
    def encoded_evaluator(rows, *, policy, record_root):
        return predictions(rows)

    canonical = PUCTSearch(lambda views, **_: predictions([encode_observation(view) for view in views]),
                           simulations=2, root_selection="gumbel", gumbel_candidates=2, gumbel_scale=0)
    with Game(2) as game, Game(1) as other:
        rng = Random(2)
        for _ in range(25):
            game.step(rng.choice(game.observe().legal_actions))
        views = [game.observe(), other.observe()]
        probes = [game.tactical_outcomes, other.tactical_outcomes]
        direct = canonical.evaluate(views, tactical_factories=probes)
        assert direct[0].proven_outcome == 1 and direct[0].simulations == 0
        with ParallelPUCTSearch(canonical, encoded_evaluator, workers=2, seed=31) as search:
            parallel = search.evaluate(views, tactical_factories=probes)
            assert parallel[0] == direct[0]  # Same proof, policy and zero modeled visits.
            assert parallel[1].simulations == 2
            with pytest.raises(ValueError, match="matching bound"):
                search.evaluate(views, tactical_factories=probes[::-1])
            process, _ = search._lanes[0]
            process.terminate()
            process.join()
            with pytest.raises((RuntimeError, OSError)):
                search.evaluate(views)
            assert not search._lanes
            with pytest.raises(RuntimeError, match="pool is closed"):
                search.evaluate(views)


def test_spawn_lanes_apply_each_roots_own_budget():
    from jieqi_rl.az_search import RootBudget

    canonical = PUCTSearch(lambda *_args, **_kwargs: pytest.fail("parent evaluated observations"),
                           simulations=6, root_selection="gumbel", gumbel_candidates=3, gumbel_scale=0, batch_size=64)
    with ExitStack() as stack:
        views = [stack.enter_context(Game(seed)).observe() for seed in range(4)]
        fast = RootBudget(2, 2, 2)
        with ParallelPUCTSearch(canonical, lambda rows, **_: predictions(rows), workers=2, seed=5) as search:
            results = search.evaluate(views, budgets=[None, fast, fast, None])
    assert [root.simulations for root in results] == [6, 2, 2, 6]
