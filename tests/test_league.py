from random import Random

import pytest

from jieqi_rl.league import RESULT_DECAY, Snapshot, choose_snapshots


def test_priority_follows_recent_results_and_forgets_old_ones():
    snapshot = Snapshot(10)
    assert snapshot.priority == 0.5
    snapshot.record(0, 0, 20)  # The learner keeps losing to it.
    hard = snapshot.priority
    assert hard > 0.9
    for _ in range(40):  # Later the learner wins every game.
        snapshot.record(5, 0, 0)
    assert snapshot.priority < 0.1 < hard
    assert snapshot.losses == pytest.approx(20 * RESULT_DECAY ** 40)
    for _ in range(200):  # With no games at all, the estimate returns to even.
        snapshot.record(0, 0, 0)
    assert snapshot.priority == pytest.approx(0.5, abs=1e-6)


def test_snapshot_choice_separates_recent_from_older_and_prefers_hard_opponents():
    pool = [Snapshot(iteration) for iteration in range(1, 7)]
    rng = Random(0)
    for _ in range(50):
        recent, older = choose_snapshots(pool, rng, prioritized=False)
        assert recent.iteration >= 4 > older.iteration
    assert choose_snapshots(pool[:2], rng, prioritized=True)[1] in pool[:2]
    pool[0].record(0, 0, 50)
    pool[1].record(50, 0, 0)
    pool[2].record(50, 0, 0)
    picks = [choose_snapshots(pool, rng, prioritized=True)[1].iteration for _ in range(300)]
    assert picks.count(1) > 250
