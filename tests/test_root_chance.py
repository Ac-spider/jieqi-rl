"""Root reveal coverage and probability-weighted returns through the native API."""

import numpy as np
import pytest

from jieqi_rl.fast_search import FastEngine, FastGame, FastSearch, SearchConfig
from jieqi_rl.game import action_code


@pytest.mark.parametrize("black", [False, True])
@pytest.mark.parametrize("rounds", [3, 6, 7])
def test_root_reveal_returns_use_pool_odds_after_every_identity_is_seen(black, rounds):
    # The two cannons are interchangeable for this constructed value function.
    actions = {action_code(a) for a in (("b7b6", "h7h6") if black else ("b2b3", "h2h3"))}
    root_ply = int(black)

    def evaluate(rows):
        logits = np.zeros(rows.legal_actions.shape, np.float32)
        values = np.zeros(len(rows), np.float32)
        for i, row in enumerate(rows):
            if len(row.history) == root_ply:
                logits[i, :len(row.legal_actions)] = [0 if a in actions else -np.inf for a in row.legal_actions]
            else:
                kind = int(row.history[root_ply, 3])
                values[i] = kind / 8 * (1 if row.black_to_move == black else -1)
        return logits, values

    search = FastSearch(evaluate, SearchConfig(simulations=2 * rounds, candidates=2, gumbel_scale=0,
                                               stratified_reveals=True), seed=77)
    with FastGame(127) as game:
        if black:
            game.step(action_code("e0e1"))  # neither side's hidden pool has changed
        result = search.evaluate(game, record_trace=True)
    assert result.simulations == 2 * rounds
    trace = []
    for slots, _, (first, second) in search.last_trace:
        assert {result.actions[i] for i in slots} == actions
        assert first == second
        trace.append(first)
    if rounds < 6:
        expected = np.mean(trace)  # unknown strata have no value estimate yet
    else:
        assert sorted(trace[:6]) == [kind / 8 for kind in range(1, 7)]
        # Five pawns (type 6) and two of every other type.
        expected = (2 * sum(range(1, 6)) + 5 * 6) / (15 * 8)
    for a in actions:
        assert result.action_q[result.actions.index(a)] == pytest.approx(expected)


def test_streaming_chance_search_preserves_root_budget_and_actor_step():
    config = SearchConfig(simulations=384, candidates=8, fast_simulations=64, fast_candidates=4,
                          full_fraction=.375, stratified_reveals=True, max_plies=4, batch_size=32)
    with FastEngine(config, capacity=4, seed=90219, streaming=True) as engine:
        for seed in range(4):
            engine.add_game(seed)
        positions, games = [], []
        while len(games) < 4:
            request = engine.request()
            if len(request):
                engine.respond(np.zeros(request.legal_actions.shape, np.float32),
                               np.zeros(len(request), np.float32), checkpoint_step=410000)
            ready, finished = engine.harvest()
            positions.extend(ready)
            games.extend(finished)
    assert len(positions) == 16
    assert {p.full for p in positions} == {True, False}
    for p in positions:
        assert p.checkpoint_step == 410000
        assert p.simulations == (384 if p.full else 64)
        assert np.sum(p.policy) == pytest.approx(1)
