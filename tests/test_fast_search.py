"""Compare the native self-play path with the Python referee and search."""

from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jieqi_rl import jqe_data
from jieqi_rl.az_search import RootBudget, _Node, _RootHalving, _softmax
from jieqi_rl.fast_search import FastEngine, FastGame, FastSearch, SearchConfig
from jieqi_rl.game import EVENT_BYTES, KIND_CODES, UNKNOWN_CAPTURE, Game, Setup, action_code
from jieqi_rl.model import FLIPPED_SQUARES, ModelConfig, PolicyValueNet, collate, encode_observation


def _assert_encoding(actual, expected):
    assert actual.black_to_move == expected.black_to_move
    for field in ("board", "global_features", "history", "legal_actions"):
        left, right = getattr(actual, field), getattr(expected, field)
        assert left.dtype == right.dtype, field
        assert left.shape == right.shape, field
        assert left.tobytes() == right.tobytes(), field


def _lockstep(reference, native, *, both_views=False):
    view = reference.observe()
    assert native.turn == view.turn
    assert native.ply == len(view.history)
    assert native.no_capture_plies == view.no_capture_plies
    assert native.in_check == view.in_check
    assert native.position_occurrences == view.position_occurrences
    assert native.public_board == view.board
    assert native.truth == reference.truth
    assert native.outcome == reference.outcome
    assert native.packed_history(view.turn) == view.packed_history
    if view.legal_actions:
        _assert_encoding(native.encode(), encode_observation(view))
    else:
        assert native.legal_actions == view.legal_actions
    if both_views:
        other = reference.observe(1 - view.turn)
        assert native.packed_history(other.viewer) == other.packed_history
        if view.legal_actions:
            diagnostic = encode_observation(replace(other, viewer=view.turn))
            _assert_encoding(native.encode(other.viewer), diagnostic)
    return view


def test_300_random_games_lockstep():
    outcomes = Counter()
    longest = 0
    for seed in range(300):
        rng = Random(0x140129F + seed)
        with Game(seed) as reference, FastGame(seed) as native:
            for ply in range(301):
                view = _lockstep(reference, native)
                if reference.outcome is not None or ply == 300:
                    outcomes[reference.outcome] += 1
                    longest = max(longest, ply)
                    break
                action = rng.choice(view.legal_actions)
                reference.step(action)
                native.step(action)
    assert sum(outcomes.values()) == 300
    assert outcomes[1] > 0 and outcomes[-1] > 0 and outcomes[0] > 0
    assert longest == 300


def test_explicit_deal_and_rejected_move():
    setup = Setup.from_seed(689).mirror_files()
    reference = Game.__new__(Game)
    reference._start(setup)
    with reference, FastGame(setup) as native:
        view = _lockstep(reference, native, both_views=True)
        invalid = action_code("a0a5")
        assert invalid not in view.legal_actions
        with pytest.raises(RuntimeError, match="illegal"):
            native.step(invalid)
        _lockstep(reference, native, both_views=True)
        action = action_code("b2b9")
        reference.step(action)
        native.step(action)
        _lockstep(reference, native, both_views=True)


def test_draw_by_no_capture_limit():
    rng = Random(0)
    with Game(0) as reference, FastGame(0) as native:
        for ply in range(80):
            view = _lockstep(reference, native)
            assert view.no_capture_plies == ply
            action = rng.choice([a for a in view.legal_actions if view.board[a % 90] == "."])
            reference.step(action)
            native.step(action)
        view = _lockstep(reference, native)
        assert native.outcome == 0
        assert view.no_capture_plies == 80
        assert view.position_occurrences == 1


@pytest.mark.parametrize(
    "seed, prefix, cycle, outcome, checked",
    [
        (70, 0, "e0e1 e9e8 e1e0 e8e9", 0, False),
        (0, 20, "h6i6 i5h4 i6h6 h4i5", -1, False),
        (0, 53, "b7c5 e6d6 c5b7 d6e6", 1, False),
        (0, 29, "i5h4 i6h6 h4i5 h6i6", -1, False),
        (0, 50, "e3d1 a4d4 d1e3 d4a4", 1, False),
        (0, 88, "c8d6 e8e9 d6c8 e9e8", -1, True),
        (1, 117, "e3f3 i4f4 f3e3 f4i4", 1, True),
    ],
    ids=("quiet", "red-chase", "black-chase", "red-completes-chase", "black-completes-chase",
         "red-check", "black-check"),
)
def test_third_repetition_adjudicates_responsibility(seed, prefix, cycle, outcome, checked):
    rng = Random(seed ^ 13806031)
    with Game(seed) as reference, FastGame(seed) as native:
        for _ in range(prefix):
            action = rng.choice(_lockstep(reference, native).legal_actions)
            reference.step(action)
            native.step(action)
        start = _lockstep(reference, native)
        checks = []
        for index, action in enumerate(tuple(map(action_code, cycle.split())) * 2, 1):
            if index == 8 and outcome == (1 if native.turn else -1):
                # The mover who completes this cycle loses. No network leaf is
                # evaluated, and terminal value must be negative for either mover.
                def evaluator(rows):
                    root, = rows
                    logits = np.full((1, len(root.legal_actions)), -np.inf, np.float32)
                    logits[0, list(root.legal_actions).index(action)] = 0
                    return logits, np.zeros(1, np.float32)

                search = FastSearch(evaluator, SearchConfig(simulations=3, candidates=1), seed=78)
                result = search.evaluate(native)
                slot = result.actions.index(action)
                assert result.visits[slot] == 3 and result.action_q[slot] == result.value == -1
            reference.step(action)
            native.step(action)
            view = _lockstep(reference, native)
            checks.append(view.in_check)
            if index < 8:
                assert native.outcome is None
        assert view.board == start.board
        assert view.turn == start.turn
        assert view.position_occurrences == 3
        assert view.no_capture_plies == start.no_capture_plies + 8 < 80
        assert checks == [checked, False] * 4
        assert native.outcome == outcome
        with pytest.raises(RuntimeError, match="terminal|end"):
            native.step(action_code(cycle.split()[0]))


def _sampled_setup(reference, sampled, opponent_history):
    """Reconstruct a concrete world from the tested observations plus sampled live truth."""
    truth = list(reference._record.setup.truth_string())
    view = reference.observe()
    sampled_truth = sampled.truth
    for square, piece in enumerate(view.board):
        if piece in "Xx":
            truth[square] = sampled_truth[square]
    kinds = "." + "".join(KIND_CODES)
    for index, event in enumerate(view.history):
        if event.captured_was_hidden and event.captured_identity is None:
            kind = kinds[opponent_history[index * EVENT_BYTES + 4]]
            truth[event.destination] = kind.lower() if view.turn else kind
    return Setup.from_record({
        "generator": "explicit-v1", "seed": None, "mirrored": False, "board_truth": "".join(truth),
    })


def _check_sample(reference, original, sampled, *, replay=False):
    mover, opponent = reference.turn, 1 - reference.turn
    view = reference.observe()
    expected = encode_observation(view)
    _assert_encoding(sampled.encode(), expected)
    assert sampled.packed_history(mover) == view.packed_history
    assert sampled.public_board == view.board
    for public, old, new in zip(view.board, original.truth, sampled.truth, strict=True):
        if public not in "Xx":
            assert new == old
        else:
            assert new.lower() in "rnbacp"
            assert new.islower() == (public == "x")

    old = reference.observe(opponent).packed_history
    new = sampled.packed_history(opponent)
    private = {
        index + 4 for index in range(0, len(view.packed_history), EVENT_BYTES)
        if view.packed_history[index + 4] == UNKNOWN_CAPTURE and view.packed_history[index + 5]
    }
    assert len(old) == len(new)
    assert all(a == b or i in private for i, (a, b) in enumerate(zip(old, new, strict=True)))
    assert all(1 <= new[i] <= 6 for i in private)
    opposing = sampled.encode(opponent)
    _assert_encoding(
        replace(opposing, global_features=expected.global_features, history=expected.history), expected,
    )
    # The opponent knows every captured dark piece of the mover. Their own pool and
    # both live-hidden counts stay fixed; only the known candidate counts can shift.
    opposing_before = original.encode(opponent)
    np.testing.assert_array_equal(opposing.global_features[6:], opposing_before.global_features[6:])
    if replay:
        world = Game.__new__(Game)
        world._start(_sampled_setup(reference, sampled, new))
        with world:
            for event in view.history:
                world.step(event.origin * 90 + event.destination)
            _lockstep(world, sampled, both_views=True)
            action = view.legal_actions[len(view.legal_actions) // 2]
            world.step(action)
            sampled.step(action)
            _lockstep(world, sampled, both_views=True)
    return any(old[i] != new[i] for i in private)


def test_redeals_preserve_the_movers_information_and_resample_only_hidden_truth():
    rng = Random(144)
    samples = 0
    changed_private = set()
    for seed in (1, 71, 127, 502, 1470):
        with Game(seed) as reference, FastGame(seed) as native:
            for ply in range(100):
                view = _lockstep(reference, native, both_views=True)
                if not view.legal_actions:
                    break
                if ply == 1 or ply % 7 == 0:
                    for draw in range(4):
                        with native.redeal(rng.getrandbits(64)) as world:
                            if _check_sample(reference, native, world, replay=draw == 0):
                                changed_private.add(view.turn)
                        samples += 1
                    _lockstep(reference, native, both_views=True)
                action = action_code("b2b9") if ply == 0 else rng.choice(view.legal_actions)
                reference.step(action)
                native.step(action)
    assert samples >= 250
    assert changed_private == {0, 1}


def test_redeal_identity_frequencies_match_the_python_sampler():
    kinds = "RNBACP"
    trials = 2400
    native_live, native_captured, python_live, python_captured = np.zeros((4, 6), np.int64)
    fast_rng, python_rng = Random(2035), Random(2076)
    capture = action_code("b2b9")
    black_dark = action_code("a9a8") // 90
    with Game(127) as reference, FastGame(127) as native:
        reference.step(capture)
        native.step(capture)
        assert reference.observe().history[-1].captured_identity is None
        for _ in range(trials):
            with native.redeal(fast_rng.getrandbits(64)) as fast:
                native_live[kinds.index(fast.truth[black_dark].upper())] += 1
                native_captured[fast.packed_history(0)[4] - 1] += 1
            with reference.redeal(python_rng) as sampled:
                python_live[kinds.index(sampled.truth[black_dark].upper())] += 1
                python_captured[kinds.index(sampled.observe(0).history[-1].captured_identity)] += 1
    expectation = trials * np.array((2, 2, 2, 2, 2, 5)) / 15
    for actual, oracle in ((native_live, python_live), (native_captured, python_captured)):
        assert actual.sum() == oracle.sum() == trials
        # Five degrees of freedom, fixed streams and a loose upper cutoff.
        assert np.sum((actual - oracle) ** 2 / (actual + oracle)) < 30
        assert np.sum((actual - expectation) ** 2 / expectation) < 30


def _hidden_identities(world, view, opponent):
    """The mover's hidden identities in a sampled world: dark pieces on the board and unseen captured ones."""
    mark = "x" if view.turn else "X"
    on_board = Counter(world.truth[square].upper() for square, piece in enumerate(view.board) if piece == mark)
    packed = world.packed_history(opponent)
    captured = Counter(
        "RNBACP"[packed[index + 4] - 1] for index in range(0, len(view.packed_history), EVENT_BYTES)
        if view.packed_history[index + 4] == UNKNOWN_CAPTURE and view.packed_history[index + 5]
    )
    return on_board, captured


def test_assign_dark_sets_one_identity_and_keeps_every_view_consistent():
    rng = Random(311)
    assigned = swapped_captures = 0
    for seed in (1, 71, 127, 502):
        with Game(seed) as reference, FastGame(seed) as native:
            for ply in range(100):
                view = _lockstep(reference, native, both_views=True)
                if not view.legal_actions:
                    break
                if ply % 9 == 1:
                    opponent = 1 - view.turn
                    mark = "x" if view.turn else "X"
                    hidden = [square for square, piece in enumerate(view.board) if piece == mark]
                    with native.redeal(rng.getrandbits(64)) as world:
                        before = _hidden_identities(world, view, opponent)
                        total = before[0] + before[1]
                        for square in hidden[:3]:
                            for kind in sorted(total):
                                with world.assign_dark(square, "RNBACP".index(kind) + 1, rng.getrandbits(64)) as moved:
                                    assert moved.truth[square].upper() == kind
                                    after = _hidden_identities(moved, view, opponent)
                                    assert after[0] + after[1] == total
                                    swapped_captures += after[1] != before[1]
                                    _check_sample(reference, native, moved, replay=assigned % 5 == 0)
                                    assigned += 1
                    _lockstep(reference, native, both_views=True)
                action = action_code("b2b9") if ply == 0 else rng.choice(view.legal_actions)
                reference.step(action)
                native.step(action)
    assert assigned >= 100
    assert swapped_captures > 0
    with FastGame(127) as native, pytest.raises(RuntimeError, match="hidden pieces"):
        native.assign_dark(4, 1)  # the red king is not hidden


@pytest.mark.parametrize("stratified", (True, False))
def test_stratified_reveals_spread_one_piece_over_its_identities(stratified):
    actions = {action_code("b2b3"), action_code("b2b4")}

    def evaluator(rows):
        logits = np.zeros((len(rows), max(len(row.legal_actions) for row in rows)), np.float32)
        values = np.zeros(len(rows), np.float32)
        for index, row in enumerate(rows):
            if len(row.history):
                values[index] = int(row.history[0, 3]) / 8 * (-1 if row.black_to_move else 1)
            else:
                logits[index, :len(row.legal_actions)] = [
                    0 if action in actions else -np.inf for action in row.legal_actions
                ]
        return logits, values

    config = SearchConfig(simulations=60, candidates=2, gumbel_scale=0, stratified_reveals=stratified)
    search = FastSearch(evaluator, config, seed=77)
    with FastGame(127) as native:
        result = search.evaluate(native, record_trace=True)
    assert result.simulations == 60
    assert [world for _, world, _ in search.last_trace] == list(range(30))
    kinds = Counter()
    for _, _, (first, second) in search.last_trace:
        assert first == second  # both candidates move the same cannon: one shared reveal per world
        kinds[round(abs(first) * 8)] += 1
    assert set(kinds) <= set(range(1, 7)) and sum(kinds.values()) == 30
    if stratified:
        # 30 worlds over the pool (2, 2, 2, 2, 2, 5) of 15: near-proportional counts (4, 4, 4, 4, 4, 10).
        expected = {kind: 30 * (5 if kind == 6 else 2) / 15 for kind in range(1, 7)}
        assert all(abs(kinds[kind] - expected[kind]) <= 1.5 for kind in expected), kinds


def test_stratified_reveals_give_every_flip_candidate_the_same_identity_in_a_world():
    # Two different hidden pieces (both cannons): with stratified reveals each world reveals one identity for both,
    # common random numbers for the comparison; independent worlds draw them separately.
    actions = {action_code("b2b3"), action_code("h2h3")}

    def evaluator(rows):
        logits = np.zeros((len(rows), max(len(row.legal_actions) for row in rows)), np.float32)
        values = np.zeros(len(rows), np.float32)
        for index, row in enumerate(rows):
            if len(row.history):
                values[index] = int(row.history[0, 3]) / 8 * (-1 if row.black_to_move else 1)
            else:
                logits[index, :len(row.legal_actions)] = [
                    0 if action in actions else -np.inf for action in row.legal_actions
                ]
        return logits, values

    shared = {}
    for stratified in (True, False):
        config = SearchConfig(simulations=40, candidates=2, gumbel_scale=0, stratified_reveals=stratified)
        search = FastSearch(evaluator, config, seed=78)
        with FastGame(127) as native:
            search.evaluate(native, record_trace=True)
        shared[stratified] = sum(first == second for _, _, (first, second) in search.last_trace)
    assert shared[True] == 20
    assert shared[False] < 20


def _root_action(row, root_ply):
    origin, destination = map(int, row.history[root_ply, :2])
    if row.black_to_move:
        origin, destination = FLIPPED_SQUARES[origin], FLIPPED_SQUARES[destination]
    return origin * 90 + destination


@pytest.mark.parametrize(("simulations", "candidates", "maximum", "batch_size"), [
    (1, 1, 1, 1), (5, 5, 5, 2), (17, 5, 17, 64), (25, 7, 37, 3),
])
def test_gumbel_schedule_and_improved_policy_match_the_python_scheduler(
    simulations, candidates, maximum, batch_size,
):
    with Game(127) as reference:
        reference.step(action_code("b2b9"))
        with FastGame.from_game(reference) as native:
            _lockstep(reference, native)
        turn, root_ply = reference.turn, len(reference.observe().history)
        actions = reference.observe().legal_actions
        logits = np.array([0.0625 * (a % 19) if a % 5 else -np.inf for a in actions])
        noise = 0.125 * np.array([int((a * 37) % 31) - 15 for a in actions], np.float64)
        baseline = 0.125

        def returns(action):
            return 0.125 * ((action * 37) % 11 - 5)

        def evaluator(rows):
            packed = np.zeros((len(rows), max(len(row.legal_actions) for row in rows)), np.float32)
            values = np.empty(len(rows), np.float32)
            for i, row in enumerate(rows):
                if len(row.history) == root_ply:
                    packed[i, :len(actions)] = logits
                    values[i] = baseline
                else:
                    v = returns(_root_action(row, root_ply))
                    values[i] = v if row.black_to_move == turn else -v
            return packed, values

        config = SearchConfig(batch_size=batch_size, adaptive_margin=2)
        search = FastSearch(evaluator, config, seed=498)
        budget = RootBudget(simulations, candidates, maximum)
        result = search.evaluate(reference, budget=budget, noise=noise, record_trace=True)

    normalized = logits - logits.max()
    node = _Node(turn, actions, _softmax(normalized).tolist())
    plan = _RootHalving(node, normalized, noise, baseline, config.c_visit, config.c_scale, False)
    expected_trace = []
    for slots, world in plan.schedule(simulations, candidates, maximum, config.adaptive_margin):
        block_returns = tuple(returns(actions[slot]) for slot in slots)
        expected_trace.append((slots, world, block_returns))
        for slot, value in zip(slots, block_returns, strict=True):
            node.visits[slot] += 1
            node.total_visits += 1
            node.value_sums[slot] += value
    assert list(search.last_trace) == expected_trace
    expected = plan.result()
    assert result.actions == expected.actions
    assert result.visits == expected.visits
    assert result.simulations == expected.simulations == sum(len(slots) for slots, _, _ in expected_trace)
    assert result.selected_action == expected.selected_action
    assert result.action_q == expected.action_q
    assert result.value == pytest.approx(expected.value, abs=1e-7)
    np.testing.assert_allclose(result.policy, expected.policy, rtol=1e-6, atol=1e-8)


def test_comparison_actions_actually_share_the_same_fresh_deal():
    actions = {action_code("b2b3"), action_code("b2b4")}

    def evaluator(rows):
        logits = np.zeros((len(rows), max(len(row.legal_actions) for row in rows)), np.float32)
        values = np.zeros(len(rows), np.float32)
        for index, row in enumerate(rows):
            if len(row.history):
                # Both candidates reveal the same dark piece. Its sampled identity
                # stays public even where a reused node sends us to deeper leaves.
                kind = int(row.history[0, 3])
                assert 1 <= kind <= 6
                values[index] = kind / 8 * (-1 if row.black_to_move else 1)
            else:
                logits[index, :len(row.legal_actions)] = [
                    0 if action in actions else -np.inf for action in row.legal_actions
                ]
        return logits, values

    search = FastSearch(evaluator, SearchConfig(simulations=24, candidates=2, gumbel_scale=0), seed=932)
    with FastGame(127) as native:
        result = search.evaluate(native, record_trace=True)
    assert result.simulations == 24
    assert [world for _, world, _ in search.last_trace] == list(range(12))
    for slots, _, (first, second) in search.last_trace:
        assert {result.actions[i] for i in slots} == actions
        assert first == second
    assert len({values[0] for _, _, values in search.last_trace}) > 1


@pytest.mark.parametrize(("seed", "prefix", "move", "outcome"), [
    (7, 91, "g7d7", -1), (20, 108, "e6f6", 1),
], ids=("black-mates", "red-mates"))
def test_search_finds_a_mate_and_backs_it_up_from_either_movers_view(seed, prefix, move, outcome):
    rng = Random(0x140129F + seed)
    winning = action_code(move)
    with Game(seed) as reference, FastGame(seed) as native:
        for _ in range(prefix):
            action = rng.choice(_lockstep(reference, native).legal_actions)
            reference.step(action)
            native.step(action)
        view = reference.observe()
        assert winning == rng.choice(view.legal_actions)
        proofs = reference.tactical_outcomes()
        win_slot = view.legal_actions.index(winning)
        assert proofs[win_slot] == 1
        other_slot = next(slot for slot, proof in enumerate(proofs) if proof is None)

        def evaluator(rows):
            logits = np.zeros((len(rows), max(len(row.legal_actions) for row in rows)), np.float32)
            for i, row in enumerate(rows):
                if row.global_features[19] == prefix / 128:
                    logits[i, :len(row.legal_actions)] = -np.inf
                    logits[i, win_slot] = 0.0
                    logits[i, other_slot] = 0.125
            return logits, np.zeros(len(rows), np.float32)

        search = FastSearch(evaluator, SearchConfig(simulations=9, candidates=2, gumbel_scale=0), seed=301)
        result = search.evaluate(native)
        assert result.selected_action == winning
        assert result.visits[win_slot] > 0
        assert result.action_q[win_slot] == 1.0
        assert result.value > 0
        assert result.policy[win_slot] > result.policy[other_slot]

        def root_prediction(rows):
            root, = rows
            assert root.global_features[19] == prefix / 128
            return evaluator(rows)

        proof_search = FastSearch(root_prediction, SearchConfig(tactical=True), seed=301)
        proof = proof_search.evaluate(native)
        assert proof.selected_action == view.legal_actions[proofs.index(1)]
        assert proof.proven_outcome == 1 and proof.value == 1
        assert proof.simulations == 0

        reference.step(winning)
        native.step(winning)
        terminal = _lockstep(reference, native)
        assert native.outcome == outcome
        assert terminal.in_check
        assert "K" in native.truth and "k" in native.truth


@pytest.mark.parametrize("full_fraction", [0.5, 1.0])
def test_engine_harvests_completed_games_with_the_assigned_search_budget(full_fraction):
    config = SearchConfig(
        simulations=7, candidates=3, fast_simulations=3, fast_candidates=2,
        full_fraction=full_fraction, max_plies=3, opening_plies=2, temperature=0, batch_size=2,
    )
    positions, finished = [], []
    with FastEngine(config, capacity=4, seed=8) as engine:
        for seed in (4, 25, 29, 37):
            engine.add_game(seed)
        while engine.active_games:
            rows = engine.request()
            if len(rows):
                width = max(len(row.legal_actions) for row in rows)
                # Supply an interleaved array like the packed Actor path can return.
                logits = np.zeros((len(rows), width * 2), np.float32)[:, ::2]
                values = np.zeros(len(rows) * 2, np.float32)[::2]
                engine.respond(logits, values)
            harvested, games = engine.harvest()
            positions.extend(harvested)
            finished.extend(games)
        assert engine.simulations == sum(row.simulations for row in positions)
    assert len(positions) == 12 and len(finished) == 4
    assert {row.full for row in positions} == ({True} if full_fraction == 1 else {True, False})
    for game in finished:
        assert game.capped and game.outcome == 0
        played = sorted((row for row in positions if row.game_id == game.game_id), key=lambda row: row.ply)
        assert [row.ply for row in played] == [0, 1, 2]
        assert [row.selected_action for row in played] == game.actions.tolist()
        assert all(row.simulations == (config.simulations if row.full else config.fast_simulations)
                   for row in played)


def test_opening_temperature_samples_policy_then_returns_to_the_bracket_winner():
    selected = []
    for temperature in (0, 1):
        config = SearchConfig(
            simulations=1, candidates=1, gumbel_scale=0, opening_plies=1,
            temperature=temperature, max_plies=2,
        )
        positions = []
        with FastEngine(config, seed=257) as engine:
            engine.add_game(127)
            while engine.active_games:
                rows = engine.request()
                if len(rows):
                    engine.respond(np.zeros_like(rows.legal_actions, dtype=np.float32),
                                   np.zeros(len(rows), np.float32))
                harvested, _ = engine.harvest()
                positions.extend(harvested)
        opened, replied = positions
        assert opened.ply == 0 and replied.ply == 1
        np.testing.assert_allclose(opened.policy, 1 / len(opened.policy))
        if temperature == 0:
            assert opened.selected_action == min(opened.observation.legal_actions)
        assert replied.selected_action == min(replied.observation.legal_actions)
        selected.append(opened.selected_action)
    assert selected[0] != selected[1]


def _vmix_target(logits, value, visits, action_q, c_visit, c_scale, completion=None):
    """Gumbel MuZero's completed-Q policy target, computed directly from the root statistics."""
    prior = _softmax(np.asarray(logits, np.float64))
    visits = np.asarray(visits, np.float64)
    q = np.nan_to_num(np.asarray(action_q, np.float64))
    seen = visits > 0
    if completion is None:
        mean = (prior[seen] * q[seen]).sum() / prior[seen].sum()
        completion = (value + visits.sum() * mean) / (1 + visits.sum())
    scale = (c_visit + visits.max()) * c_scale * 0.5
    return _softmax(np.asarray(logits, np.float64) + np.where(seen, (q - completion) * scale, 0.0))


def test_policy_target_completes_unvisited_actions_with_vmix():
    # The searched best move has Q equal to the raw root value: the old target gave it no lift over unsearched moves.
    best = action_code("a0a1")
    with Game(127) as game:
        actions = game.observe().legal_actions
    logits = np.where(np.asarray(actions) == best, np.log(0.35 * (len(actions) - 1) / 0.65), 0.0)

    def evaluator(rows):
        packed = np.zeros((len(rows), max(len(row.legal_actions) for row in rows)), np.float32)
        values = np.empty(len(rows), np.float32)
        for i, row in enumerate(rows):
            if len(row.history) == 0:
                packed[i, :len(actions)] = logits
                values[i] = 0.1
            else:
                v = 0.1 if _root_action(row, 0) == best else -0.1
                values[i] = -v if row.black_to_move else v
        return packed, values

    config = SearchConfig(c_visit=50, c_scale=0.45, gumbel_scale=0, adaptive_margin=0)
    with Game(127) as game:
        result = FastSearch(evaluator, config).evaluate(
            game, budget=RootBudget(96, 8, 96), noise=np.zeros(len(actions)))
    slot = actions.index(best)
    assert result.selected_action == best and result.visits[slot] == 28 and sum(result.visits) == 96
    assert result.action_q[slot] == pytest.approx(0.1, abs=1e-6)
    expected = _vmix_target(logits, 0.1, result.visits, [np.nan if q is None else q for q in result.action_q],
                            config.c_visit, config.c_scale)
    np.testing.assert_allclose(result.policy, expected, rtol=1e-5, atol=1e-8)
    old = _vmix_target(logits, 0.1, result.visits, [np.nan if q is None else q for q in result.action_q],
                       config.c_visit, config.c_scale, completion=0.1)
    assert result.policy[slot] > old[slot] + 0.1


def test_selfplay_harvests_root_statistics_and_opening_keeps_raw_value_sampling():
    # Two strong-prior candidates are searched and both score Q = -0.5 against a raw root value of +0.5. The raw
    # value scores give them almost no opening mass; the v_mix target gives them more than half.
    config = SearchConfig(simulations=16, candidates=2, gumbel_scale=0, opening_plies=1, temperature=1,
                          max_plies=1, c_scale=1.0, adaptive_margin=0)

    def root_logits(width):
        return np.where(np.arange(width) < 2, 5.0, 0.0)

    positions = []
    with FastEngine(config, capacity=50, seed=91) as engine:
        started = 0
        while started < 200 or engine.active_games:
            while started < 200 and engine.active_games < engine.capacity:
                engine.add_game(1000 + started)
                started += 1
            rows = engine.request()
            if len(rows):
                packed = np.zeros(rows.legal_actions.shape, np.float32)
                values = np.empty(len(rows), np.float32)
                for i, row in enumerate(rows):
                    if len(row.history) == 0:
                        packed[i, :len(row.legal_actions)] = root_logits(len(row.legal_actions))
                        values[i] = 0.5
                    else:
                        values[i] = 0.5 if row.black_to_move else -0.5
                engine.respond(packed, values)
            positions.extend(engine.harvest()[0])
    assert len(positions) == 200
    searched = 0
    for row in positions:
        assert row.visits.tolist()[:2] == [8, 8] and row.visits.sum() == row.simulations == 16
        np.testing.assert_allclose(row.action_q[:2], -0.5, atol=1e-6)
        assert np.isnan(row.action_q[2:]).all()
        width = len(row.observation.legal_actions)
        expected = _vmix_target(root_logits(width), 0.5, row.visits, row.action_q, config.c_visit, config.c_scale)
        np.testing.assert_allclose(row.policy, expected, rtol=1e-5, atol=1e-8)
        assert row.policy[:2].sum() > 0.5
        searched += row.selected_action in row.observation.legal_actions[:2]
    assert searched <= 3


def _check_offsets(values, offset, count, *, allow_empty=False):
    assert offset.dtype == np.int64 and offset.shape == (count + 1,)
    assert offset[0] == 0 and offset[-1] == len(values)
    assert np.all(np.diff(offset) >= (0 if allow_empty else 1))


def test_worker_predictions_match_actor_on_mixed_history_lengths():
    from jieqi_rl.selfplay import encoded_search_predictions
    from jieqi_rl.train import Actor

    with FastGame(3) as initial, FastGame(127) as shallow, FastGame(0) as long, \
            FastEngine(capacity=3, selfplay=False) as engine:
        shallow.step(action_code("b2b9"))
        rng = Random(14)
        for _ in range(72):
            long.step(rng.choice(long.legal_actions))
        for game in (initial, shallow, long):
            engine.add_search(game)
        request = engine.request()
        assert sorted(request.history_counts.tolist()) == [0, 1, 64]
        assert len(set(request.legal_counts.tolist())) > 1
        device = torch.device("cpu")
        model = PolicyValueNet(ModelConfig.small()).eval()
        actor = Actor(model, SimpleNamespace(device=device, amp=nullcontext), batch_size=32)
        expected = actor.encoded_search_predictions(request)
        actual = encoded_search_predictions(model, request, device)
    for worker, reference in zip(actual, expected, strict=True):
        assert worker.dtype == np.float32
        np.testing.assert_array_equal(worker, reference)


def test_checkpoint_mtime_reloads_replaced_weights(tmp_path):
    from jieqi_rl.selfplay import _load_checkpoint, actor_digest

    config = ModelConfig.small()
    model = PolicyValueNet(config)
    path = tmp_path / "last.pt"
    payload = {"model_config": asdict(config), "model": model.state_dict(), "step": 17}
    torch.save(payload, path)
    device = torch.device("cpu")
    first = _load_checkpoint(path, device, None)
    assert first.step == 17
    assert not first.model.training
    assert _load_checkpoint(path, device, first) is first
    # The actor ID depends on the weights alone: a renamed copy with another step keeps it.
    copy = tmp_path / "copy.pt"
    torch.save(dict(payload, step=99), copy)
    weights = payload["model"]
    assert first.actor_id == actor_digest(weights, payload["model_config"]) == _load_checkpoint(copy, device, None).actor_id > 0
    # The model config is part of the identity.
    assert actor_digest(weights, dict(payload["model_config"], heads=99)) != first.actor_id

    key, parameter = next(iter(payload["model"].items()))
    payload["model"][key] = torch.full_like(parameter, 0.125)
    payload["step"] = 18
    replacement = tmp_path / "last.partial"
    torch.save(payload, replacement)
    mtime = first.mtime_ns + 2_000_000_000
    os.utime(replacement, ns=(mtime, mtime))
    os.replace(replacement, path)
    second = _load_checkpoint(path, device, first)
    assert second.step == 18
    assert second.mtime_ns == path.stat().st_mtime_ns
    torch.testing.assert_close(second.model.state_dict()[key], payload["model"][key])
    assert not torch.equal(first.model.state_dict()[key], second.model.state_dict()[key])
    assert second.actor_id != first.actor_id


def test_worker_writes_a_replayable_cpu_shard(tmp_path):
    run, out = tmp_path / "run", tmp_path / "data"
    run.mkdir()
    torch.manual_seed(441)
    config = ModelConfig.small()
    torch.save({"model_config": asdict(config), "model": PolicyValueNet(config).state_dict(), "step": 17},
               run / "last.pt")
    process = subprocess.run([
        sys.executable, "-m", "jieqi_rl.selfplay", "--run", str(run), "--out", str(out),
        "--worker", "3", "--threads", "2", "--games-per-engine", "2", "--simulations", "5",
        "--candidates", "3", "--fast-simulations", "2", "--fast-candidates", "2",
        "--full-fraction", "0.5", "--opening-plies", "2", "--temperature", "1",
        "--max-plies", "4", "--games-per-shard", "4", "--shards", "1", "--device", "cpu", "--seed", "994",
    ], cwd=Path(__file__).resolve().parents[1], timeout=90, capture_output=True, text=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    assert process.returncode == 0, process.stderr
    metric, = (json.loads(line) for line in process.stdout.splitlines() if line.strip())
    assert metric["games"] == 4
    assert metric["positions"] == 16
    assert metric["positions_per_second"] > 0 and metric["simulations_per_second"] > 0
    path, = out.glob("worker-003/shard-*.npz")
    assert not list(out.rglob("*.partial"))
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {name: data[name] for name in data.files if name != "meta"}
    assert meta["format"] == "selfplay-1" and meta["checkpoint_step"] == 17
    from jieqi_rl.learner import load_selfplay
    from jieqi_rl.selfplay import _load_checkpoint
    actor = _load_checkpoint(run / "last.pt", torch.device("cpu"), None).actor_id
    assert meta["policy_target_version"] == int(arrays["policy_target_version"]) == 2
    assert arrays["actor_id"].dtype == np.int64 and (arrays["actor_id"] == actor).all()
    assert arrays["visits"].dtype == np.uint16 and arrays["action_q"].dtype == np.float16
    assert len(arrays["visits"]) == len(arrays["action_q"]) == len(arrays["legal"])
    sums = np.add.reduceat(arrays["visits"].astype(np.int64), arrays["legal_offsets"][:-1])
    assert sums.tolist() == np.where(arrays["full"], 5, 2).tolist()
    assert np.array_equal(np.isnan(arrays["action_q"]), arrays["visits"] == 0)
    assert (load_selfplay(path)["target_version"] == 2).all()
    assert arrays["policy"].dtype == np.float16
    assert arrays["root_value"].dtype == np.float16
    assert arrays["selected"].dtype == np.int16
    assert arrays["full"].dtype == np.bool_
    positions, games = len(arrays["board"]), len(arrays["game_seed"])
    assert len(set(arrays["game_seed"])) == games == 4
    assert len(arrays["policy"]) == len(arrays["legal"])
    _check_offsets(arrays["history"], arrays["history_offsets"], positions, allow_empty=True)
    _check_offsets(arrays["legal"], arrays["legal_offsets"], positions)
    _check_offsets(arrays["game_actions"], arrays["game_action_offsets"], games)
    batch = collate([jqe_data.observation_at(arrays, index) for index in range(positions)])
    assert batch.board.shape == (16, 90)
    np.testing.assert_array_equal(
        arrays["result"], arrays["game_outcome"][arrays["game"]] * np.where(arrays["black_to_move"], -1, 1),
    )
    for game_id, seed in enumerate(arrays["game_seed"]):
        indices = np.flatnonzero(arrays["game"] == game_id)
        indices = indices[np.argsort(arrays["ply"][indices])]
        start, stop = arrays["game_action_offsets"][game_id:game_id + 2]
        assert arrays["ply"][indices].tolist() == list(range(stop - start))
        with Game(int(seed)) as replay:
            for index, action in zip(indices, arrays["game_actions"][start:stop], strict=True):
                row = jqe_data.observation_at(arrays, index)
                _assert_encoding(row, encode_observation(replay.observe()))
                lo, hi = arrays["legal_offsets"][index:index + 2]
                p = arrays["policy"][lo:hi]
                assert np.all(np.isfinite(p)) and np.all(p >= 0)
                assert p.astype(np.float32).sum() == pytest.approx(1, abs=0.001)
                assert action == arrays["selected"][index] and action in row.legal_actions
                assert -1 <= arrays["root_value"][index] <= 1
                replay.step(int(action))
            assert arrays["game_capped"][game_id] == (replay.outcome is None)
            assert arrays["game_outcome"][game_id] == (replay.outcome or 0)


def _position_with_unseen_losses(seed: int, losses: int = 2) -> FastGame:
    """Random play until the mover has lost at least `losses` face-down pieces without seeing them."""
    rng = Random(seed)
    native = FastGame(seed)
    while native.outcome is None:
        row = native.encode()
        unseen = round(float(row.global_features[7]) * 15)
        kinds = int(np.count_nonzero(row.global_features[:6]))
        if unseen >= losses and kinds >= 2 and native.ply >= 8:
            return native
        native.step(int(rng.choice(row.legal_actions.tolist())))
    native.close()
    raise AssertionError("no position with unseen losses in this game")


def _search_depths(config: SearchConfig) -> tuple[Counter, object]:
    """Plies below the root of every row a search sends to the network, and its result."""
    native = _position_with_unseen_losses(20261128)
    root_ply = native.ply
    depths = Counter()

    def evaluator(rows):
        width = max(len(row.legal_actions) for row in rows)
        logits = np.zeros((len(rows), width), np.float32)
        values = np.zeros(len(rows), np.float32)
        for index, row in enumerate(rows):
            depths[round(float(row.global_features[19]) * 128) - root_ply] += 1
            values[index] = 0.1 * np.tanh(row.global_features[6] - row.global_features[14])
        return logits, values

    try:
        result = FastSearch(evaluator, config, seed=77).evaluate(native)
    finally:
        native.close()
    depths.pop(0)  # the root row
    return depths, result


_MERGE = SearchConfig(simulations=96, candidates=8, gumbel_scale=0)


def test_merged_tree_keys_reach_past_the_opponent_after_unseen_losses():
    share = {}
    for keys in (0, 1, 2):
        depths, result = _search_depths(replace(_MERGE, tree_keys=keys))
        assert result.simulations == 96
        share[keys] = depths[1] / sum(depths.values())
        if keys:  # with a flat prior the next ply is mostly a fresh opponent reply, one ply further down
            assert sum(count for depth, count in depths.items() if depth >= 2) > 0.6 * sum(depths.values())
    # Each redealt world gives the opponent a different private past, so the original keys open a fresh
    # opponent node below the root move in almost every simulation.
    assert share[1] < 0.3 and share[2] < 0.3
    assert share[0] > 3 * max(share[1], share[2])


def test_defaults_keep_the_original_search_and_bad_settings_are_rejected():
    default_depths, default = _search_depths(_MERGE)
    explicit_depths, explicit = _search_depths(replace(_MERGE, tree_keys=0, fpu_reduction=-1.0))
    assert default_depths == explicit_depths
    assert default.selected_action == explicit.selected_action
    assert np.array_equal(default.visits, explicit.visits)
    with pytest.raises(ValueError):
        FastEngine(SearchConfig(tree_keys=3), seed=0, selfplay=False)
    with pytest.raises((ValueError, RuntimeError)):
        FastEngine(SearchConfig(fpu_reduction=float("nan")), seed=0, selfplay=False)


def test_first_play_urgency_changes_only_interior_choices():
    plain_depths, plain = _search_depths(replace(_MERGE, tree_keys=1))
    fpu_depths, fpu = _search_depths(replace(_MERGE, tree_keys=1, fpu_reduction=0.2))
    assert plain.simulations == fpu.simulations == 96
    assert sum(plain_depths.values()) == sum(fpu_depths.values())
    assert plain_depths != fpu_depths


def test_value_offset_shifts_network_values_and_is_bounded():
    _, plain = _search_depths(replace(_MERGE, tree_keys=1))
    _, zero = _search_depths(replace(_MERGE, tree_keys=1, value_offset=0.0))
    _, shifted = _search_depths(replace(_MERGE, tree_keys=1, value_offset=0.05))
    assert np.array_equal(plain.visits, zero.visits) and plain.value == zero.value
    assert shifted.value != plain.value
    with pytest.raises((ValueError, RuntimeError)):
        FastEngine(SearchConfig(value_offset=0.75), seed=0, selfplay=False)
