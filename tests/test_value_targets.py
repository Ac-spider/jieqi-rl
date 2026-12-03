import numpy as np
import pytest
import torch

from jieqi_rl import learner


def _games():
    """Red wins game 0. Game 1 is capped with a final fast root favoring Red."""
    return {
        "game": np.array([0] * 5 + [1] * 3),
        "ply": np.array([38, 39, 40, 41, 42, 10, 11, 12]),
        "black_to_move": np.array([False, True, False, True, False, False, True, False]),
        "root_value": np.array([.25, -.5, .75, -.125, .375, -.25, .25, .5]),
        "full": np.array([False, True, False, True, False, True, False, False]),
        "result": np.array([1, -1, 1, -1, 1, 0, 0, 0]),
        "capped": np.array([False] * 5 + [True] * 3),
    }


def _targets(arrays, **kwargs):
    target = learner.build_selfplay_value_targets(arrays, learner.ValueTargets(**kwargs))
    np.testing.assert_allclose(target.sum(1), 1)
    assert (target >= 0).all()
    return target


@pytest.mark.parametrize(("options", "expected"), [
    (dict(mode="n-step", n_step=1), [.5, -.75, .125, -.375, 1, -.25, -.5, .5]),
    (dict(mode="n-step", n_step=2, full_only=True), [.125, -.125, 1, -1, 1, .5, -.5, .5]),
    (dict(mode="lambda", trace_lambda=.5, full_only=True), [.53125, -.5625, .5625, -1, 1, .5, -.5, .5]),
])
def test_td_uses_later_mover_perspectives_within_each_game(options, expected):
    permutation = [3, 7, 2, 0, 6, 5, 4, 1]
    arrays = {key: data[permutation] for key, data in _games().items()}
    target = _targets(arrays, result_weight=0, **options)
    np.testing.assert_allclose(target[:, 0] - target[:, 2], np.array(expected)[permutation])


@pytest.mark.parametrize("full_only", [False, True])
def test_lambda_endpoints_are_one_step_and_the_game_endpoint(full_only):
    arrays = _games()
    one = _targets(arrays, mode="n-step", n_step=1, full_only=full_only, result_weight=0)
    zero_lambda = _targets(arrays, mode="lambda", trace_lambda=0, full_only=full_only, result_weight=0)
    all_lambda = _targets(arrays, mode="lambda", trace_lambda=1, full_only=full_only, result_weight=.9)
    np.testing.assert_array_equal(one, zero_lambda)
    np.testing.assert_allclose(all_lambda[:, 0] - all_lambda[:, 2], [1, -1, 1, -1, 1, .5, -.5, .5])
    assert (all_lambda[:, 1] == 0).all()


@pytest.mark.parametrize("horizon", [2**31 - 1, 10**100])
def test_n_step_horizon_beyond_the_shard_uses_game_endpoints(horizon):
    target = _targets(_games(), mode="n-step", n_step=horizon, result_weight=0)
    np.testing.assert_allclose(target[:, 0] - target[:, 2], [1, -1, 1, -1, 1, .5, -.5, .5])


@pytest.mark.parametrize("mode", ["n-step", "lambda"])
def test_td_empty_shard_and_one_ply_games(mode):
    games = _games()
    empty = _targets({key: value[:0] for key, value in games.items()}, mode=mode, full_only=True)
    assert empty.shape == (0, 3)
    # Neither game has a later root. Black lost the first, and the second stopped on a fast root.
    single_ply = {key: value[[1, 6]] for key, value in games.items()}
    target = _targets(single_ply, mode=mode, result_weight=0, full_only=True)
    np.testing.assert_array_equal(target, [[0, 0, 1], [.625, 0, .375]])


def test_replay_builds_td_targets_before_combining_shard_local_game_ids(tmp_path):
    worker = tmp_path / "worker-000"
    worker.mkdir()
    for shard, final_black_value in enumerate((.75, -.375)):
        board = np.zeros((2, 90), np.uint8)
        board[:, 0] = np.arange(2) + 2 * shard
        np.savez(
            worker / f"shard-{shard:06d}.npz", board=board, global_features=np.zeros((2, 20), np.float32),
            history=np.empty((0, 6), np.uint8), history_offsets=np.zeros(3, np.int64),
            legal=np.array([1, 1], np.int16), legal_offsets=np.arange(3, dtype=np.int64),
            selected=np.array([1, 1], np.int16), policy=np.ones(2, np.float16),
            full=np.ones(2, bool), root_value=np.array([0, final_black_value], np.float16),
            game=np.zeros(2, np.int32), ply=np.array([0, 1], np.int16), black_to_move=np.array([False, True]),
            result=np.zeros(2, np.int8), game_capped=np.array([True]), meta='{"format": "selfplay-1"}',
        )
    stream = learner.SelfplayStream(
        [tmp_path], 4, window_shards=2, shards_per_group=2, result_weight=0, seed=17, rank=0, world_size=1,
        value_targets=learner.ValueTargets(mode="n-step", n_step=1, result_weight=0),
    )
    batch = next(iter(stream))
    targets = batch["wdl"][batch["board"][:, 0].argsort()]
    torch.testing.assert_close(targets[:, 0] - targets[:, 2], torch.tensor([-.75, .75, .375, -.375]))


def test_draw_aware_targets_keep_the_score_and_flip_only_win_and_loss():
    arrays = _games()
    fractions = [[.5, 1, .25], [.25, .5, .75]]
    mixed = _targets(arrays, mode="mix", result_weight=.5, draw_fractions=fractions)
    # Root Black -0.50 has 0.125 draw mass. The outcome is a loss.
    np.testing.assert_allclose(mixed[1], [.09375, .0625, .84375])
    td = _targets(arrays, mode="n-step", n_step=1, result_weight=0, draw_fractions=fractions)
    np.testing.assert_allclose(td[0], [.6875, .125, .1875])
    # The cap uses the last observed root, with draw mass, and never supplies a terminal draw label.
    np.testing.assert_allclose(td[6], [.125, .25, .625])
    high_mc = _targets(arrays, mode="n-step", n_step=1, result_weight=1, draw_fractions=fractions)
    np.testing.assert_allclose(high_mc[:5], np.eye(3)[[0, 2, 0, 2, 0]])
    np.testing.assert_allclose(high_mc[5:], td[5:])


def test_draw_fractions_use_the_root_phase_and_search_flag_at_boundaries():
    value = np.array([.25] * 8 + [-1, 1])
    full = np.array([False] * 4 + [True] * 4 + [False, True])
    ply = np.array([39, 40, 119, 120] * 2 + [119, 120])
    wdl = learner.searched_wdl(value, full, ply, [[0, .25, .5], [.75, 1, 0]])
    np.testing.assert_allclose(wdl[:, 1], [.0, .1875, .1875, .375, .5625, .75, .75, .0, 0, 0])
    np.testing.assert_allclose(wdl[:, 0] - wdl[:, 2], value)
    np.testing.assert_allclose(wdl.sum(axis=1), 1)
    assert (wdl >= 0).all()


def test_frozen_reference_kl_supervises_only_selfplay_outcome():
    device = torch.device("cpu")
    policy = torch.zeros(2, 2)
    batch = dict(
        legal_actions=torch.tensor([[0, 1], [0, 1]]),
        policy_target=torch.tensor([[1., 0.], [1., 0.]]),
        policy_weight=torch.ones(2),
        wdl=torch.tensor([[1., 0., 0.], [1., 0., 0.]]),
        value_weight=torch.zeros(2),
    )
    student = torch.zeros(2, 3, requires_grad=True)
    reference = torch.tensor([[2., 0., -2.]], requires_grad=True)
    loss, _, extra = learner.weighted_loss(
        (policy, student, student), batch, device, 0, 1, 0,
        reference_outcome=reference, reference_weight=.5,
    )
    probabilities = reference.detach().softmax(-1)
    expected_kl = (probabilities * (probabilities.log() + np.log(3))).sum()
    torch.testing.assert_close(extra["value_reference_kl"], expected_kl)
    loss.backward()
    torch.testing.assert_close(student.grad[0], .5 * (1 / 3 - probabilities[0]))
    assert not student.grad[1].count_nonzero()
    assert reference.grad is None


def _searched_game(**changes):
    """One Red-lost game of three plies; Red's first move flips the dark piece on square 0 with Q = .4."""
    board = np.zeros((3, 90), np.uint8)
    board[0, 0] = 15
    arrays = {
        "game": np.zeros(3, np.int32), "ply": np.arange(3), "black_to_move": np.array([False, True, False]),
        "root_value": np.array([.1, -.2, .3], np.float32), "full": np.ones(3, bool),
        "result": np.array([-1, 1, -1]), "capped": np.zeros(3, bool), "board": board,
        "selected": np.array([9, 89 * 90 + 80, 10 * 90 + 19], np.int16),
        "legal": np.array([9, 89 * 90 + 80, 10 * 90 + 19], np.int16), "legal_offsets": np.arange(4),
        "action_q": np.array([.4, .5, .6], np.float16), "visits": np.array([10, 10, 10], np.uint16),
        "policy": np.ones(3, np.float16),
    }
    arrays.update(changes)
    return arrays


def test_improved_root_value_weights_visited_q_by_the_improved_policy():
    arrays = {
        "root_value": np.array([.1, .2, 1.0, .3], np.float32), "legal_offsets": np.array([0, 3, 4, 6, 7]),
        "action_q": np.array([.5, .1, np.nan, .9, .4, .2, .7], np.float16),
        "visits": np.array([3, 1, 0, 5, 2, 2, 0], np.uint16),
        "policy": np.array([.6, .2, .2, 1, .5, .5, 1], np.float16),
    }
    # Row 0 renormalises over its visited moves; row 2 is proven; row 3 has no visited move.
    np.testing.assert_allclose(learner.improved_root_value(arrays), [(.6 * .5 + .2 * .1) / .8, .9, 1, .3],
                               rtol=1e-3)


def test_selected_q_and_chance_moves_read_the_played_move():
    arrays = _searched_game(visits=np.array([10, 0, 10], np.uint16))
    q = learner.selected_q(arrays)
    np.testing.assert_allclose(q[[0, 2]], [.4, .6], rtol=1e-3)
    assert np.isnan(q[1])
    np.testing.assert_array_equal(learner.chance_moves(arrays), [True, False, False])
    # Black's origin square 89 is stored at its mover-relative square 8.
    board = np.zeros((3, 90), np.uint8)
    board[1, 8] = 21
    np.testing.assert_array_equal(learner.chance_moves(_searched_game(board=board)), [False, True, False])


@pytest.mark.parametrize(("options", "expected"), [
    # Lambda 0: the flip's target is exactly its searched expectation.
    (dict(trace_lambda=0, result_weight=0), [.4, -.3, -1]),
    # Lambda 1: the realised result minus the flip's luck (next root .2 for Red against Q .4).
    (dict(trace_lambda=1, result_weight=0), [-.8, 1, -1]),
    (dict(trace_lambda=.5, result_weight=1), [-.8, 1, -1]),
])
def test_luck_correction_replaces_the_realised_reveal_by_its_expectation(options, expected):
    target = _targets(_searched_game(), mode="lambda", luck_correction=True, **options)
    np.testing.assert_allclose(target[:, 0] - target[:, 2], expected, atol=1e-3)


def test_luck_correction_changes_nothing_without_chance_moves():
    arrays = _searched_game(board=np.zeros((3, 90), np.uint8))
    plain = _targets(arrays, mode="lambda", trace_lambda=.7, result_weight=.25)
    corrected = _targets(arrays, mode="lambda", trace_lambda=.7, result_weight=.25, luck_correction=True)
    np.testing.assert_allclose(corrected, plain, atol=1e-6)


def test_luck_correction_needs_lambda_targets():
    with pytest.raises(ValueError):
        learner.ValueTargets(mode="n-step", luck_correction=True)
