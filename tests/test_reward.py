"""Outcome utilities and the material potential read from one player's observation."""

from random import Random

import pytest

from jieqi_rl.game import Game, action_code
from jieqi_rl.reward import (
    DECISIVE_LEAD, FULL_MATERIAL, POOL_VALUES, RewardConfig, annealed, material_potential, true_material_lead,
)
from jieqi.setup import POOL_KINDS, Color

VALUE = dict(zip(POOL_KINDS, POOL_VALUES))


def test_outcome_utilities_and_validation():
    reward = RewardConfig(draw=-0.1)
    assert [reward.utility(reward.target(result)) for result in (1, 0, -1)] == [1.0, -0.1, -1.0]
    assert RewardConfig().utility(RewardConfig().target(0, lead=30)) == 0.0  # Draws are flat by default.
    for invalid in (dict(draw=1.5), dict(draw=-2), dict(shaping=-0.1), dict(draw_margin=1.2), dict(draw_margin=-1)):
        with pytest.raises(ValueError):
            RewardConfig(**invalid)


def test_graded_draws_are_zero_sum_bounded_and_never_outrank_a_real_result():
    reward = RewardConfig(draw_margin=0.5)
    assert reward.target(0, lead=DECISIVE_LEAD / 2) == pytest.approx((0.25, 0.75, 0.0))
    assert reward.target(0, lead=-DECISIVE_LEAD / 2) == pytest.approx((0.0, 0.75, 0.25))
    assert reward.target(0, lead=1000) == pytest.approx((0.5, 0.5, 0.0))  # A lead counts at most once.
    assert reward.target(1, lead=-40) == (1.0, 0.0, 0.0)  # Real results ignore material.
    assert reward.target(-1, lead=40) == (0.0, 0.0, 1.0)
    for lead in (-48, -7.5, 0, 3, 48):
        mine, theirs = reward.target(0, lead), reward.target(0, -lead)
        assert sum(mine) == pytest.approx(1)
        assert reward.utility(mine) == pytest.approx(-reward.utility(theirs))
        assert -1 < reward.utility(mine) < 1
    # A constant draw utility applies to the share of the game that still counts as drawn.
    assert RewardConfig(draw=-0.2, draw_margin=0.5).utility(reward.target(0, lead=5)) == pytest.approx(0.25 - 0.15)


def test_true_material_lead_reads_the_revealed_board():
    with Game(127) as game:
        assert true_material_lead(game.truth) == 0
        assert sorted(game.truth.upper().replace(".", "")) == sorted("K" * 2 + "RRNNBBAACCPPPPP" * 2)
        game.step(action_code("b2b9"))
        captured = game.observe(0).history[0].captured_identity
        assert true_material_lead(game.truth) == VALUE[captured]
        assert "X" not in game.truth.upper()


def test_shaping_weight_anneals_linearly_to_zero():
    assert [annealed(0.8, iteration, 4) for iteration in (1, 2, 3, 5, 9)] == pytest.approx([0.8, 0.6, 0.4, 0, 0])
    assert annealed(0.8, 1000, 0) == 0.8


def test_potential_values_what_each_player_actually_knows():
    assert FULL_MATERIAL == 48
    with Game(127) as game:
        assert material_potential(game.observe()) == 0
        game.step(action_code("b2b9"))  # A dark red piece captures a dark black piece.
        black = game.observe()
        # Black never learns which of its fifteen pieces left, so it loses an average one.
        assert material_potential(black) == pytest.approx(-(FULL_MATERIAL / 15) / FULL_MATERIAL)
        quiet = next(action for action in black.legal_actions if black.board[action % 90] == ".")
        game.step(quiet)
        red = game.observe()
        # Red saw exactly what it took. Reveals alone never move the expectation.
        assert material_potential(red) == pytest.approx(VALUE[red.history[0].captured_identity] / FULL_MATERIAL)


def test_potential_is_the_true_material_lead_until_the_mover_loses_a_piece_unseen():
    rng = Random(31)
    exact = 0
    with Game(55) as game:
        while game.outcome is None:
            observation = game.observe()
            potential = material_potential(observation)
            assert -1 <= potential <= 1
            # The mover knows everything it captured. Its only blind spot is its own dark losses.
            if observation.pools[observation.turn].unknown_captured_count == 0:
                material = {Color.RED: 0.0, Color.BLACK: 0.0}
                for piece in game._record.board:
                    if piece is not None and piece.kind in VALUE:
                        material[piece.color] += VALUE[piece.kind]
                lead = material[Color.RED] - material[Color.BLACK]
                assert potential == pytest.approx((-lead if observation.turn else lead) / FULL_MATERIAL)
                exact += 1
            game.step(rng.choice(observation.legal_actions))
    assert exact >= 10
