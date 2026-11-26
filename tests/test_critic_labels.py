import pytest

from jieqi_rl.critic_labels import CriticAuxTarget, CriticTrace, visible_material


def test_visible_material_is_public_symmetric_and_ignores_kings():
    assert visible_material("KXr.kxR") == 0
    assert visible_material("RXxk") == 9
    assert visible_material("rXxK") == -9
    assert 3 < visible_material("X") < 4


def test_current_win_and_opponent_reply_win_use_completed_rules_result():
    trace = CriticTrace()
    for score in (0, 0, 9):
        trace.record(score)
    assert trace.targets(1, 0, 1) == CriticAuxTarget((1, None, 0), (None, None))
    assert trace.targets(0, 1, 1) == CriticAuxTarget((0, 1, 0), (None, None))
    assert trace.targets(0, 1, 0) == CriticAuxTarget((0, 0, 0), (None, None))
    with pytest.raises(ValueError, match="played position"):
        trace.targets(2, 0, 1)


def test_tactical_capture_uses_public_token_and_material_uses_exact_horizons():
    trace = CriticTrace()
    # A quiet opponent reveal may shift the proxy sharply. Only actual red
    # chariot/horse/cannon captures count, and an unknown dark capture cannot.
    scores = (0, -6, -8, -11, -13, -15, -18, -3, -2, 1, 2)
    captures = (".", "X", "B", "r", ".", "N", ".", ".", ".", ".")
    for score, captured in zip(scores[:-1], captures, strict=True):
        trace.record(score, captured=captured)
    trace.record(scores[-1])

    assert trace.targets(0, 0, 0) == CriticAuxTarget((0, 0, 0), (-1, 0.2))
    assert trace.targets(0, 1, 0) == CriticAuxTarget((0, 0, 1), (1, -0.2))
    # At ply 1, the next five transitions include ply 5 where red loses its horse.
    assert trace.targets(1, 0, 0) == CriticAuxTarget((0, 0, 1), (-1, None))
    assert trace.targets(8, 0, 0) == CriticAuxTarget((0, 0, 0), (None, None))
