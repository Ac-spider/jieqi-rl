import math

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from jieqi_rl.diagnostics import policy_totals, summarize_policy, summarize_wdl, wdl_totals


def test_policy_entropy_and_top_probability_ignore_forced_moves_and_padding():
    logits = torch.tensor([
        [-torch.inf, 0, -torch.inf, -torch.inf],
        [0, 0, 0, -torch.inf],
        [math.log(0.99), -torch.inf, math.log(0.01), -torch.inf],
    ])
    legal = torch.isfinite(logits)
    totals = policy_totals(Categorical(logits=logits), legal)
    first = policy_totals(Categorical(logits=logits[:1]), legal[:1])
    rest = policy_totals(Categorical(logits=logits[1:]), legal[1:])
    torch.testing.assert_close(first + rest, totals)

    report = summarize_policy(totals.tolist())
    binary_entropy = -(0.99 * math.log2(0.99) + 0.01 * math.log2(0.01))
    assert report == pytest.approx(dict(
        policy_choice_positions=2,
        policy_forced_fraction=1 / 3,
        policy_mean_legal_moves=2,
        policy_normalized_entropy=(1 + binary_entropy) / 2,
        policy_top_probability=(1 / 3 + 0.99) / 2,
        policy_near_deterministic_rate=0.5,
        policy_low_entropy_rate=0.5,
    ))
    forced_report = summarize_policy(first.tolist())
    assert forced_report["policy_forced_fraction"] == 1
    assert forced_report["policy_normalized_entropy"] is None
    assert forced_report["policy_top_probability"] is None


def test_policy_phase_mask_excludes_every_counter_and_handles_invalid_padding():
    logits = torch.tensor([
        [-torch.inf, 0],
        [0, 0],
        [-torch.inf, -torch.inf],
    ])
    legal = torch.isfinite(logits)
    policy = Categorical(logits=logits, validate_args=False)
    selected = policy_totals(policy, legal, row_mask=torch.tensor([False, True, False]))
    assert summarize_policy(selected.tolist()) == pytest.approx(dict(
        policy_choice_positions=1,
        policy_forced_fraction=0,
        policy_mean_legal_moves=2,
        policy_normalized_entropy=1,
        policy_top_probability=0.5,
        policy_near_deterministic_rate=0,
        policy_low_entropy_rate=0,
    ))


def test_wdl_scores_are_computed_from_true_rules_labels_and_merge_across_ranks():
    probabilities = np.array([
        [0.94, 0.04, 0.02],
        [0.05, 0.10, 0.85],
        [0.11, 0.61, 0.28],
        [0.36, 0.33, 0.31],
    ])
    classes = np.array([0, 0, 1, 2])
    shaped = np.array([0.10, -0.20, 0.03, -0.15])
    logs = np.log(probabilities)
    totals = wdl_totals(logs, classes, shaped)
    merged = wdl_totals(logs[:2], classes[:2], shaped[:2]) + wdl_totals(logs[2:], classes[2:], shaped[2:])
    np.testing.assert_allclose(merged, totals)
    report = summarize_wdl(merged.tolist())
    assert report["true_wdl_accuracy"] == 0.5
    assert report["true_wdl_mean_confidence"] == pytest.approx((0.94 + 0.85 + 0.61 + 0.36) / 4)
    assert report["true_wdl_ece"] == pytest.approx((0.06 + 0.85 + 0.39 + 0.36) / 4)
    assert report["true_wdl_confident_count"] == 2
    assert report["true_wdl_confident_wrong_count"] == 1
    assert report["true_wdl_confident_wrong_rate"] == 0.5
    assert report["true_wdl_nll"] == pytest.approx(-math.log(0.94 * 0.05 * 0.61 * 0.31) / 4)
    assert report["true_wdl_brier"] == pytest.approx(
        (0.06**2 + 0.04**2 + 0.02**2 + 0.95**2 + 0.10**2 + 0.85**2
         + 0.11**2 + 0.39**2 + 0.28**2 + 0.36**2 + 0.33**2 + 0.69**2) / 4
    )
    assert report["shaped_true_value_mean_gap"] == pytest.approx((-0.82 + 0.60 + 0.20 - 0.20) / 4)
    assert report["shaped_true_value_mean_abs_gap"] == pytest.approx((0.82 + 0.60 + 0.20 + 0.20) / 4)
    assert report["true_wdl_predicted_draw_rate"] == pytest.approx((0.04 + 0.10 + 0.61 + 0.33) / 4)
    assert report["true_wdl_observed_draw_rate"] == 0.25


def test_ece_compares_observed_accuracy_to_average_confidence_within_bin():
    probabilities = np.array([[0.65, 0.3, 0.05], [0.66, 0.3, 0.04]])
    report = summarize_wdl(wdl_totals(np.log(probabilities), np.array([0, 1]), np.zeros(2)))
    assert report["true_wdl_ece"] == pytest.approx(abs((0.65 + 0.66) / 2 - 0.5))
    assert report["true_wdl_confident_wrong_rate"] is None

    no_forecasts = summarize_wdl(wdl_totals(np.empty((0, 3)), np.array([]), np.array([])))
    assert no_forecasts["true_wdl_positions"] == 0
    assert no_forecasts["true_wdl_nll"] is None
    assert no_forecasts["true_wdl_ece"] is None
