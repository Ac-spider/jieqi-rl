"""Mergeable training diagnostics for the policy and the rules outcome head."""

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Categorical

POLICY_TOTALS = (
    "policy_positions", "policy_choice_positions", "policy_legal_moves_sum",
    "policy_normalized_entropy_sum", "policy_top_probability_sum", "policy_near_deterministic_count",
    "policy_low_entropy_count",
)
NEAR_DETERMINISTIC = 0.98
LOW_NORMALIZED_ENTROPY = 0.20
CONFIDENT_WDL = 0.80
CALIBRATION_BINS = 10

_WDL_BASE_TOTALS = (
    "true_wdl_positions", "true_wdl_brier_sum", "true_wdl_nll_sum", "true_wdl_correct_sum",
    "true_wdl_confidence_sum", "true_wdl_confident_count", "true_wdl_confident_wrong_count",
    "shaped_true_value_gap_sum", "shaped_true_value_abs_gap_sum",
    "predicted_win_sum", "predicted_draw_sum", "predicted_loss_sum",
    "observed_win_count", "observed_draw_count", "observed_loss_count",
)
WDL_TOTALS = _WDL_BASE_TOTALS + tuple(
    f"true_wdl_bin_{bin_index}_{metric}"
    for bin_index in range(CALIBRATION_BINS)
    for metric in ("count", "confidence_sum", "correct_sum")
)


def policy_rows(policy: Categorical, legal_mask: Tensor) -> Tensor:
    """Return per-row statistics on device. The policy must already mask illegal moves."""
    legal_moves = legal_mask.sum(dim=-1)
    has_choice = legal_moves > 1
    top_probability = policy.probs.amax(dim=-1)
    normalized_entropy = policy.entropy() / legal_moves.clamp_min(2).float().log()
    return torch.stack((
        torch.ones_like(legal_moves),
        has_choice,
        legal_moves,
        normalized_entropy.masked_fill(~has_choice, 0),
        top_probability.masked_fill(~has_choice, 0),
        has_choice & (top_probability >= NEAR_DETERMINISTIC),
        has_choice & (normalized_entropy < LOW_NORMALIZED_ENTROPY),
    ), dim=-1)


def policy_totals(policy: Categorical, legal_mask: Tensor, row_mask: Tensor | None = None) -> Tensor:
    """Sum raw values, omitting inactive rows from every count and denominator."""
    rows = policy_rows(policy, legal_mask)
    if row_mask is not None:
        rows = rows.masked_fill(~row_mask[:, None], 0)
    return rows.sum(dim=0)


def summarize_policy(totals) -> dict:
    stats = dict(zip(POLICY_TOTALS, totals, strict=True))
    positions, choices = int(stats["policy_positions"]), int(stats["policy_choice_positions"])
    return dict(
        policy_choice_positions=choices,
        policy_forced_fraction=(positions - choices) / positions if positions else None,
        policy_mean_legal_moves=stats["policy_legal_moves_sum"] / positions if positions else None,
        policy_normalized_entropy=stats["policy_normalized_entropy_sum"] / choices if choices else None,
        policy_top_probability=stats["policy_top_probability_sum"] / choices if choices else None,
        policy_near_deterministic_rate=stats["policy_near_deterministic_count"] / choices if choices else None,
        policy_low_entropy_rate=stats["policy_low_entropy_count"] / choices if choices else None,
    )


def wdl_totals(log_probs: np.ndarray, outcome_classes: np.ndarray, shaped_values: np.ndarray) -> np.ndarray:
    """Pair saved behavior-head log-probabilities with each decision's eventual rules outcome."""
    classes = np.asarray(outcome_classes, dtype=np.int64)
    log_probs = np.asarray(log_probs, dtype=np.float64)
    shaped_values = np.asarray(shaped_values, dtype=np.float64)
    count = classes.size
    if classes.shape != (count,) or log_probs.shape != (count, 3) or shaped_values.shape != (count,):
        raise ValueError("Expected [N, 3] WDL log-probabilities and [N] outcomes and shaped values")
    if ((classes < 0) | (classes > 2)).any():
        raise ValueError("WDL outcomes must be 0 for a win, 1 for a draw, or 2 for a loss")
    if not count:
        return np.zeros(len(WDL_TOTALS))

    probabilities = np.exp(log_probs)
    chosen_classes = probabilities.argmax(axis=-1)
    rows = np.arange(count)
    confidence = probabilities[rows, chosen_classes]
    correct = chosen_classes == classes
    confident = confidence >= CONFIDENT_WDL
    gap = shaped_values - (probabilities[:, 0] - probabilities[:, 2])
    targets = np.arange(3) == classes[:, None]
    brier = np.square(probabilities - targets).sum(axis=-1)
    bins = np.minimum((confidence * CALIBRATION_BINS).astype(np.int64), CALIBRATION_BINS - 1)
    calibration = np.stack((
        np.bincount(bins, minlength=CALIBRATION_BINS),
        np.bincount(bins, weights=confidence, minlength=CALIBRATION_BINS),
        np.bincount(bins, weights=correct, minlength=CALIBRATION_BINS),
    ), axis=1)
    return np.concatenate((
        [count, brier.sum(), -log_probs[rows, classes].sum(), correct.sum(),
         confidence.sum(), confident.sum(), (confident & ~correct).sum(), gap.sum(), np.abs(gap).sum()],
        probabilities.sum(axis=0),
        np.bincount(classes, minlength=3),
        calibration.ravel(),
    ))


def summarize_wdl(totals) -> dict:
    """Accept totals after merging ranks. ECE uses the confidence of the predicted class."""
    stats = dict(zip(WDL_TOTALS, totals, strict=True))
    count = int(stats["true_wdl_positions"])
    confident = int(stats["true_wdl_confident_count"])
    wrong = int(stats["true_wdl_confident_wrong_count"])
    bins = np.asarray(totals[len(_WDL_BASE_TOTALS):]).reshape(CALIBRATION_BINS, 3)
    ece = float(np.abs(bins[:, 1] - bins[:, 2]).sum()) / count if count else None
    report = dict(
        true_wdl_positions=count,
        true_wdl_brier=stats["true_wdl_brier_sum"] / count if count else None,
        true_wdl_nll=stats["true_wdl_nll_sum"] / count if count else None,
        true_wdl_accuracy=stats["true_wdl_correct_sum"] / count if count else None,
        true_wdl_mean_confidence=stats["true_wdl_confidence_sum"] / count if count else None,
        true_wdl_ece=ece,
        true_wdl_confident_count=confident,
        true_wdl_confident_wrong_count=wrong,
        true_wdl_confident_wrong_rate=wrong / confident if confident else None,
        shaped_true_value_mean_gap=stats["shaped_true_value_gap_sum"] / count if count else None,
        shaped_true_value_mean_abs_gap=stats["shaped_true_value_abs_gap_sum"] / count if count else None,
    )
    for label in ("win", "draw", "loss"):
        report[f"true_wdl_predicted_{label}_rate"] = stats[f"predicted_{label}_sum"] / count if count else None
        report[f"true_wdl_observed_{label}_rate"] = stats[f"observed_{label}_count"] / count if count else None
    return report
