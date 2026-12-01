"""Evaluation, probability calibration, and conformal triage metrics."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Area Under the ROC Curve."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_prob, dtype=np.float64)
    return float(roc_auc_score(y_t, y_p))


def auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Area Under the Precision-Recall Curve."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_prob, dtype=np.float64)
    return float(average_precision_score(y_t, y_p))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score loss for binary probabilities."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_prob, dtype=np.float64)
    return float(brier_score_loss(y_t, np.clip(y_p, 0.0, 1.0)))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_t)
    if n == 0:
        raise ValueError("Cannot compute ECE on empty arrays.")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(y_t[mask]))
        bin_conf = float(np.mean(y_p[mask]))
        ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def conformal_coverage_report(
    y_true: np.ndarray,
    prediction_sets: Iterable[frozenset[str] | set[str]],
) -> dict[str, float | int]:
    """Compute empirical conditional coverage and VUS abstention breakdown."""
    y_t = np.asarray(y_true, dtype=int)
    sets = [frozenset(s) for s in prediction_sets]
    if len(y_t) != len(sets):
        raise ValueError(
            f"Length mismatch between y_true ({len(y_t)}) and prediction_sets ({len(sets)})."
        )
    n = len(y_t)
    if n == 0:
        raise ValueError("Cannot summarize conformal coverage on empty predictions.")

    true_labels = ["Pathogenic" if val == 1 else "Benign" for val in y_t]
    covered = np.array([lbl in s for lbl, s in zip(true_labels, sets)], dtype=bool)

    path_mask = y_t == 1
    ben_mask = y_t == 0

    sizes = np.array([len(s) for s in sets], dtype=int)
    is_likely_path = np.array([s == frozenset({"Pathogenic"}) for s in sets], dtype=bool)
    is_likely_ben = np.array([s == frozenset({"Benign"}) for s in sets], dtype=bool)
    is_vus = sizes == 2
    is_empty = sizes == 0
    is_singleton = sizes == 1

    singleton_acc = (
        float(np.mean(covered[is_singleton])) if np.any(is_singleton) else 0.0
    )

    return {
        "n_samples": int(n),
        "overall_coverage": float(np.mean(covered)),
        "pathogenic_coverage": float(np.mean(covered[path_mask])) if np.any(path_mask) else 0.0,
        "benign_coverage": float(np.mean(covered[ben_mask])) if np.any(ben_mask) else 0.0,
        "likely_pathogenic_rate": float(np.mean(is_likely_path)),
        "likely_benign_rate": float(np.mean(is_likely_ben)),
        "vus_abstain_rate": float(np.mean(is_vus)),
        "empty_ood_rate": float(np.mean(is_empty)),
        "singleton_accuracy": singleton_acc,
    }
