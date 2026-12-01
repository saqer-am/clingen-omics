"""Class-conditional Mondrian split conformal predictor for ACMG VUS triage."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from clingen_omics.metrics import conformal_coverage_report

PATHOGENIC_LABEL = "Pathogenic"
BENIGN_LABEL = "Benign"


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute finite-sample conformal quantile ceil((n + 1) * (1 - alpha)) / n."""
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration set for class cannot be empty.")
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    rank = max(1, rank)
    sorted_scores = np.sort(scores)
    return float(sorted_scores[rank - 1])


def map_conformal_set_to_acmg(pred_set: frozenset[str]) -> str:
    """Map a Mondrian conformal label set to its ACMG-aligned clinical triage tier."""
    if pred_set == frozenset({PATHOGENIC_LABEL}):
        return "Likely Pathogenic"
    if pred_set == frozenset({BENIGN_LABEL}):
        return "Likely Benign"
    if pred_set == frozenset({PATHOGENIC_LABEL, BENIGN_LABEL}):
        return "Abstain / VUS Review"
    return "Empty / Out-of-Distribution Flag"


class MondrianConformalVUS:
    """Class-conditional Mondrian split conformal predictor for variant triage.

    Calibrates separate finite-sample nonconformity quantiles for Pathogenic
    (`alpha_path`, default `0.05` -> >=95% target Pathogenic sensitivity) and Benign
    (`alpha_benign`, default `0.08` -> >=92% target Benign specificity).
    """

    def __init__(
        self,
        alpha_path: float = 0.05,
        alpha_benign: float = 0.08,
    ) -> None:
        if not (0.0 < alpha_path < 1.0) or not (0.0 < alpha_benign < 1.0):
            raise ValueError("alpha_path and alpha_benign must lie strictly in (0, 1).")
        self.alpha_path = float(alpha_path)
        self.alpha_benign = float(alpha_benign)
        self.q_path_: float | None = None
        self.q_benign_: float | None = None
        self.n_cal_path_: int = 0
        self.n_cal_benign_: int = 0

    @staticmethod
    def _extract_pos_probs(probs: np.ndarray) -> np.ndarray:
        arr = np.asarray(probs, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 2:
            return np.clip(arr[:, 1], 0.0, 1.0)
        if arr.ndim == 1:
            return np.clip(arr, 0.0, 1.0)
        raise ValueError(f"Expected 1D probabilities or (n, 2) probability matrix, got shape {arr.shape}.")

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "MondrianConformalVUS":
        """Calibrate class-conditional Mondrian quantiles on held-out calibration data."""
        p_pos = self._extract_pos_probs(probs_cal)
        y_arr = np.asarray(y_cal, dtype=int)
        if len(p_pos) != len(y_arr):
            raise ValueError("probs_cal and y_cal must have matching lengths.")

        path_scores = 1.0 - p_pos[y_arr == 1]
        ben_scores = p_pos[y_arr == 0]
        if len(path_scores) == 0 or len(ben_scores) == 0:
            raise ValueError("Calibration data must contain both Pathogenic (1) and Benign (0) samples.")

        self.n_cal_path_ = int(len(path_scores))
        self.n_cal_benign_ = int(len(ben_scores))
        self.q_path_ = _finite_sample_quantile(path_scores, self.alpha_path)
        self.q_benign_ = _finite_sample_quantile(ben_scores, self.alpha_benign)
        return self

    def predict_sets(self, probs_test: np.ndarray) -> list[frozenset[str]]:
        """Emit finite-sample Mondrian prediction sets for test probabilities."""
        if self.q_path_ is None or self.q_benign_ is None:
            raise RuntimeError("MondrianConformalVUS must be fitted before calling predict_sets().")

        p_pos = self._extract_pos_probs(probs_test)
        sets: list[frozenset[str]] = []
        for p in p_pos:
            s_path = 1.0 - float(p)
            s_ben = float(p)
            labels: list[str] = []
            if s_path <= self.q_path_:
                labels.append(PATHOGENIC_LABEL)
            if s_ben <= self.q_benign_:
                labels.append(BENIGN_LABEL)
            sets.append(frozenset(labels))
        return sets

    def predict_triage(self, probs_test: np.ndarray) -> pd.DataFrame:
        """Return a structured DataFrame of probabilities, conformal sets, and ACMG triage tiers."""
        p_pos = self._extract_pos_probs(probs_test)
        sets = self.predict_sets(p_pos)
        rows = [
            {
                "prob_pathogenic": float(p),
                "conformal_set": "{" + ", ".join(sorted(s)) + "}",
                "triage_tier": map_conformal_set_to_acmg(s),
                "set_size": len(s),
            }
            for p, s in zip(p_pos, sets)
        ]
        return pd.DataFrame(rows)

    def evaluate(self, probs_test: np.ndarray, y_test: np.ndarray) -> dict[str, float | int]:
        """Evaluate empirical class-conditional coverage and triage tier rates."""
        sets = self.predict_sets(probs_test)
        report = conformal_coverage_report(y_test, sets)
        report["q_path"] = float(self.q_path_ if self.q_path_ is not None else np.nan)
        report["q_benign"] = float(self.q_benign_ if self.q_benign_ is not None else np.nan)
        report["alpha_path"] = self.alpha_path
        report["alpha_benign"] = self.alpha_benign
        return report
