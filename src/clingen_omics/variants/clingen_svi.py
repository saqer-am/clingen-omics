"""ClinGen SVI PP3/BP4 local Likelihood Ratio calibration (Pejaver et al., AJHG 2022).

Maps continuous variant pathogenicity probabilities or ESM-2 scores to local
Positive Likelihood Ratios (LR+) using Gaussian kernel density ratio estimation
with Laplace smoothing and monotonic enforcement, assigning ACMG/AMP computational
evidence codes:
  - PP3_Strong     (LR+ >= 18.70)
  - PP3_Moderate   (4.33 <= LR+ < 18.70)
  - PP3_Supporting (2.08 <= LR+ < 4.33)
  - Indeterminate  (0.48 < LR+ < 2.08)
  - BP4_Supporting (0.23 < LR+ <= 0.48)
  - BP4_Moderate   (0.053 < LR+ <= 0.23)
  - BP4_Strong     (LR+ <= 0.053)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

# Pejaver et al., AJHG (2022) ClinGen SVI computational PP3/BP4 LR+ thresholds
SVI_THRESHOLDS: dict[str, float] = {
    "PP3_Strong": 18.70,
    "PP3_Moderate": 4.33,
    "PP3_Supporting": 2.08,
    "BP4_Supporting": 0.48,
    "BP4_Moderate": 0.23,
    "BP4_Strong": 0.053,
}

SVI_EVIDENCE_ORDER: tuple[str, ...] = (
    "PP3_Strong",
    "PP3_Moderate",
    "PP3_Supporting",
    "Indeterminate",
    "BP4_Supporting",
    "BP4_Moderate",
    "BP4_Strong",
)

SVI_POINTS: dict[str, int] = {
    "PP3_Strong": 4,
    "PP3_Moderate": 2,
    "PP3_Supporting": 1,
    "Indeterminate": 0,
    "BP4_Supporting": -1,
    "BP4_Moderate": -2,
    "BP4_Strong": -4,
}


def assign_svi_code(lr_plus: float) -> str:
    """Map a local positive likelihood ratio (LR+) to its ClinGen SVI PP3/BP4 tier."""
    if lr_plus >= SVI_THRESHOLDS["PP3_Strong"]:
        return "PP3_Strong"
    if lr_plus >= SVI_THRESHOLDS["PP3_Moderate"]:
        return "PP3_Moderate"
    if lr_plus >= SVI_THRESHOLDS["PP3_Supporting"]:
        return "PP3_Supporting"
    if lr_plus <= SVI_THRESHOLDS["BP4_Strong"]:
        return "BP4_Strong"
    if lr_plus <= SVI_THRESHOLDS["BP4_Moderate"]:
        return "BP4_Moderate"
    if lr_plus <= SVI_THRESHOLDS["BP4_Supporting"]:
        return "BP4_Supporting"
    return "Indeterminate"


@dataclass
class SVIFitSummary:
    """Fitted score thresholds corresponding to ClinGen SVI LR+ cutoffs."""

    prior_pathogenic: float
    bandwidth: float
    score_thresholds: dict[str, float | None]


class ClinGenSVICalibrator:
    """Out-of-fold kernel-smoothed local LR+ calibrator for ClinGen SVI PP3/BP4."""

    def __init__(
        self,
        bandwidth: float | None = None,
        pseudocount: float = 0.002,
        n_grid: int = 400,
        logit_probabilities: bool = True,
    ) -> None:
        if pseudocount <= 0:
            raise ValueError("pseudocount must be positive.")
        if n_grid < 50:
            raise ValueError("n_grid must be >= 50.")
        self.bandwidth = bandwidth
        self.pseudocount = float(pseudocount)
        self.n_grid = int(n_grid)
        self.logit_probabilities = logit_probabilities
        self.grid_x_: np.ndarray | None = None
        self.grid_lr_: np.ndarray | None = None
        self.prior_pathogenic_: float = 0.5
        self.bandwidth_used_: float = 0.45
        self._using_logit_: bool = False

    def _transform_scores(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        if self._using_logit_:
            clipped = np.clip(s, 1e-5, 1.0 - 1e-5)
            return np.log(clipped / (1.0 - clipped))
        return s

    @staticmethod
    def _kde_density(x_eval: np.ndarray, x_samples: np.ndarray, bw: float) -> np.ndarray:
        diffs = (x_eval[:, None] - x_samples[None, :]) / bw
        kern = np.exp(-0.5 * diffs * diffs) / (np.sqrt(2.0 * np.pi) * bw)
        return np.mean(kern, axis=1)

    def fit(self, scores_cal: np.ndarray, y_cal: np.ndarray) -> "ClinGenSVICalibrator":
        """Fit monotonic local LR+(score) curve on held-out calibration scores."""
        s_raw = np.asarray(scores_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=int)
        if len(s_raw) != len(y):
            raise ValueError("scores_cal and y_cal must have matching lengths.")

        self._using_logit_ = bool(
            self.logit_probabilities and np.min(s_raw) >= 0.0 and np.max(s_raw) <= 1.0
        )
        s = self._transform_scores(s_raw)

        s_pos = s[y == 1]
        s_neg = s[y == 0]
        if len(s_pos) < 5 or len(s_neg) < 5:
            raise ValueError("Calibration set requires at least 5 Pathogenic and 5 Benign samples.")

        self.prior_pathogenic_ = float(np.mean(y))
        std_s = float(np.std(s))
        if self.bandwidth is not None:
            bw = float(self.bandwidth)
        else:
            bw = 1.06 * std_s * (len(s) ** (-0.2))
            bw = float(np.clip(bw, 0.05 if not self._using_logit_ else 0.35, max(0.15, 0.40 * std_s)))
        self.bandwidth_used_ = bw

        lo = float(np.min(s)) - 0.5 * bw
        hi = float(np.max(s)) + 0.5 * bw
        grid = np.linspace(lo, hi, self.n_grid)

        d_pos = self._kde_density(grid, s_pos, bw) + self.pseudocount
        d_neg = self._kde_density(grid, s_neg, bw) + self.pseudocount
        raw_lr = d_pos / d_neg

        iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
        mono_log_lr = iso.fit_transform(grid, np.log(raw_lr))
        mono_lr = np.clip(np.exp(mono_log_lr), 1e-3, 1e3)

        self.grid_x_ = grid
        self.grid_lr_ = mono_lr
        return self

    def predict_lr_plus(self, scores: np.ndarray) -> np.ndarray:
        """Evaluate local positive likelihood ratio LR+ for each score."""
        if self.grid_x_ is None or self.grid_lr_ is None:
            raise RuntimeError("ClinGenSVICalibrator must be fitted before predict_lr_plus().")
        s = self._transform_scores(scores)
        return np.interp(s, self.grid_x_, self.grid_lr_)

    def predict_evidence(self, scores: np.ndarray) -> pd.DataFrame:
        """Return DataFrame with `lr_plus`, `svi_code`, and `acmg_points`."""
        lrs = self.predict_lr_plus(scores)
        codes = [assign_svi_code(float(lr)) for lr in lrs]
        points = [SVI_POINTS[c] for c in codes]
        return pd.DataFrame(
            {
                "lr_plus": np.round(lrs, 4),
                "svi_code": codes,
                "acmg_points": points,
            }
        )

    def summarize_thresholds(self) -> SVIFitSummary:
        """Extract minimum/maximum score thresholds achieving each SVI evidence tier."""
        if self.grid_x_ is None or self.grid_lr_ is None:
            raise RuntimeError("ClinGenSVICalibrator must be fitted before summarize_thresholds().")

        gx, glr = self.grid_x_, self.grid_lr_
        cuts: dict[str, float | None] = {}
        for tier in ("PP3_Strong", "PP3_Moderate", "PP3_Supporting"):
            thr = SVI_THRESHOLDS[tier]
            idx = np.where(glr >= thr)[0]
            cuts[tier] = round(float(gx[idx[0]]), 4) if len(idx) else None
        for tier in ("BP4_Supporting", "BP4_Moderate", "BP4_Strong"):
            thr = SVI_THRESHOLDS[tier]
            idx = np.where(glr <= thr)[0]
            cuts[tier] = round(float(gx[idx[-1]]), 4) if len(idx) else None

        return SVIFitSummary(
            prior_pathogenic=round(self.prior_pathogenic_, 4),
            bandwidth=round(self.bandwidth_used_, 4),
            score_thresholds=cuts,
        )


def svi_tier_breakdown(
    y_true: np.ndarray,
    lr_plus: np.ndarray,
    conformal_sets: Iterable[frozenset[str] | set[str]] | None = None,
) -> dict[str, object]:
    """Compute per-tier ClinGen SVI counts, empirical PPV/NPV, and conformal overlap."""
    y = np.asarray(y_true, dtype=int)
    lrs = np.asarray(lr_plus, dtype=np.float64)
    codes = np.array([assign_svi_code(float(v)) for v in lrs], dtype=object)
    sets = [frozenset(s) for s in conformal_sets] if conformal_sets is not None else None

    tiers: dict[str, dict[str, float | int]] = {}
    n_total = len(y)
    for code in SVI_EVIDENCE_ORDER:
        mask = codes == code
        cnt = int(np.sum(mask))
        if cnt == 0:
            tiers[code] = {
                "count": 0,
                "fraction": 0.0,
                "empirical_pathogenic_rate": 0.0,
                "mean_lr_plus": 0.0,
            }
            continue
        entry: dict[str, float | int] = {
            "count": cnt,
            "fraction": round(cnt / max(n_total, 1), 4),
            "empirical_pathogenic_rate": round(float(np.mean(y[mask])), 4),
            "mean_lr_plus": round(float(np.mean(lrs[mask])), 3),
        }
        if sets is not None:
            sub_sets = [sets[i] for i in np.where(mask)[0]]
            entry["vus_rate_in_tier"] = round(
                float(np.mean([len(s) == 2 for s in sub_sets])), 4
            )
        tiers[code] = entry

    pp3_any = int(np.sum(np.isin(codes, ["PP3_Strong", "PP3_Moderate", "PP3_Supporting"])))
    bp4_any = int(np.sum(np.isin(codes, ["BP4_Strong", "BP4_Moderate", "BP4_Supporting"])))
    indet = int(np.sum(codes == "Indeterminate"))

    return {
        "n_variants": n_total,
        "pp3_assigned_rate": round(pp3_any / max(n_total, 1), 4),
        "bp4_assigned_rate": round(bp4_any / max(n_total, 1), 4),
        "indeterminate_rate": round(indet / max(n_total, 1), 4),
        "tiers": tiers,
    }
