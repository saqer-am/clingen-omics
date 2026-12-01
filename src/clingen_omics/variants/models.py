"""Calibrated HistGBDT + standardized MLP ensemble for missense pathogenicity."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class CalibratedVariantClassifier(BaseEstimator, ClassifierMixin):
    """Calibrated ensemble combining HistGradientBoosting and standardized MLP.

    Uses out-of-fold predictions (group-stratified when `groups` is supplied)
    to fit a post-hoc Platt (`sigmoid`) or `isotonic` probability calibrator,
    avoiding in-sample probability overconfidence.
    """

    def __init__(
        self,
        gbdt_weight: float = 0.6,
        calibration_method: str = "sigmoid",
        cv_folds: int = 5,
        random_state: int = 42,
    ) -> None:
        if not 0.0 <= gbdt_weight <= 1.0:
            raise ValueError(f"gbdt_weight must be in [0, 1], got {gbdt_weight}.")
        if calibration_method not in {"sigmoid", "isotonic"}:
            raise ValueError(
                f"calibration_method must be 'sigmoid' or 'isotonic', got {calibration_method!r}."
            )
        self.gbdt_weight = gbdt_weight
        self.calibration_method = calibration_method
        self.cv_folds = cv_folds
        self.random_state = random_state

    def _build_base_models(self) -> tuple[HistGradientBoostingClassifier, Pipeline]:
        gbdt = HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=5,
            learning_rate=0.06,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=self.random_state,
        )
        mlp = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        alpha=0.05,
                        max_iter=500,
                        early_stopping=True,
                        n_iter_no_change=15,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        return gbdt, mlp

    def _raw_ensemble_prob(
        self,
        gbdt: HistGradientBoostingClassifier,
        mlp: Pipeline,
        X: np.ndarray,
    ) -> np.ndarray:
        p_gbdt = gbdt.predict_proba(X)[:, 1]
        p_mlp = mlp.predict_proba(X)[:, 1]
        return self.gbdt_weight * p_gbdt + (1.0 - self.gbdt_weight) * p_mlp

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> "CalibratedVariantClassifier":
        """Fit base ensemble and out-of-fold probability calibrator."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1], dtype=int)

        if groups is not None:
            groups_arr = np.asarray(groups)
            n_unique = len(np.unique(groups_arr))
            n_splits = min(self.cv_folds, n_unique)
            if n_splits >= 2:
                splitter = StratifiedGroupKFold(
                    n_splits=n_splits, shuffle=True, random_state=self.random_state
                )
                split_iter = list(splitter.split(X_arr, y_arr, groups_arr))
            else:
                splitter = StratifiedKFold(
                    n_splits=min(self.cv_folds, len(y_arr)),
                    shuffle=True,
                    random_state=self.random_state,
                )
                split_iter = list(splitter.split(X_arr, y_arr))
        else:
            n_splits = min(self.cv_folds, int(np.min(np.bincount(y_arr))))
            splitter = StratifiedKFold(
                n_splits=max(2, n_splits), shuffle=True, random_state=self.random_state
            )
            split_iter = list(splitter.split(X_arr, y_arr))

        oof_raw = np.zeros(len(y_arr), dtype=np.float64)
        for tr_idx, cal_idx in split_iter:
            gbdt_fold, mlp_fold = self._build_base_models()
            gbdt_fold.fit(X_arr[tr_idx], y_arr[tr_idx])
            mlp_fold.fit(X_arr[tr_idx], y_arr[tr_idx])
            oof_raw[cal_idx] = self._raw_ensemble_prob(gbdt_fold, mlp_fold, X_arr[cal_idx])

        # Fit calibration layer on OOF logits / probabilities
        oof_clipped = np.clip(oof_raw, 1e-6, 1.0 - 1e-6)
        if self.calibration_method == "sigmoid":
            oof_logit = np.log(oof_clipped / (1.0 - oof_clipped)).reshape(-1, 1)
            self._calibrator = LogisticRegression(C=1e6, solver="lbfgs")
            self._calibrator.fit(oof_logit, y_arr)
        else:
            self._calibrator = IsotonicRegression(out_of_bounds="clip")
            self._calibrator.fit(oof_clipped, y_arr)

        # Fit final base models on full training split
        self.gbdt_, self.mlp_ = self._build_base_models()
        self.gbdt_.fit(X_arr, y_arr)
        self.mlp_.fit(X_arr, y_arr)
        return self

    def predict_raw_proba(self, X: np.ndarray) -> np.ndarray:
        """Return uncalibrated positive-class ensemble probabilities."""
        X_arr = np.asarray(X, dtype=np.float64)
        return self._raw_ensemble_prob(self.gbdt_, self.mlp_, X_arr)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return calibrated `(n_samples, 2)` class probabilities `[P(Benign), P(Pathogenic)]`."""
        p_raw = np.clip(self.predict_raw_proba(X), 1e-6, 1.0 - 1e-6)
        if self.calibration_method == "sigmoid":
            logits = np.log(p_raw / (1.0 - p_raw)).reshape(-1, 1)
            p_pos = self._calibrator.predict_proba(logits)[:, 1]
        else:
            p_pos = self._calibrator.predict(p_raw)
        p_pos = np.clip(p_pos, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p_pos, p_pos])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary labels at `threshold`."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
