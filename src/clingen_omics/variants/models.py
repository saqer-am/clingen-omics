"""Calibrated HistGBDT + standardized MLP + L2-Logistic ensemble for missense pathogenicity."""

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
    """Calibrated ensemble combining HistGradientBoosting, standardized MLP, and L2-Logistic.

    Uses out-of-fold predictions (group-stratified when `groups` is supplied)
    to fit a post-hoc Platt (`sigmoid`) or `isotonic` probability calibrator,
    avoiding in-sample probability overconfidence.
    """

    def __init__(
        self,
        gbdt_weight: float = 0.35,
        mlp_weight: float = 0.25,
        lr_weight: float = 0.40,
        calibration_method: str = "sigmoid",
        cv_folds: int = 5,
        random_state: int = 42,
    ) -> None:
        if not 0.0 <= gbdt_weight <= 1.0:
            raise ValueError(f"gbdt_weight must be in [0, 1], got {gbdt_weight}.")
        if not 0.0 <= mlp_weight <= 1.0 or not 0.0 <= lr_weight <= 1.0:
            raise ValueError("mlp_weight and lr_weight must be in [0, 1].")
        if calibration_method not in {"sigmoid", "isotonic"}:
            raise ValueError(
                f"calibration_method must be 'sigmoid' or 'isotonic', got {calibration_method!r}."
            )
        self.gbdt_weight = gbdt_weight
        self.mlp_weight = mlp_weight
        self.lr_weight = lr_weight
        self.calibration_method = calibration_method
        self.cv_folds = cv_folds
        self.random_state = random_state

    def _normalized_weights(self) -> tuple[float, float, float]:
        tot = self.gbdt_weight + self.mlp_weight + self.lr_weight
        if tot <= 0:
            return 0.4, 0.3, 0.3
        return self.gbdt_weight / tot, self.mlp_weight / tot, self.lr_weight / tot

    def _build_base_models(
        self,
    ) -> tuple[HistGradientBoostingClassifier, Pipeline, Pipeline]:
        gbdt = HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=28,
            l2_regularization=4.5,
            random_state=self.random_state,
        )
        mlp = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(32, 16),
                        alpha=0.5,
                        max_iter=500,
                        early_stopping=True,
                        n_iter_no_change=15,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        lr = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=0.2, max_iter=500, random_state=self.random_state)),
            ]
        )
        return gbdt, mlp, lr

    def _raw_ensemble_prob(
        self,
        gbdt: HistGradientBoostingClassifier,
        mlp: Pipeline,
        lr: Pipeline,
        X: np.ndarray,
    ) -> np.ndarray:
        wg, wm, wl = self._normalized_weights()
        p_gbdt = gbdt.predict_proba(X)[:, 1]
        p_mlp = mlp.predict_proba(X)[:, 1]
        p_lr = lr.predict_proba(X)[:, 1]
        return wg * p_gbdt + wm * p_mlp + wl * p_lr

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
            gbdt_fold, mlp_fold, lr_fold = self._build_base_models()
            gbdt_fold.fit(X_arr[tr_idx], y_arr[tr_idx])
            mlp_fold.fit(X_arr[tr_idx], y_arr[tr_idx])
            lr_fold.fit(X_arr[tr_idx], y_arr[tr_idx])
            oof_raw[cal_idx] = self._raw_ensemble_prob(
                gbdt_fold, mlp_fold, lr_fold, X_arr[cal_idx]
            )

        oof_clipped = np.clip(oof_raw, 1e-6, 1.0 - 1e-6)
        if self.calibration_method == "sigmoid":
            oof_logit = np.log(oof_clipped / (1.0 - oof_clipped)).reshape(-1, 1)
            self._calibrator = LogisticRegression(C=1e6, solver="lbfgs")
            self._calibrator.fit(oof_logit, y_arr)
            self.oof_probs_ = np.clip(
                self._calibrator.predict_proba(oof_logit)[:, 1], 1e-6, 1.0 - 1e-6
            )
        else:
            self._calibrator = IsotonicRegression(out_of_bounds="clip")
            self._calibrator.fit(oof_clipped, y_arr)
            self.oof_probs_ = np.clip(
                self._calibrator.predict(oof_clipped), 1e-6, 1.0 - 1e-6
            )

        self.gbdt_, self.mlp_, self.lr_ = self._build_base_models()
        self.gbdt_.fit(X_arr, y_arr)
        self.mlp_.fit(X_arr, y_arr)
        self.lr_.fit(X_arr, y_arr)
        return self

    def predict_raw_proba(self, X: np.ndarray) -> np.ndarray:
        """Return uncalibrated positive-class ensemble probabilities."""
        X_arr = np.asarray(X, dtype=np.float64)
        return self._raw_ensemble_prob(self.gbdt_, self.mlp_, self.lr_, X_arr)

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
