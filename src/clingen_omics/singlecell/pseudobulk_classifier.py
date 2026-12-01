"""Cell-type-stratified donor pseudobulk disease classifier and fold-isolated evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from clingen_omics.metrics import auroc, auprc, brier_score, expected_calibration_error
from clingen_omics.singlecell.cohort import CELL_TYPES, PBMCCohort
from clingen_omics.singlecell.qc_and_hvg import (
    filter_qc_cells,
    normalize_log_cp10k,
    select_hvgs_train_only,
)
from clingen_omics.splits.donor_disjoint import (
    DonorStratifiedGroupSplitter,
    assert_zero_donor_leakage,
)


def build_pseudobulk_matrix(
    counts: np.ndarray,
    obs: pd.DataFrame,
    gene_names: np.ndarray | list[str],
    hvg_indices: np.ndarray,
    cell_types: tuple[str, ...] = CELL_TYPES,
    donor_col: str = "donor_id",
    cell_type_col: str = "cell_type",
    label_col: str = "disease_status",
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Aggregate raw cell counts into log(CP10K) `(donor_id, cell_type)` pseudobulk vectors.

    For each donor, sums counts per cell type over `hvg_indices`, normalizes each
    `(donor, cell_type)` pseudobulk profile to log1p(CP10K), and concatenates
    across `cell_types` into a fixed-width donor representation.
    """
    genes = np.asarray(gene_names, dtype=str)
    hvg_genes = [str(genes[i]) for i in hvg_indices]
    n_hvg = len(hvg_indices)
    n_ct = len(cell_types)

    donor_ids = sorted(obs[donor_col].astype(str).unique().tolist())
    n_donors = len(donor_ids)
    X_pb = np.full((n_donors, n_ct * n_hvg), np.nan, dtype=np.float64)
    donor_meta_rows: list[dict[str, object]] = []

    counts_hvg = np.asarray(counts[:, hvg_indices], dtype=np.float64)
    obs_donors = obs[donor_col].astype(str).to_numpy()
    obs_cts = obs[cell_type_col].astype(str).to_numpy()

    for d_idx, d_id in enumerate(donor_ids):
        d_mask = obs_donors == d_id
        d_obs = obs.loc[d_mask]
        label = int(d_obs[label_col].iloc[0]) if label_col in d_obs.columns else -1
        donor_meta_rows.append(
            {
                donor_col: d_id,
                label_col: label,
                "n_cells_qc": int(np.sum(d_mask)),
            }
        )
        for ct_idx, ct in enumerate(cell_types):
            ct_mask = d_mask & (obs_cts == ct)
            if not np.any(ct_mask):
                continue
            summed = np.sum(counts_hvg[ct_mask], axis=0)
            tot = float(np.sum(summed))
            if tot > 0:
                norm_vec = np.log1p(summed * (1e4 / tot))
            else:
                norm_vec = np.zeros(n_hvg, dtype=np.float64)
            start = ct_idx * n_hvg
            X_pb[d_idx, start : start + n_hvg] = norm_vec

    # Impute any missing (donor, cell_type) cells using column median
    if np.isnan(X_pb).any():
        col_medians = np.nanmedian(X_pb, axis=0)
        col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)
        nan_r, nan_c = np.where(np.isnan(X_pb))
        X_pb[nan_r, nan_c] = col_medians[nan_c]

    feature_names = [f"{ct}::{g}" for ct in cell_types for g in hvg_genes]
    donor_df = pd.DataFrame(donor_meta_rows)
    return X_pb, donor_df, feature_names


class PseudobulkDiseaseClassifier:
    """Regularized L1/L2 Logistic + shallow HistGBDT ensemble for donor disease state."""

    def __init__(
        self,
        l2_weight: float = 0.25,
        l1_weight: float = 0.55,
        gbdt_weight: float = 0.20,
        random_state: int = 42,
    ) -> None:
        total_w = l2_weight + l1_weight + gbdt_weight
        if total_w <= 0:
            raise ValueError("Ensemble weights must sum to a positive value.")
        self.l2_weight = l2_weight / total_w
        self.l1_weight = l1_weight / total_w
        self.gbdt_weight = gbdt_weight / total_w
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PseudobulkDiseaseClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1], dtype=int)

        self.l2_model_ = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.25, max_iter=1000, random_state=self.random_state)),
            ]
        )
        self.l1_model_ = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        penalty="l1",
                        solver="liblinear",
                        C=1.2,
                        max_iter=1000,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        self.gbdt_model_ = HistGradientBoostingClassifier(
            max_iter=60,
            max_depth=3,
            learning_rate=0.06,
            min_samples_leaf=3,
            l2_regularization=1.5,
            random_state=self.random_state,
        )

        self.l2_model_.fit(X_arr, y_arr)
        self.l1_model_.fit(X_arr, y_arr)
        self.gbdt_model_.fit(X_arr, y_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        p_l2 = self.l2_model_.predict_proba(X_arr)[:, 1]
        p_l1 = self.l1_model_.predict_proba(X_arr)[:, 1]
        p_gbdt = self.gbdt_model_.predict_proba(X_arr)[:, 1]
        p_pos = np.clip(
            self.l2_weight * p_l2 + self.l1_weight * p_l1 + self.gbdt_weight * p_gbdt,
            1e-6,
            1.0 - 1e-6,
        )
        return np.column_stack([1.0 - p_pos, p_pos])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def feature_weights(self) -> np.ndarray:
        """Combined standardized linear importance across L2 and L1 logistic heads."""
        w_l2 = np.abs(self.l2_model_.named_steps["clf"].coef_[0])
        w_l1 = np.abs(self.l1_model_.named_steps["clf"].coef_[0])
        return 0.5 * w_l2 + 0.5 * w_l1


@dataclass
class PseudobulkCVResult:
    """Outputs from strict donor-disjoint pseudobulk cross-validation."""

    metrics: dict[str, float | int]
    donor_predictions: pd.DataFrame
    top_markers: pd.DataFrame
    fold_hvg_sets: list[list[str]]


def evaluate_donor_disjoint_pseudobulk(
    cohort: PBMCCohort,
    n_splits: int = 4,
    n_top_genes: int = 150,
    random_state: int = 42,
) -> PseudobulkCVResult:
    """Run strict donor-disjoint CV with fold-isolated QC normalization & HVG selection."""
    counts_qc, obs_qc, qc_summary = filter_qc_cells(
        cohort.counts, cohort.obs, cohort.gene_names
    )
    splitter = DonorStratifiedGroupSplitter(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )

    oof_rows: list[pd.DataFrame] = []
    marker_scores: dict[str, float] = {}
    gene_scores: dict[str, float] = {}
    fold_hvg_sets: list[list[str]] = []

    for fold_idx, (tr_cell_idx, te_cell_idx) in enumerate(
        splitter.iter_splits(obs_qc, donor_col="donor_id", label_col="disease_status")
    ):
        obs_tr = obs_qc.iloc[tr_cell_idx].reset_index(drop=True)
        obs_te = obs_qc.iloc[te_cell_idx].reset_index(drop=True)
        assert_zero_donor_leakage(obs_tr, obs_te, donor_col="donor_id")

        counts_tr = counts_qc[tr_cell_idx]
        counts_te = counts_qc[te_cell_idx]

        # Strictly fold-isolated log(CP10K) normalization and HVG selection on training donors ONLY
        norm_tr = normalize_log_cp10k(counts_tr)
        hvg_idx, hvg_names, _ = select_hvgs_train_only(
            norm_tr, cohort.gene_names, n_top_genes=n_top_genes
        )
        fold_hvg_sets.append(hvg_names)

        X_tr, df_tr, feat_names = build_pseudobulk_matrix(
            counts_tr, obs_tr, cohort.gene_names, hvg_idx
        )
        X_te, df_te, _ = build_pseudobulk_matrix(
            counts_te, obs_te, cohort.gene_names, hvg_idx
        )

        y_tr = df_tr["disease_status"].to_numpy(dtype=int)
        clf = PseudobulkDiseaseClassifier(random_state=random_state + fold_idx).fit(X_tr, y_tr)
        probs_te = clf.predict_proba(X_te)[:, 1]

        pred_df = df_te.copy()
        pred_df["prob_disease"] = probs_te
        pred_df["pred_label"] = (probs_te >= 0.5).astype(int)
        pred_df["fold"] = fold_idx
        oof_rows.append(pred_df)

        weights = clf.feature_weights()
        for fname, w in zip(feat_names, weights):
            marker_scores[fname] = marker_scores.get(fname, 0.0) + float(w) / n_splits
            _, gene = fname.split("::", 1)
            gene_scores[gene] = gene_scores.get(gene, 0.0) + float(w) / n_splits

    donor_preds = pd.concat(oof_rows, ignore_index=True)
    y_all = donor_preds["disease_status"].to_numpy(dtype=int)
    p_all = donor_preds["prob_disease"].to_numpy(dtype=np.float64)

    metrics: dict[str, float | int] = {
        "n_donors": int(len(donor_preds)),
        "n_cells_raw": qc_summary["n_cells_raw"],
        "n_cells_qc": qc_summary["n_cells_kept"],
        "auroc": auroc(y_all, p_all),
        "auprc": auprc(y_all, p_all),
        "accuracy": float(np.mean((p_all >= 0.5).astype(int) == y_all)),
        "brier": brier_score(y_all, p_all),
        "ece": expected_calibration_error(y_all, p_all, n_bins=6),
    }

    top_markers = (
        pd.DataFrame(
            [
                {"gene": g, "importance": score}
                for g, score in gene_scores.items()
            ]
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    top_markers["top_celltype_context"] = top_markers["gene"].map(
        lambda g: max(
            ((k.split("::", 1)[0], v) for k, v in marker_scores.items() if k.endswith(f"::{g}")),
            key=lambda item: item[1],
        )[0]
    )

    return PseudobulkCVResult(
        metrics=metrics,
        donor_predictions=donor_preds,
        top_markers=top_markers,
        fold_hvg_sets=fold_hvg_sets,
    )


def evaluate_naive_cell_split_leaky(
    cohort: PBMCCohort,
    n_splits: int = 4,
    n_top_genes: int = 150,
    random_state: int = 42,
) -> dict[str, float | int]:
    """ANTI-PATTERN BENCHMARK: Cell-level StratifiedKFold + global leaky HVG selection."""
    from clingen_omics.singlecell.qc_and_hvg import select_hvgs_global_leaky

    counts_qc, obs_qc, qc_summary = filter_qc_cells(
        cohort.counts, cohort.obs, cohort.gene_names
    )
    norm_all = normalize_log_cp10k(counts_qc)
    hvg_idx, _, _ = select_hvgs_global_leaky(
        norm_all, cohort.gene_names, n_top_genes=n_top_genes
    )
    X_all = norm_all[:, hvg_idx]
    y_all = obs_qc["disease_status"].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(y_all), dtype=np.float64)
    for fold_idx, (tr, te) in enumerate(skf.split(X_all, y_all)):
        clf = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=1.0, max_iter=500, random_state=random_state + fold_idx)),
            ]
        )
        clf.fit(X_all[tr], y_all[tr])
        oof_probs[te] = clf.predict_proba(X_all[te])[:, 1]

    # Also aggregate predicted cell probabilities to donor level for apples-to-apples comparison
    temp_df = obs_qc[["donor_id", "disease_status"]].copy()
    temp_df["prob_disease"] = oof_probs
    donor_agg = temp_df.groupby("donor_id", as_index=False).mean(numeric_only=True)

    return {
        "n_cells_qc": qc_summary["n_cells_kept"],
        "cell_level_auroc": auroc(y_all, oof_probs),
        "cell_level_accuracy": float(np.mean((oof_probs >= 0.5).astype(int) == y_all)),
        "cell_level_ece": expected_calibration_error(y_all, oof_probs, n_bins=10),
        "donor_agg_auroc": auroc(
            donor_agg["disease_status"].to_numpy(dtype=int),
            donor_agg["prob_disease"].to_numpy(dtype=np.float64),
        ),
    }


def evaluate_donor_disjoint_cell_level(
    cohort: PBMCCohort,
    n_splits: int = 4,
    n_top_genes: int = 150,
    random_state: int = 42,
) -> dict[str, float | int]:
    """Cell-level logistic classifier evaluated under strict donor-disjoint CV."""
    counts_qc, obs_qc, qc_summary = filter_qc_cells(
        cohort.counts, cohort.obs, cohort.gene_names
    )
    splitter = DonorStratifiedGroupSplitter(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    y_all = obs_qc["disease_status"].to_numpy(dtype=int)
    oof_probs = np.zeros(len(y_all), dtype=np.float64)

    for fold_idx, (tr_idx, te_idx) in enumerate(
        splitter.iter_splits(obs_qc, donor_col="donor_id", label_col="disease_status")
    ):
        norm_tr = normalize_log_cp10k(counts_qc[tr_idx])
        norm_te = normalize_log_cp10k(counts_qc[te_idx])
        hvg_idx, _, _ = select_hvgs_train_only(
            norm_tr, cohort.gene_names, n_top_genes=n_top_genes
        )
        clf = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=0.25, max_iter=500, random_state=random_state + fold_idx)),
            ]
        )
        clf.fit(norm_tr[:, hvg_idx], y_all[tr_idx])
        oof_probs[te_idx] = clf.predict_proba(norm_te[:, hvg_idx])[:, 1]

    temp_df = obs_qc[["donor_id", "disease_status"]].copy()
    temp_df["prob_disease"] = oof_probs
    donor_agg = temp_df.groupby("donor_id", as_index=False).mean(numeric_only=True)

    return {
        "n_cells_qc": qc_summary["n_cells_kept"],
        "cell_level_auroc": auroc(y_all, oof_probs),
        "cell_level_accuracy": float(np.mean((oof_probs >= 0.5).astype(int) == y_all)),
        "cell_level_ece": expected_calibration_error(y_all, oof_probs, n_bins=10),
        "donor_agg_auroc": auroc(
            donor_agg["disease_status"].to_numpy(dtype=int),
            donor_agg["prob_disease"].to_numpy(dtype=np.float64),
        ),
    }
