"""Cell-type-stratified donor pseudobulk classifier, BH-adjusted Volcano DE, and leakage evaluation."""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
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


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    sorted_p = p[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q = sorted_p * n / ranks
    # Enforce monotonicity from largest p down to smallest
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def compute_volcano_de(
    cohort: PBMCCohort,
    cell_type: str | None = None,
) -> pd.DataFrame:
    """Compute BH-adjusted differential expression (`stim` vs `ctrl`) across real QC cells."""
    counts_qc, obs_qc, _ = filter_qc_cells(cohort.counts, cohort.obs, cohort.gene_names)
    if cell_type is not None:
        mask = obs_qc["cell_type"].astype(str).to_numpy() == cell_type
        counts_qc = counts_qc[mask]
        obs_qc = obs_qc.loc[mask].reset_index(drop=True)

    lib_sizes = np.sum(counts_qc.astype(np.float64), axis=1, keepdims=True)
    cp10k = counts_qc.astype(np.float64) * np.where(
        lib_sizes > 0, 1e4 / np.maximum(lib_sizes, 1.0), 0.0
    )
    log_expr = np.log1p(cp10k)

    stim_mask = obs_qc["disease_status"].to_numpy(dtype=int) == 1
    ctrl_mask = ~stim_mask

    mean_stim_cp = np.mean(cp10k[stim_mask], axis=0)
    mean_ctrl_cp = np.mean(cp10k[ctrl_mask], axis=0)
    log2_fc = np.log2((mean_stim_cp + 1.0) / (mean_ctrl_cp + 1.0))

    _, p_vals = stats.ttest_ind(
        log_expr[stim_mask],
        log_expr[ctrl_mask],
        axis=0,
        equal_var=False,
        nan_policy="omit",
    )
    p_vals = np.where(np.isnan(p_vals), 1.0, np.clip(p_vals, 1e-300, 1.0))
    fdr = _benjamini_hochberg(p_vals)
    neg_log10_fdr = -np.log10(np.maximum(fdr, 1e-300))

    df = pd.DataFrame(
        {
            "gene": cohort.gene_names.astype(str),
            "log2_fc": np.round(log2_fc, 4),
            "p_value": p_vals,
            "fdr": fdr,
            "neg_log10_fdr": np.round(neg_log10_fdr, 3),
            "mean_ctrl_cp10k": np.round(mean_ctrl_cp, 3),
            "mean_stim_cp10k": np.round(mean_stim_cp, 3),
        }
    )
    return df.sort_values(
        ["neg_log10_fdr", "log2_fc"], ascending=[False, False]
    ).reset_index(drop=True)


def build_pseudobulk_matrix(
    counts: np.ndarray,
    obs: pd.DataFrame,
    gene_names: np.ndarray | list[str],
    hvg_indices: np.ndarray,
    cell_types: tuple[str, ...] = CELL_TYPES,
    donor_col: str = "donor_id",
    sample_col: str = "sample_id",
    cell_type_col: str = "cell_type",
    label_col: str = "disease_status",
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Aggregate raw cell counts into log(CP10K) `(sample_id, cell_type)` pseudobulk vectors.

    When paired conditions per donor exist (e.g. GSE96583 `ctrl` vs `stim`),
    `sample_id` identifies each `(donor, condition)` unit while `donor_id` tracks
    the human subject for strict donor-disjoint CV grouping.
    """
    genes = np.asarray(gene_names, dtype=str)
    hvg_genes = [str(genes[i]) for i in hvg_indices]
    n_hvg = len(hvg_indices)
    n_ct = len(cell_types)

    group_col = sample_col if sample_col in obs.columns else donor_col
    sample_ids = sorted(obs[group_col].astype(str).unique().tolist())
    n_samples = len(sample_ids)
    X_pb = np.full((n_samples, n_ct * n_hvg), np.nan, dtype=np.float64)
    meta_rows: list[dict[str, object]] = []

    counts_hvg = np.asarray(counts[:, hvg_indices], dtype=np.float64)
    obs_samples = obs[group_col].astype(str).to_numpy()
    obs_cts = obs[cell_type_col].astype(str).to_numpy()

    for s_idx, s_id in enumerate(sample_ids):
        s_mask = obs_samples == s_id
        s_obs = obs.loc[s_mask]
        d_id = str(s_obs[donor_col].iloc[0]) if donor_col in s_obs.columns else s_id
        label = int(s_obs[label_col].iloc[0]) if label_col in s_obs.columns else -1
        meta_rows.append(
            {
                group_col: s_id,
                donor_col: d_id,
                label_col: label,
                "n_cells_qc": int(np.sum(s_mask)),
            }
        )
        for ct_idx, ct in enumerate(cell_types):
            ct_mask = s_mask & (obs_cts == ct)
            if not np.any(ct_mask):
                continue
            summed = np.sum(counts_hvg[ct_mask], axis=0)
            tot = float(np.sum(summed))
            if tot > 0:
                norm_vec = np.log1p(summed * (1e4 / tot))
            else:
                norm_vec = np.zeros(n_hvg, dtype=np.float64)
            start = ct_idx * n_hvg
            X_pb[s_idx, start : start + n_hvg] = norm_vec

    if np.isnan(X_pb).any():
        col_medians = np.nanmedian(X_pb, axis=0)
        col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)
        nan_r, nan_c = np.where(np.isnan(X_pb))
        X_pb[nan_r, nan_c] = col_medians[nan_c]

    feature_names = [f"{ct}::{g}" for ct in cell_types for g in hvg_genes]
    sample_df = pd.DataFrame(meta_rows)
    return X_pb, sample_df, feature_names


def _build_l1_logistic_regression(
    C: float = 1.2, max_iter: int = 1000, random_state: int = 42
) -> LogisticRegression:
    """Select the L1 parameter supported by the installed scikit-learn."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    # Older releases also expose l1_ratio, but only for elastic net.
    penalty = params.get("penalty")
    if penalty is None or ("l1_ratio" in params and penalty.default == "deprecated"):
        return LogisticRegression(
            l1_ratio=1.0, solver="liblinear", C=C, max_iter=max_iter, random_state=random_state
        )
    return LogisticRegression(
        penalty="l1", solver="liblinear", C=C, max_iter=max_iter, random_state=random_state
    )


class PseudobulkDiseaseClassifier:
    """Regularized L1/L2 Logistic + shallow HistGBDT ensemble for donor/condition state."""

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
                ("clf", _build_l1_logistic_regression(random_state=self.random_state)),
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
        "n_donors": int(obs_qc["donor_id"].nunique()),
        "n_samples": int(len(donor_preds)),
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
            [{"gene": g, "importance": score} for g, score in gene_scores.items()]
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

    group_col = "sample_id" if "sample_id" in obs_qc.columns else "donor_id"
    temp_df = obs_qc[[group_col, "disease_status"]].copy()
    temp_df["prob_disease"] = oof_probs
    sample_agg = temp_df.groupby(group_col, as_index=False).mean(numeric_only=True)

    return {
        "n_cells_qc": qc_summary["n_cells_kept"],
        "cell_level_auroc": auroc(y_all, oof_probs),
        "cell_level_accuracy": float(np.mean((oof_probs >= 0.5).astype(int) == y_all)),
        "cell_level_ece": expected_calibration_error(y_all, oof_probs, n_bins=10),
        "donor_agg_auroc": auroc(
            sample_agg["disease_status"].to_numpy(dtype=int),
            sample_agg["prob_disease"].to_numpy(dtype=np.float64),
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

    group_col = "sample_id" if "sample_id" in obs_qc.columns else "donor_id"
    temp_df = obs_qc[[group_col, "disease_status"]].copy()
    temp_df["prob_disease"] = oof_probs
    sample_agg = temp_df.groupby(group_col, as_index=False).mean(numeric_only=True)

    return {
        "n_cells_qc": qc_summary["n_cells_kept"],
        "cell_level_auroc": auroc(y_all, oof_probs),
        "cell_level_accuracy": float(np.mean((oof_probs >= 0.5).astype(int) == y_all)),
        "cell_level_ece": expected_calibration_error(y_all, oof_probs, n_bins=10),
        "donor_agg_auroc": auroc(
            sample_agg["disease_status"].to_numpy(dtype=int),
            sample_agg["prob_disease"].to_numpy(dtype=np.float64),
        ),
    }
