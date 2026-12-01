"""Donor-disjoint cross-validation splitters and batch-confounding diagnostics."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold

from clingen_omics.splits.gene_disjoint import LeakageError


def assert_zero_donor_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    donor_col: str = "donor_id",
) -> None:
    """Assert that zero patient/donor IDs appear in both training and test splits.

    Raises:
        KeyError: If `donor_col` is absent from either DataFrame.
        LeakageError: If any donor ID overlaps between splits.
    """
    if donor_col not in train_df.columns or donor_col not in test_df.columns:
        raise KeyError(f"Required donor column '{donor_col}' missing from train_df or test_df.")

    train_donors = set(train_df[donor_col].astype(str))
    test_donors = set(test_df[donor_col].astype(str))
    overlap = sorted(train_donors & test_donors)
    if overlap:
        preview = ", ".join(overlap[:5])
        raise LeakageError(
            f"Donor leakage detected across train/test splits "
            f"({len(overlap)} shared donors, e.g. {preview})."
        )


class DonorStratifiedGroupSplitter:
    """Donor-level group K-fold splitter preventing patient fingerprinting across splits."""

    def __init__(
        self,
        n_splits: int = 4,
        shuffle: bool = True,
        random_state: int = 42,
    ) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}.")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series | None,
        groups: np.ndarray | pd.Series,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (train_idx, test_idx) strictly disjoint on donor/patient group IDs."""
        groups_arr = np.asarray(groups)
        unique_donors = np.unique(groups_arr)
        if len(unique_donors) < self.n_splits:
            raise ValueError(
                f"Number of unique donors ({len(unique_donors)}) must be >= n_splits ({self.n_splits})."
            )

        use_stratified = y is not None and len(np.unique(y)) > 1
        if use_stratified:
            cv = StratifiedGroupKFold(
                n_splits=self.n_splits,
                shuffle=self.shuffle,
                random_state=self.random_state if self.shuffle else None,
            )
            iterator = cv.split(X, y, groups_arr)
        else:
            cv = GroupKFold(n_splits=self.n_splits)
            iterator = cv.split(X, y, groups_arr)

        for train_idx, test_idx in iterator:
            if set(groups_arr[train_idx].tolist()) & set(groups_arr[test_idx].tolist()):
                raise LeakageError("Donor overlap detected inside DonorStratifiedGroupSplitter.")
            yield train_idx, test_idx

    def iter_splits(
        self,
        df: pd.DataFrame,
        donor_col: str = "donor_id",
        label_col: str = "disease_status",
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield validated (train_idx, test_idx) from a cell or pseudobulk DataFrame."""
        y = df[label_col].to_numpy() if label_col in df.columns else None
        groups = df[donor_col].astype(str).to_numpy()
        for train_idx, test_idx in self.split(df, y, groups):
            assert_zero_donor_leakage(
                df.iloc[train_idx],
                df.iloc[test_idx],
                donor_col=donor_col,
            )
            yield train_idx, test_idx


def _mean_group_r2(X: np.ndarray, groups: np.ndarray) -> float:
    """Compute mean variance explained (R^2) across features by a categorical grouping."""
    total_var = np.var(X, axis=0)
    valid = total_var > 1e-12
    if not np.any(valid):
        return 0.0

    X_v = X[:, valid]
    grand_mean = np.mean(X_v, axis=0)
    ss_tot = np.sum((X_v - grand_mean) ** 2, axis=0)

    ss_between = np.zeros(X_v.shape[1], dtype=np.float64)
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    for g_idx, count in enumerate(counts):
        g_mean = np.mean(X_v[inv == g_idx], axis=0)
        ss_between += count * (g_mean - grand_mean) ** 2

    r2 = np.clip(ss_between / np.maximum(ss_tot, 1e-12), 0.0, 1.0)
    return float(np.mean(r2))


def quantify_donor_batch_confounding(
    X: np.ndarray,
    donor_ids: np.ndarray | pd.Series,
    disease_labels: np.ndarray | pd.Series,
    random_state: int = 42,
) -> dict[str, float | int]:
    """Quantify donor-level batch confounding relative to biological disease signal.

    Measures:
      - `donor_identifiability_acc`: 3-fold cell-level linear probe accuracy predicting
        donor identity directly from normalized expression features. High accuracy means
        a naive cell-level split can memorize donor fingerprints instead of disease.
      - `mean_donor_r2`: Mean feature variance explained by donor identity.
      - `mean_disease_r2`: Mean feature variance explained by disease status.
      - `donor_to_disease_variance_ratio`: Ratio of donor R^2 to disease R^2.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    donors = np.asarray(donor_ids).astype(str)
    labels = np.asarray(disease_labels)

    mean_donor_r2 = _mean_group_r2(X_arr, donors)
    mean_disease_r2 = _mean_group_r2(X_arr, labels)
    ratio = float(mean_donor_r2 / max(mean_disease_r2, 1e-9))

    # Subsample deterministically if matrix is very wide/tall for fast linear probe
    n_cells = X_arr.shape[0]
    unique_donors, donor_y = np.unique(donors, return_inverse=True)
    min_count = int(np.min(np.bincount(donor_y)))
    n_splits = min(3, min_count)

    donor_acc = 0.0
    if n_splits >= 2 and len(unique_donors) >= 2:
        # Use top 50 highest-variance features for rapid, stable linear identifiability probe
        variances = np.var(X_arr, axis=0)
        top_k = min(50, X_arr.shape[1])
        top_cols = np.argsort(variances)[-top_k:]
        X_sub = X_arr[:, top_cols]

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        correct = 0
        total = 0
        for tr, te in skf.split(X_sub, donor_y):
            clf = LogisticRegression(max_iter=300, C=1.0, random_state=random_state)
            clf.fit(X_sub[tr], donor_y[tr])
            preds = clf.predict(X_sub[te])
            correct += int(np.sum(preds == donor_y[te]))
            total += len(te)
        donor_acc = float(correct / max(total, 1))

    return {
        "n_cells": int(n_cells),
        "n_donors": int(len(unique_donors)),
        "donor_identifiability_acc": donor_acc,
        "mean_donor_r2": mean_donor_r2,
        "mean_disease_r2": mean_disease_r2,
        "donor_to_disease_variance_ratio": ratio,
    }
