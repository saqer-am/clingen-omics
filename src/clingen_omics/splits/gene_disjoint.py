"""Gene- and paralog-family-disjoint cross-validation splitters and assertions."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


class LeakageError(ValueError):
    """Raised when biological entities (genes, paralog families, or donors) cross splits."""


def assert_zero_gene_and_family_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    gene_col: str = "gene_symbol",
    family_col: str = "gene_family",
) -> None:
    """Assert that zero gene symbols and zero paralog families overlap between splits.

    Raises:
        KeyError: If required columns are missing.
        LeakageError: If any gene symbol or paralog family appears in both splits.
    """
    for col in (gene_col, family_col):
        if col not in train_df.columns or col not in test_df.columns:
            raise KeyError(f"Required column '{col}' missing from train_df or test_df.")

    train_genes = set(train_df[gene_col].astype(str))
    test_genes = set(test_df[gene_col].astype(str))
    overlap_genes = sorted(train_genes & test_genes)
    if overlap_genes:
        preview = ", ".join(overlap_genes[:5])
        raise LeakageError(
            f"Gene symbol leakage detected across train/test splits "
            f"({len(overlap_genes)} shared genes, e.g. {preview})."
        )

    train_families = set(train_df[family_col].astype(str))
    test_families = set(test_df[family_col].astype(str))
    overlap_families = sorted(train_families & test_families)
    if overlap_families:
        preview = ", ".join(overlap_families[:5])
        raise LeakageError(
            f"Paralog family leakage detected across train/test splits "
            f"({len(overlap_families)} shared families, e.g. {preview})."
        )


class GeneFamilyStratifiedSplitter:
    """Stratified group K-fold splitter grouping variants by HGNC paralog/gene family.

    Ensures all missense variants belonging to the same gene symbol or paralog
    gene family remain strictly in the same fold (never split across train/test).
    """

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = True,
        random_state: int = 42,
    ) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}.")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        self._cv = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )

    def split(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
        groups: np.ndarray | pd.Series,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (train_idx, test_idx) grouped by paralog family and stratified by label."""
        groups_arr = np.asarray(groups)
        unique_groups = np.unique(groups_arr)
        if len(unique_groups) < self.n_splits:
            raise ValueError(
                f"Number of gene families ({len(unique_groups)}) must be >= n_splits ({self.n_splits})."
            )
        for train_idx, test_idx in self._cv.split(X, y, groups_arr):
            train_groups = set(groups_arr[train_idx].tolist())
            test_groups = set(groups_arr[test_idx].tolist())
            if train_groups & test_groups:
                raise LeakageError("Group overlap detected inside GeneFamilyStratifiedSplitter.")
            yield train_idx, test_idx

    def iter_splits(
        self,
        df: pd.DataFrame,
        label_col: str = "clinvar_label",
        gene_col: str = "gene_symbol",
        family_col: str = "gene_family",
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield validated (train_idx, test_idx) from a variant DataFrame."""
        y = df[label_col].to_numpy()
        groups = df[family_col].astype(str).to_numpy()
        for train_idx, test_idx in self.split(df, y, groups):
            assert_zero_gene_and_family_leakage(
                df.iloc[train_idx],
                df.iloc[test_idx],
                gene_col=gene_col,
                family_col=family_col,
            )
            yield train_idx, test_idx
