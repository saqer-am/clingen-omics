"""Tests for biological split firewalls preventing gene, paralog, and donor leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from clingen_omics.singlecell import filter_qc_cells, load_pbmc_cohort, normalize_log_cp10k, select_hvgs_train_only
from clingen_omics.splits import (
    DonorStratifiedGroupSplitter,
    GeneFamilyStratifiedSplitter,
    LeakageError,
    assert_zero_donor_leakage,
    assert_zero_gene_and_family_leakage,
    quantify_donor_batch_confounding,
)
from clingen_omics.variants import load_missense_cohort


def test_assert_zero_gene_and_family_leakage_passes_when_disjoint() -> None:
    train_df = pd.DataFrame(
        {"gene_symbol": ["SCN1A", "SCN2A"], "gene_family": ["SCN_NA_CHANNEL", "SCN_NA_CHANNEL"]}
    )
    test_df = pd.DataFrame(
        {"gene_symbol": ["BRCA1", "BRCA2"], "gene_family": ["HRR_TUMOR_SUPPRESSOR", "HRR_TUMOR_SUPPRESSOR"]}
    )
    assert_zero_gene_and_family_leakage(train_df, test_df)


def test_assert_zero_gene_and_family_leakage_rejects_shared_gene() -> None:
    train_df = pd.DataFrame({"gene_symbol": ["SCN1A"], "gene_family": ["FAM_A"]})
    test_df = pd.DataFrame({"gene_symbol": ["SCN1A"], "gene_family": ["FAM_B"]})
    with pytest.raises(LeakageError, match="Gene symbol leakage"):
        assert_zero_gene_and_family_leakage(train_df, test_df)


def test_assert_zero_gene_and_family_leakage_rejects_shared_paralog_family() -> None:
    train_df = pd.DataFrame({"gene_symbol": ["SCN1A"], "gene_family": ["SCN_NA_CHANNEL"]})
    test_df = pd.DataFrame({"gene_symbol": ["SCN5A"], "gene_family": ["SCN_NA_CHANNEL"]})
    with pytest.raises(LeakageError, match="Paralog family leakage"):
        assert_zero_gene_and_family_leakage(train_df, test_df)


def test_assert_zero_gene_and_family_leakage_missing_column_raises_keyerror() -> None:
    train_df = pd.DataFrame({"gene_symbol": ["SCN1A"]})
    test_df = pd.DataFrame({"gene_symbol": ["BRCA1"], "gene_family": ["HRR"]})
    with pytest.raises(KeyError):
        assert_zero_gene_and_family_leakage(train_df, test_df)


def test_gene_family_splitter_zero_overlap_and_full_coverage() -> None:
    df = load_missense_cohort()
    splitter = GeneFamilyStratifiedSplitter(n_splits=5, shuffle=True, random_state=42)
    seen_test_idx: list[int] = []

    for tr_idx, te_idx in splitter.iter_splits(df):
        assert_zero_gene_and_family_leakage(df.iloc[tr_idx], df.iloc[te_idx])
        assert len(set(tr_idx.tolist()) & set(te_idx.tolist())) == 0
        seen_test_idx.extend(te_idx.tolist())

    assert sorted(seen_test_idx) == list(range(len(df)))


def test_gene_family_splitter_rejects_too_many_splits() -> None:
    df = pd.DataFrame(
        {
            "gene_symbol": ["SCN1A", "SCN2A", "BRCA1", "BRCA2"],
            "gene_family": ["FAM1", "FAM1", "FAM2", "FAM2"],
            "clinvar_label": [1, 0, 1, 0],
        }
    )
    splitter = GeneFamilyStratifiedSplitter(n_splits=3)
    with pytest.raises(ValueError, match="Number of gene families"):
        list(splitter.iter_splits(df))


def test_assert_zero_donor_leakage_rejects_shared_donor() -> None:
    train_df = pd.DataFrame({"donor_id": ["101", "107"]})
    test_df = pd.DataFrame({"donor_id": ["107", "1015"]})
    with pytest.raises(LeakageError, match="Donor leakage"):
        assert_zero_donor_leakage(train_df, test_df)


def test_assert_zero_donor_leakage_passes_and_missing_col_raises() -> None:
    train_df = pd.DataFrame({"donor_id": ["101"]})
    test_df = pd.DataFrame({"donor_id": ["107"]})
    assert_zero_donor_leakage(train_df, test_df)
    with pytest.raises(KeyError):
        assert_zero_donor_leakage(pd.DataFrame({"id": ["A"]}), test_df)


def test_donor_splitter_single_class_groupkfold_fallback() -> None:
    df = pd.DataFrame(
        {"donor_id": ["D1", "D1", "D2", "D2", "D3", "D3"], "disease_status": [1, 1, 1, 1, 1, 1]}
    )
    splitter = DonorStratifiedGroupSplitter(n_splits=3)
    folds = list(splitter.iter_splits(df))
    assert len(folds) == 3
    for tr, te in folds:
        assert_zero_donor_leakage(df.iloc[tr], df.iloc[te])


def test_donor_splitter_zero_overlap_and_full_coverage() -> None:
    cohort = load_pbmc_cohort()
    splitter = DonorStratifiedGroupSplitter(n_splits=4, shuffle=True, random_state=42)
    seen_test_idx: list[int] = []

    for tr_idx, te_idx in splitter.iter_splits(cohort.obs):
        assert_zero_donor_leakage(cohort.obs.iloc[tr_idx], cohort.obs.iloc[te_idx])
        seen_test_idx.extend(te_idx.tolist())

    assert sorted(seen_test_idx) == list(range(cohort.n_cells))


def test_donor_splitter_invalid_n_splits_raises() -> None:
    with pytest.raises(ValueError):
        DonorStratifiedGroupSplitter(n_splits=1)


def test_quantify_donor_batch_confounding_real_gse96583() -> None:
    cohort = load_pbmc_cohort()
    counts_qc, obs_qc, _ = filter_qc_cells(cohort.counts, cohort.obs, cohort.gene_names)
    norm_qc = normalize_log_cp10k(counts_qc)
    hvg_idx, _, _ = select_hvgs_train_only(norm_qc, cohort.gene_names, n_top_genes=150)

    report = quantify_donor_batch_confounding(
        norm_qc[:, hvg_idx],
        obs_qc["donor_id"],
        obs_qc["disease_status"],
    )
    assert report["n_donors"] == 8
    # 8-class donor probe substantially exceeds 1/8 = 12.5% chance baseline
    assert report["donor_identifiability_acc"] > 0.22
    assert report["mean_donor_r2"] > 0.0
    assert report["mean_disease_r2"] > 0.0
