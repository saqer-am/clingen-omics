"""Tests for multi-donor PBMC QC/HVG isolation, pseudobulk classifier, and CLI."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from clingen_omics.cli import main as cli_main
from clingen_omics.singlecell import (
    CELL_TYPES,
    INTERFERON_GENES,
    build_pseudobulk_matrix,
    evaluate_donor_disjoint_pseudobulk,
    filter_qc_cells,
    load_pbmc_cohort,
    normalize_log_cp10k,
    select_hvgs_global_leaky,
    select_hvgs_train_only,
)
from clingen_omics.splits import DonorStratifiedGroupSplitter, assert_zero_donor_leakage


def test_pbmc_cohort_dimensions_and_metadata() -> None:
    cohort = load_pbmc_cohort()
    assert cohort.n_cells == 2400
    assert cohort.n_genes == 600
    assert cohort.obs["donor_id"].nunique() == 24
    assert set(cohort.obs["cell_type"].unique()) == set(CELL_TYPES)
    donor_labels = cohort.obs.groupby("donor_id")["disease_status"].nunique()
    assert (donor_labels == 1).all()


def test_qc_filtering_removes_stressed_cells() -> None:
    cohort = load_pbmc_cohort()
    counts_qc, obs_qc, summary = filter_qc_cells(cohort.counts, cohort.obs, cohort.gene_names)
    assert summary["n_cells_raw"] == 2400
    assert summary["n_cells_removed"] > 0
    assert summary["n_cells_kept"] == counts_qc.shape[0]
    assert len(obs_qc) == counts_qc.shape[0]
    assert (obs_qc["pct_counts_mt"] <= 12.0).all()


def test_normalize_log_cp10k_row_consistency() -> None:
    counts = np.array([[10, 20, 70], [100, 200, 700], [0, 0, 0]], dtype=np.int32)
    norm = normalize_log_cp10k(counts, target_sum=1e4)
    assert np.allclose(norm[0], norm[1])
    assert np.allclose(norm[2], 0.0)


def test_mutating_heldout_donor_counts_changes_train_hvgs_by_zero_genes() -> None:
    cohort = load_pbmc_cohort()
    counts_qc, obs_qc, _ = filter_qc_cells(cohort.counts, cohort.obs, cohort.gene_names)
    splitter = DonorStratifiedGroupSplitter(n_splits=4, shuffle=True, random_state=42)
    tr_idx, te_idx = next(splitter.iter_splits(obs_qc))
    assert_zero_donor_leakage(obs_qc.iloc[tr_idx], obs_qc.iloc[te_idx])

    norm_tr_orig = normalize_log_cp10k(counts_qc[tr_idx])
    hvg_idx_orig, hvg_names_orig, disp_orig = select_hvgs_train_only(
        norm_tr_orig, cohort.gene_names, n_top_genes=150
    )

    # Adversarially mutate held-out donor counts by massive spikes across random non-HVG genes
    mutated_counts = counts_qc.copy()
    mutated_counts[te_idx, 300:450] += 50000

    norm_tr_mut = normalize_log_cp10k(mutated_counts[tr_idx])
    hvg_idx_mut, hvg_names_mut, disp_mut = select_hvgs_train_only(
        norm_tr_mut, cohort.gene_names, n_top_genes=150
    )

    assert np.array_equal(hvg_idx_orig, hvg_idx_mut)
    assert hvg_names_orig == hvg_names_mut
    assert len(set(hvg_names_orig).symmetric_difference(set(hvg_names_mut))) == 0
    assert np.allclose(disp_orig["dispersion_norm"], disp_mut["dispersion_norm"])

    # Contrast: global leaky HVG selection DOES change when held-out donors are mutated!
    norm_all_orig = normalize_log_cp10k(counts_qc)
    norm_all_mut = normalize_log_cp10k(mutated_counts)
    _, hvg_leaky_orig, _ = select_hvgs_global_leaky(norm_all_orig, cohort.gene_names, n_top_genes=150)
    _, hvg_leaky_mut, _ = select_hvgs_global_leaky(norm_all_mut, cohort.gene_names, n_top_genes=150)
    assert hvg_leaky_orig != hvg_leaky_mut


def test_pseudobulk_matrix_shape_and_imputation() -> None:
    cohort = load_pbmc_cohort()
    counts_qc, obs_qc, _ = filter_qc_cells(cohort.counts, cohort.obs, cohort.gene_names)
    norm_qc = normalize_log_cp10k(counts_qc)
    hvg_idx, _, _ = select_hvgs_train_only(norm_qc, cohort.gene_names, n_top_genes=40)

    # Drop one cell type from one donor to test missing-cell-type median imputation
    drop_mask = ~((obs_qc["donor_id"] == "DONOR_01") & (obs_qc["cell_type"] == "NK"))
    X_pb, donor_df, feat_names = build_pseudobulk_matrix(
        counts_qc[drop_mask], obs_qc.loc[drop_mask], cohort.gene_names, hvg_idx
    )
    assert X_pb.shape == (24, len(CELL_TYPES) * 40)
    assert len(donor_df) == 24
    assert len(feat_names) == len(CELL_TYPES) * 40
    assert not np.isnan(X_pb).any()


def test_donor_disjoint_pseudobulk_recovers_interferon_markers() -> None:
    cohort = load_pbmc_cohort()
    res = evaluate_donor_disjoint_pseudobulk(cohort, n_splits=4, n_top_genes=150, random_state=42)
    assert res.metrics["n_donors"] == 24
    assert res.metrics["auroc"] >= 0.85
    assert res.metrics["accuracy"] >= 0.75

    top10_genes = set(res.top_markers.head(10)["gene"].tolist())
    recovered_ifn = top10_genes & set(INTERFERON_GENES)
    assert len(recovered_ifn) >= 5


def test_optional_anndata_bridge_behavior() -> None:
    cohort = load_pbmc_cohort()
    has_anndata = importlib.util.find_spec("anndata") is not None
    if has_anndata:
        adata = cohort.to_anndata()
        roundtrip = type(cohort).from_anndata(adata)
        assert roundtrip.counts.shape == cohort.counts.shape
    else:
        with pytest.raises(ImportError, match="clingen-omics\\[anndata\\]"):
            cohort.to_anndata()


def test_cli_variant_bench_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(["variant-bench", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_variants"] == 1200
    assert payload["naive_random_split"]["auroc"] > payload["gene_family_disjoint_split"]["auroc"]


def test_cli_sc_bench_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(["sc-bench", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_donors"] == 24
    assert payload["donor_disjoint_pseudobulk"]["auroc"] > payload["donor_disjoint_cell_level"]["cell_level_auroc"]


def test_cli_audit_leakage_writes_artifacts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(["audit-leakage", "--output-dir", str(tmp_path), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert "module_a_variants" in payload
    assert "module_b_singlecell" in payload
    assert (tmp_path / "leakage_study_results.json").exists()
    assert (tmp_path / "leakage_inflation.svg").exists()
    assert (tmp_path / "conformal_calibration.svg").exists()
