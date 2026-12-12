"""Tests for real GSE96583 PBMC QC/HVG isolation, Volcano DE, pseudobulk, and CLI."""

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
    compute_volcano_de,
    evaluate_donor_disjoint_pseudobulk,
    filter_qc_cells,
    load_pbmc_cohort,
    normalize_log_cp10k,
    pseudobulk_classifier,
    select_hvgs_global_leaky,
    select_hvgs_train_only,
)
from clingen_omics.splits import DonorStratifiedGroupSplitter, assert_zero_donor_leakage


def test_l1_logistic_without_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    class RatioOnly:
        def __init__(self, *, l1_ratio=0.0, **kwargs):
            self.l1_ratio = l1_ratio
            self.options = kwargs

    monkeypatch.setattr(pseudobulk_classifier, "LogisticRegression", RatioOnly)
    clf = pseudobulk_classifier._build_l1_logistic_regression(C=2.5, max_iter=700, random_state=13)
    assert clf.l1_ratio == 1.0
    assert clf.options == {"solver": "liblinear", "C": 2.5, "max_iter": 700, "random_state": 13}


@pytest.mark.parametrize("default", ["l2", "deprecated"])
def test_l1_logistic_with_penalty(monkeypatch: pytest.MonkeyPatch, default: str) -> None:
    class WithPenalty:
        def __init__(self, penalty=default, *, l1_ratio=None, **kwargs):
            self.penalty = penalty
            self.l1_ratio = l1_ratio
            self.options = kwargs

    monkeypatch.setattr(pseudobulk_classifier, "LogisticRegression", WithPenalty)
    clf = pseudobulk_classifier._build_l1_logistic_regression(random_state=17)
    expected = ("deprecated", 1.0) if default == "deprecated" else ("l1", None)
    assert (clf.penalty, clf.l1_ratio) == expected
    assert clf.options == {"solver": "liblinear", "C": 1.2, "max_iter": 1000, "random_state": 17}


def test_real_gse96583_cohort_dimensions_and_metadata() -> None:
    cohort = load_pbmc_cohort()
    assert cohort.n_cells == 2800
    assert cohort.n_genes == 1100
    assert cohort.obs["donor_id"].nunique() == 8
    assert cohort.obs["sample_id"].nunique() == 16
    assert set(cohort.obs["cell_type"].unique()) == set(CELL_TYPES)
    assert {"tsne1", "tsne2"}.issubset(cohort.obs.columns)
    sample_labels = cohort.obs.groupby("sample_id")["disease_status"].nunique()
    assert (sample_labels == 1).all()


def test_qc_filtering_removes_low_gene_cells() -> None:
    cohort = load_pbmc_cohort()
    counts_qc, obs_qc, summary = filter_qc_cells(cohort.counts, cohort.obs, cohort.gene_names)
    assert summary["n_cells_raw"] == 2800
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

    first_sample = str(obs_qc["sample_id"].iloc[0])
    drop_mask = ~((obs_qc["sample_id"] == first_sample) & (obs_qc["cell_type"] == "NK"))
    X_pb, sample_df, feat_names = build_pseudobulk_matrix(
        counts_qc[drop_mask], obs_qc.loc[drop_mask], cohort.gene_names, hvg_idx
    )
    assert X_pb.shape == (16, len(CELL_TYPES) * 40)
    assert len(sample_df) == 16
    assert len(feat_names) == len(CELL_TYPES) * 40
    assert not np.isnan(X_pb).any()


def test_donor_disjoint_pseudobulk_recovers_interferon_markers() -> None:
    cohort = load_pbmc_cohort()
    res = evaluate_donor_disjoint_pseudobulk(cohort, n_splits=4, n_top_genes=150, random_state=42)
    assert res.metrics["n_donors"] == 8
    assert res.metrics["n_samples"] == 16
    assert res.metrics["auroc"] >= 0.95
    assert res.metrics["accuracy"] >= 0.90

    top10_genes = set(res.top_markers.head(10)["gene"].tolist())
    recovered_ifn = top10_genes & set(INTERFERON_GENES)
    assert len(recovered_ifn) >= 4


def test_volcano_de_recovers_canonical_lupus_interferon_genes() -> None:
    cohort = load_pbmc_cohort()
    vol = compute_volcano_de(cohort)
    top15 = set(vol.head(15)["gene"].tolist())
    expected = {"ISG15", "IFIT3", "IFIT1", "IFI6", "MX1", "OAS1", "RSAD2"}
    assert len(top15 & expected) >= 6
    isg15 = vol[vol["gene"] == "ISG15"].iloc[0]
    assert isg15["log2_fc"] > 4.0
    assert isg15["fdr"] < 1e-100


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
    assert payload["n_variants"] >= 1200
    assert payload["n_genes"] == 45
    assert payload["naive_random_tabular_constraint"]["auroc"] > payload["paralog_disjoint_tabular_constraint"]["auroc"]
    assert payload["zero_shot_esm2_650m"]["raw_auroc"] > payload["paralog_disjoint_tabular_constraint"]["auroc"]


def test_cli_sc_bench_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(["sc-bench", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_donors"] == 8
    assert payload["n_samples"] == 16
    assert payload["donor_disjoint_pseudobulk"]["auroc"] >= 0.95


def test_cli_audit_leakage_writes_artifacts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(["audit-leakage", "--output-dir", str(tmp_path), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert "module_a_variants" in payload
    assert "module_b_singlecell" in payload
    assert (tmp_path / "leakage_study_results.json").exists()
    assert (tmp_path / "leakage_inflation.svg").exists()
    assert (tmp_path / "conformal_calibration.svg").exists()
