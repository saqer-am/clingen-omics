"""Tests for real ClinVar+ESM-2 features, calibrated ensemble, and Mondrian conformal VUS."""

from __future__ import annotations

import numpy as np
import pytest

from clingen_omics.metrics import (
    auprc,
    auroc,
    brier_score,
    conformal_coverage_report,
    expected_calibration_error,
)
from clingen_omics.splits import GeneFamilyStratifiedSplitter
from clingen_omics.variants import (
    AMINO_ACIDS,
    BLOSUM62,
    CalibratedVariantClassifier,
    MondrianConformalVUS,
    VariantFeatureExtractor,
    blosum62_score,
    grantham_distance,
    load_missense_cohort,
    map_conformal_set_to_acmg,
)


def test_blosum62_complete_and_symmetric() -> None:
    assert len(BLOSUM62) == 400
    for a in AMINO_ACIDS:
        for b in AMINO_ACIDS:
            assert BLOSUM62[(a, b)] == BLOSUM62[(b, a)]
    assert blosum62_score("W", "W") == 11
    assert blosum62_score("C", "C") == 9
    assert blosum62_score("R", "K") == 2
    assert blosum62_score("D", "R") == -2


def test_grantham_distance_properties() -> None:
    assert grantham_distance("A", "A") == 0.0
    assert grantham_distance("C", "W") == pytest.approx(grantham_distance("W", "C"))
    assert 213.0 <= grantham_distance("C", "W") <= 216.0
    assert 4.0 <= grantham_distance("L", "I") <= 6.0
    assert 44.0 <= grantham_distance("D", "E") <= 46.0


def test_variant_feature_extractor_dimensions_and_blocks() -> None:
    df = load_missense_cohort().head(25).copy()
    df.loc[df.index[0], "ref_aa"] = "R"
    df.loc[df.index[0], "alt_aa"] = "P"

    ext_full = VariantFeatureExtractor(include_gene_constraint=True, include_esm2=True)
    X_full = ext_full.transform(df)
    assert X_full.shape == (25, 17)
    assert ext_full.feature_names[-3:] == ["gene_loeuf", "gene_pli", "gene_mis_z"]

    ext_disjoint = VariantFeatureExtractor(include_gene_constraint=False, include_esm2=True)
    X_disj = ext_disjoint.transform(df)
    assert X_disj.shape == (25, 14)

    ext_bio = VariantFeatureExtractor(include_gene_constraint=False, include_esm2=False)
    assert ext_bio.transform(df).shape == (25, 11)

    feat_df = ext_full.transform_dataframe(df)
    assert feat_df.loc[df.index[0], "pro_gly_disruption"] == 1.0
    blocks = ext_full.summarize_feature_blocks()
    assert len(blocks["esm2_plm"]) == 3


def test_real_clinvar_cohort_schema_and_sequence_integrity() -> None:
    df = load_missense_cohort()
    assert 1200 <= len(df) <= 2500
    assert df["gene_symbol"].nunique() == 45
    assert df["gene_family"].nunique() == 15
    assert set(df["clinvar_label"].unique()) == {0, 1}
    assert set(df["review_stars"].unique()).issubset({1, 2, 3, 4})
    assert not df["esm2_delta_llr"].isna().any()
    assert not df["esm2_site_entropy"].isna().any()
    assert (df["esm2_site_entropy"] >= 0.0).all()


def test_zero_shot_esm2_separates_real_clinvar_variants() -> None:
    df = load_missense_cohort()
    y = df["clinvar_label"].to_numpy(dtype=int)
    raw_auc = auroc(y, -df["esm2_delta_llr"].to_numpy(dtype=float))
    assert raw_auc >= 0.85


def test_calibrated_classifier_sigmoid_and_isotonic() -> None:
    df = load_missense_cohort()
    ext = VariantFeatureExtractor(include_gene_constraint=False, include_esm2=True)
    X = ext.transform(df)
    y = df["clinvar_label"].to_numpy()
    groups = df["gene_family"].to_numpy()

    splitter = GeneFamilyStratifiedSplitter(n_splits=5, shuffle=True, random_state=42)
    tr, te = next(splitter.iter_splits(df))

    for method in ("sigmoid", "isotonic"):
        clf = CalibratedVariantClassifier(calibration_method=method, random_state=42)
        clf.fit(X[tr], y[tr], groups=groups[tr])
        probs = clf.predict_proba(X[te])
        assert probs.shape == (len(te), 2)
        assert np.allclose(probs.sum(axis=1), 1.0)
        assert auroc(y[te], probs[:, 1]) >= 0.80


def test_calibrated_classifier_invalid_params_raise() -> None:
    with pytest.raises(ValueError):
        CalibratedVariantClassifier(gbdt_weight=1.5)
    with pytest.raises(ValueError):
        CalibratedVariantClassifier(calibration_method="beta")


def test_mondrian_conformal_acmg_mapping_and_unfitted_guard() -> None:
    assert map_conformal_set_to_acmg(frozenset({"Pathogenic"})) == "Likely Pathogenic"
    assert map_conformal_set_to_acmg(frozenset({"Benign"})) == "Likely Benign"
    assert map_conformal_set_to_acmg(frozenset({"Pathogenic", "Benign"})) == "Abstain / VUS Review"
    assert map_conformal_set_to_acmg(frozenset()) == "Empty / Out-of-Distribution Flag"

    cp = MondrianConformalVUS()
    with pytest.raises(RuntimeError):
        cp.predict_sets(np.array([0.5]))


def test_mondrian_conformal_triage_dataframe_columns() -> None:
    cp = MondrianConformalVUS(alpha_path=0.05, alpha_benign=0.08)
    probs_cal = np.array([0.92, 0.85, 0.62, 0.42, 0.12, 0.18, 0.38, 0.58] * 10)
    y_cal = np.array([1, 1, 1, 1, 0, 0, 0, 0] * 10)
    cp.fit(probs_cal, y_cal)

    triage = cp.predict_triage(np.array([0.96, 0.05, 0.50]))
    assert list(triage.columns) == ["prob_pathogenic", "conformal_set", "triage_tier", "set_size"]
    assert triage.loc[0, "triage_tier"] == "Likely Pathogenic"
    assert triage.loc[1, "triage_tier"] == "Likely Benign"
    assert triage.loc[2, "triage_tier"] == "Abstain / VUS Review"

    cp_sep = MondrianConformalVUS(alpha_path=0.05, alpha_benign=0.08).fit(
        np.array([0.90, 0.80, 0.10, 0.20] * 10),
        np.array([1, 1, 0, 0] * 10),
    )
    assert cp_sep.predict_triage(np.array([0.50])).loc[0, "triage_tier"] == "Empty / Out-of-Distribution Flag"


def test_mondrian_conformal_empirical_coverage_on_disjoint_splits() -> None:
    df = load_missense_cohort()
    ext = VariantFeatureExtractor(include_gene_constraint=False, include_esm2=True)
    X = ext.transform(df)
    y = df["clinvar_label"].to_numpy()
    groups = df["gene_family"].to_numpy()

    outer = GeneFamilyStratifiedSplitter(n_splits=5, shuffle=True, random_state=42)
    oof_sets: list[frozenset[str]] = [frozenset() for _ in range(len(y))]

    for fold_idx, (tr_full, te) in enumerate(outer.iter_splits(df)):
        clf = CalibratedVariantClassifier(cv_folds=4, random_state=42 + fold_idx).fit(
            X[tr_full], y[tr_full], groups=groups[tr_full]
        )
        cp = MondrianConformalVUS(alpha_path=0.05, alpha_benign=0.08).fit(clf.oof_probs_, y[tr_full])
        for idx, pred_set in zip(te, cp.predict_sets(clf.predict_proba(X[te])[:, 1])):
            oof_sets[idx] = pred_set

    rep = conformal_coverage_report(y, oof_sets)
    assert rep["pathogenic_coverage"] >= 0.92
    assert rep["benign_coverage"] >= 0.88
    assert rep["singleton_accuracy"] >= 0.83


def test_metrics_edge_cases_and_perfect_predictions() -> None:
    y = np.array([0, 0, 1, 1])
    p_perf = np.array([0.0, 0.0, 1.0, 1.0])
    assert auroc(y, p_perf) == pytest.approx(1.0)
    assert auprc(y, p_perf) == pytest.approx(1.0)
    assert brier_score(y, p_perf) == pytest.approx(0.0)
    assert expected_calibration_error(y, p_perf, n_bins=5) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        expected_calibration_error(y, p_perf, n_bins=1)


def test_invalid_amino_acids_raise_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported amino acid"):
        blosum62_score("X", "A")
    with pytest.raises(ValueError, match="Unsupported amino acid"):
        grantham_distance("A", "*")


def test_conformal_coverage_report_empty_ood_and_validation() -> None:
    y = np.array([1, 0, 1, 0])
    sets = [
        frozenset({"Pathogenic"}),
        frozenset(),
        frozenset({"Pathogenic", "Benign"}),
        frozenset({"Benign"}),
    ]
    rep = conformal_coverage_report(y, sets)
    assert rep["empty_ood_rate"] == pytest.approx(0.25)
    assert rep["vus_abstain_rate"] == pytest.approx(0.25)
    assert rep["singleton_accuracy"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        conformal_coverage_report(y, sets[:2])
    with pytest.raises(ValueError):
        conformal_coverage_report(np.array([]), [])


def test_mondrian_conformal_invalid_alphas_raise() -> None:
    with pytest.raises(ValueError):
        MondrianConformalVUS(alpha_path=0.0, alpha_benign=0.08)
    with pytest.raises(ValueError):
        MondrianConformalVUS(alpha_path=0.05, alpha_benign=1.0)
