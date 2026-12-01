"""Leakage quantification benchmark runner and pure-SVG visualization generators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from clingen_omics.metrics import (
    auprc,
    auroc,
    brier_score,
    conformal_coverage_report,
    expected_calibration_error,
)
from clingen_omics.singlecell.cohort import PBMCCohort, load_pbmc_cohort
from clingen_omics.singlecell.pseudobulk_classifier import (
    evaluate_donor_disjoint_cell_level,
    evaluate_donor_disjoint_pseudobulk,
    evaluate_naive_cell_split_leaky,
)
from clingen_omics.singlecell.qc_and_hvg import (
    filter_qc_cells,
    normalize_log_cp10k,
    select_hvgs_train_only,
)
from clingen_omics.splits.donor_disjoint import quantify_donor_batch_confounding
from clingen_omics.splits.gene_disjoint import (
    GeneFamilyStratifiedSplitter,
    assert_zero_gene_and_family_leakage,
)
from clingen_omics.variants.conformal_vus import MondrianConformalVUS
from clingen_omics.variants.dataset import load_missense_cohort
from clingen_omics.variants.features import VariantFeatureExtractor
from clingen_omics.variants.models import CalibratedVariantClassifier


def _calibration_curve_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 8,
) -> list[dict[str, float | int]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bins.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": count,
                "mean_pred": float(np.mean(y_prob[mask])),
                "empirical_pos": float(np.mean(y_true[mask])),
            }
        )
    return bins


def _eval_variant_cv(
    df: pd.DataFrame,
    disjoint: bool,
    include_gene_constraint: bool,
    alpha_path: float,
    alpha_benign: float,
    n_splits: int,
    random_state: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    extractor = VariantFeatureExtractor(include_gene_constraint=include_gene_constraint)
    X = extractor.transform(df)
    y = df["clinvar_label"].to_numpy(dtype=int)
    groups = df["gene_family"].astype(str).to_numpy()

    oof_probs = np.zeros(len(y), dtype=np.float64)
    oof_sets: list[frozenset[str]] = [frozenset() for _ in range(len(y))]

    if disjoint:
        outer = GeneFamilyStratifiedSplitter(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        split_pairs = list(outer.iter_splits(df))
    else:
        outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        split_pairs = list(outer.split(X, y))

    for fold_idx, (tr_full, te) in enumerate(split_pairs):
        if disjoint:
            assert_zero_gene_and_family_leakage(df.iloc[tr_full], df.iloc[te])
            inner = GeneFamilyStratifiedSplitter(
                n_splits=4, shuffle=True, random_state=random_state + 100 + fold_idx
            )
            ptr_rel, cal_rel = next(inner.iter_splits(df.iloc[tr_full]))
            ptr, cal = tr_full[ptr_rel], tr_full[cal_rel]
            clf_groups = groups[ptr]
        else:
            inner = StratifiedKFold(
                n_splits=4, shuffle=True, random_state=random_state + 100 + fold_idx
            )
            ptr_rel, cal_rel = next(inner.split(X[tr_full], y[tr_full]))
            ptr, cal = tr_full[ptr_rel], tr_full[cal_rel]
            clf_groups = None

        clf = CalibratedVariantClassifier(random_state=random_state + fold_idx).fit(
            X[ptr], y[ptr], groups=clf_groups
        )
        p_cal = clf.predict_proba(X[cal])[:, 1]
        p_te = clf.predict_proba(X[te])[:, 1]

        cp = MondrianConformalVUS(alpha_path=alpha_path, alpha_benign=alpha_benign).fit(
            p_cal, y[cal]
        )
        s_te = cp.predict_sets(p_te)

        oof_probs[te] = p_te
        for idx, s in zip(te, s_te):
            oof_sets[idx] = s

    cov_rep = conformal_coverage_report(y, oof_sets)
    metrics: dict[str, Any] = {
        "auroc": auroc(y, oof_probs),
        "auprc": auprc(y, oof_probs),
        "brier": brier_score(y, oof_probs),
        "ece": expected_calibration_error(y, oof_probs, n_bins=10),
        "accuracy": float(np.mean((oof_probs >= 0.5).astype(int) == y)),
        "conformal": cov_rep,
        "calibration_bins": _calibration_curve_bins(y, oof_probs, n_bins=8),
    }
    return metrics, y, oof_probs


def run_variant_benchmark(
    df: pd.DataFrame | None = None,
    alpha_path: float = 0.05,
    alpha_benign: float = 0.08,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run Module A leakage study: Naive Random vs Gene-Family-Disjoint variant splits."""
    cohort_df = df if df is not None else load_missense_cohort()
    naive_res, _, _ = _eval_variant_cv(
        cohort_df,
        disjoint=False,
        include_gene_constraint=True,
        alpha_path=alpha_path,
        alpha_benign=alpha_benign,
        n_splits=n_splits,
        random_state=random_state,
    )
    disjoint_res, _, _ = _eval_variant_cv(
        cohort_df,
        disjoint=True,
        include_gene_constraint=True,
        alpha_path=alpha_path,
        alpha_benign=alpha_benign,
        n_splits=n_splits,
        random_state=random_state,
    )
    disjoint_biophys_only, _, _ = _eval_variant_cv(
        cohort_df,
        disjoint=True,
        include_gene_constraint=False,
        alpha_path=alpha_path,
        alpha_benign=alpha_benign,
        n_splits=n_splits,
        random_state=random_state,
    )

    return {
        "n_variants": int(len(cohort_df)),
        "n_genes": int(cohort_df["gene_symbol"].nunique()),
        "n_families": int(cohort_df["gene_family"].nunique()),
        "pathogenic_prevalence": float(cohort_df["clinvar_label"].mean()),
        "naive_random_split": naive_res,
        "gene_family_disjoint_split": disjoint_res,
        "gene_family_disjoint_biophysics_only": disjoint_biophys_only,
        "leakage_inflation": {
            "auroc_delta": float(naive_res["auroc"] - disjoint_res["auroc"]),
            "auprc_delta": float(naive_res["auprc"] - disjoint_res["auprc"]),
            "accuracy_delta": float(naive_res["accuracy"] - disjoint_res["accuracy"]),
        },
    }


def run_singlecell_benchmark(
    cohort: PBMCCohort | None = None,
    n_splits: int = 4,
    n_top_genes: int = 150,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run Module B leakage study: Naive Cell-Level vs Donor-Disjoint Pseudobulk."""
    pbmc = cohort if cohort is not None else load_pbmc_cohort()
    counts_qc, obs_qc, qc_summary = filter_qc_cells(pbmc.counts, pbmc.obs, pbmc.gene_names)
    norm_qc = normalize_log_cp10k(counts_qc)
    hvg_idx, _, _ = select_hvgs_train_only(norm_qc, pbmc.gene_names, n_top_genes=n_top_genes)
    confounding = quantify_donor_batch_confounding(
        norm_qc[:, hvg_idx],
        obs_qc["donor_id"],
        obs_qc["disease_status"],
        random_state=random_state,
    )

    naive_cell = evaluate_naive_cell_split_leaky(
        pbmc, n_splits=n_splits, n_top_genes=n_top_genes, random_state=random_state
    )
    disjoint_cell = evaluate_donor_disjoint_cell_level(
        pbmc, n_splits=n_splits, n_top_genes=n_top_genes, random_state=random_state
    )
    disjoint_pb = evaluate_donor_disjoint_pseudobulk(
        pbmc, n_splits=n_splits, n_top_genes=n_top_genes, random_state=random_state
    )

    return {
        "n_donors": int(pbmc.obs["donor_id"].nunique()),
        "n_genes": int(pbmc.n_genes),
        "n_top_hvgs": int(n_top_genes),
        "qc_summary": qc_summary,
        "batch_confounding": confounding,
        "naive_cell_split_leaky": naive_cell,
        "donor_disjoint_cell_level": disjoint_cell,
        "donor_disjoint_pseudobulk": disj_metrics(disjoint_pb),
        "top_disease_markers": disj_markers(disjoint_pb, top_k=10),
        "leakage_inflation": {
            "cell_auroc_delta": float(
                naive_cell["cell_level_auroc"] - disjoint_cell["cell_level_auroc"]
            ),
            "cell_accuracy_delta": float(
                naive_cell["cell_level_accuracy"] - disjoint_cell["cell_level_accuracy"]
            ),
            "pseudobulk_recovery_auroc_gain": float(
                disjoint_pb.metrics["auroc"] - disjoint_cell["cell_level_auroc"]
            ),
        },
    }


def disj_metrics(res: Any) -> dict[str, Any]:
    return {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in res.metrics.items()}


def disj_markers(res: Any, top_k: int = 10) -> list[dict[str, Any]]:
    records = res.top_markers.head(top_k).to_dict(orient="records")
    return [
        {
            "gene": str(r["gene"]),
            "importance": round(float(r["importance"]), 4),
            "top_celltype_context": str(r["top_celltype_context"]),
        }
        for r in records
    ]


def run_full_leakage_study(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute Module A + Module B leakage benchmarks and optionally persist artifacts."""
    variant_res = run_variant_benchmark()
    sc_res = run_singlecell_benchmark()
    results: dict[str, Any] = {
        "module_a_variants": variant_res,
        "module_b_singlecell": sc_res,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "leakage_study_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        generate_leakage_inflation_svg(results, out_path / "leakage_inflation.svg")
        generate_conformal_calibration_svg(results, out_path / "conformal_calibration.svg")

    return results


def generate_leakage_inflation_svg(results: dict[str, Any], out_path: str | Path) -> Path:
    """Render a clean dual-panel SVG comparing naive leaky vs biological-disjoint metrics."""
    mod_a = results["module_a_variants"]
    mod_b = results["module_b_singlecell"]

    a_naive_auc = mod_a["naive_random_split"]["auroc"]
    a_disj_auc = mod_a["gene_family_disjoint_split"]["auroc"]
    a_naive_pr = mod_a["naive_random_split"]["auprc"]
    a_disj_pr = mod_a["gene_family_disjoint_split"]["auprc"]
    a_delta = mod_a["leakage_inflation"]["auroc_delta"]

    b_naive_auc = mod_b["naive_cell_split_leaky"]["cell_level_auroc"]
    b_disj_cell_auc = mod_b["donor_disjoint_cell_level"]["cell_level_auroc"]
    b_disj_pb_auc = mod_b["donor_disjoint_pseudobulk"]["auroc"]
    b_delta = mod_b["leakage_inflation"]["cell_auroc_delta"]
    b_donor_id_acc = mod_b["batch_confounding"]["donor_identifiability_acc"]

    # Map [0.5, 1.0] metric scale to bar height [0, 170]
    def _bar(val: float, x: float, w: float, base_y: float = 250.0, max_h: float = 170.0) -> tuple[float, float]:
        norm = max(0.0, min(1.0, (val - 0.50) / 0.50))
        h = norm * max_h
        return base_y - h, h

    bars_a = [
        ("Naive Random", a_naive_auc, "#e11d48", 75),
        ("Family-Disjoint", a_disj_auc, "#0284c7", 155),
        ("Naive AUPRC", a_naive_pr, "#fb7185", 245),
        ("Disjoint AUPRC", a_disj_pr, "#38bdf8", 325),
    ]
    bars_b = [
        ("Leaky Cell Split", b_naive_auc, "#e11d48", 495),
        ("Disjoint Cell", b_disj_cell_auc, "#f59e0b", 585),
        ("Disjoint Pseudobulk", b_disj_pb_auc, "#059669", 675),
        ("Donor Probe Acc", b_donor_id_acc, "#7c3aed", 765),
    ]

    lines: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 340" width="880" height="340" font-family="Inter,Segoe UI,Arial,sans-serif">',
        '  <rect width="880" height="340" fill="#0f172a" rx="12"/>',
        '  <text x="440" y="30" text-anchor="middle" fill="#f8fafc" font-size="16" font-weight="700">Biological Leakage Quantification: Naive Random vs. Strict Disjoint Splits</text>',
        '  <rect x="24" y="48" width="404" height="270" fill="#1e293b" rx="8" stroke="#334155"/>',
        '  <rect x="452" y="48" width="404" height="270" fill="#1e293b" rx="8" stroke="#334155"/>',
        f'  <text x="226" y="70" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="600">Module A: ClinVar Missense (AUROC Inflation: +{a_delta:.3f})</text>',
        f'  <text x="654" y="70" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="600">Module B: Multi-Donor PBMC (Cell AUROC Drop: -{b_delta:.3f})</text>',
    ]

    # Gridlines for both panels
    for tick in (0.50, 0.65, 0.80, 0.95, 1.00):
        y_pos, _ = _bar(tick, 0, 0)
        lines.append(f'  <line x1="56" y1="{y_pos:.1f}" x2="408" y2="{y_pos:.1f}" stroke="#334155" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="50" y="{y_pos + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{tick:.2f}</text>')
        lines.append(f'  <line x1="484" y1="{y_pos:.1f}" x2="836" y2="{y_pos:.1f}" stroke="#334155" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="478" y="{y_pos + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{tick:.2f}</text>')

    for label, val, color, x in bars_a + bars_b:
        y, h = _bar(val, x, 56)
        lines.append(f'  <rect x="{x}" y="{y:.1f}" width="56" height="{h:.1f}" fill="{color}" rx="4"/>')
        lines.append(f'  <text x="{x + 28}" y="{y - 6:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700">{val:.3f}</text>')
        lines.append(f'  <text x="{x + 28}" y="272" text-anchor="middle" fill="#cbd5e1" font-size="10">{label}</text>')

    lines.append('  <text x="226" y="302" text-anchor="middle" fill="#94a3b8" font-size="10">Gene-family-disjoint split blocks per-gene ClinVar prior memorization</text>')
    lines.append('  <text x="654" y="302" text-anchor="middle" fill="#94a3b8" font-size="10">Pseudobulk denoising recovers interferon signal without donor cheating</text>')
    lines.append("</svg>")

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def generate_conformal_calibration_svg(results: dict[str, Any], out_path: str | Path) -> Path:
    """Render a dual-panel SVG of OOF probability calibration and Mondrian VUS triage."""
    disj = results["module_a_variants"]["gene_family_disjoint_split"]
    bins = disj["calibration_bins"]
    cov = disj["conformal"]
    ece = disj["ece"]

    lines: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 340" width="880" height="340" font-family="Inter,Segoe UI,Arial,sans-serif">',
        '  <rect width="880" height="340" fill="#0f172a" rx="12"/>',
        '  <text x="440" y="30" text-anchor="middle" fill="#f8fafc" font-size="16" font-weight="700">Gene-Family-Disjoint Calibration &amp; Mondrian Conformal VUS Triage</text>',
        '  <rect x="24" y="48" width="404" height="270" fill="#1e293b" rx="8" stroke="#334155"/>',
        '  <rect x="452" y="48" width="404" height="270" fill="#1e293b" rx="8" stroke="#334155"/>',
        f'  <text x="226" y="70" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="600">Reliability Diagram (Disjoint OOF ECE = {ece:.4f})</text>',
        '  <text x="654" y="70" text-anchor="middle" fill="#e2e8f0" font-size="13" font-weight="600">Mondrian Coverage &amp; ACMG Triage Rates</text>',
    ]

    # Left panel: plot box x in [80, 380], y in [90, 260]
    px0, px1 = 80.0, 380.0
    py0, py1 = 260.0, 90.0
    lines.append(f'  <line x1="{px0}" y1="{py0}" x2="{px1}" y2="{py1}" stroke="#64748b" stroke-dasharray="4,4"/>')
    for t in (0.0, 0.25, 0.50, 0.75, 1.00):
        tx = px0 + t * (px1 - px0)
        ty = py0 - t * (py0 - py1)
        lines.append(f'  <line x1="{px0}" y1="{ty:.1f}" x2="{px1}" y2="{ty:.1f}" stroke="#334155" stroke-width="0.7"/>')
        lines.append(f'  <text x="{px0 - 8}" y="{ty + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{t:.2f}</text>')
        lines.append(f'  <text x="{tx:.1f}" y="{py0 + 15}" text-anchor="middle" fill="#94a3b8" font-size="10">{t:.2f}</text>')

    pts = []
    for b in bins:
        bx = px0 + b["mean_pred"] * (px1 - px0)
        by = py0 - b["empirical_pos"] * (py0 - py1)
        pts.append(f"{bx:.1f},{by:.1f}")
    if pts:
        lines.append(f'  <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{" ".join(pts)}"/>')
    for b in bins:
        bx = px0 + b["mean_pred"] * (px1 - px0)
        by = py0 - b["empirical_pos"] * (py0 - py1)
        lines.append(f'  <circle cx="{bx:.1f}" cy="{by:.1f}" r="4.5" fill="#0ea5e9" stroke="#f8fafc" stroke-width="1.2"/>')

    lines.append('  <text x="230" y="295" text-anchor="middle" fill="#94a3b8" font-size="10">Mean Predicted Pathogenic Probability (Dashed = Ideal y=x)</text>')

    # Right panel: horizontal bars for Coverage & Triage Rates
    right_items = [
        ("Pathogenic Coverage", cov["pathogenic_coverage"], "#10b981"),
        ("Benign Coverage", cov["benign_coverage"], "#38bdf8"),
        ("Singleton Accuracy", cov["singleton_accuracy"], "#8b5cf6"),
        ("Likely Pathogenic Rate", cov["likely_pathogenic_rate"], "#f43f5e"),
        ("Likely Benign Rate", cov["likely_benign_rate"], "#0ea5e9"),
        ("Abstain / VUS Review", cov["vus_abstain_rate"], "#f59e0b"),
    ]
    rx0, rw = 605.0, 200.0
    for i, (lbl, val, col) in enumerate(right_items):
        ry = 98 + i * 32
        bw = max(2.0, min(1.0, val) * rw)
        lines.append(f'  <text x="{rx0 - 8}" y="{ry + 13}" text-anchor="end" fill="#cbd5e1" font-size="11">{lbl}</text>')
        lines.append(f'  <rect x="{rx0}" y="{ry}" width="{rw}" height="18" fill="#0f172a" rx="4"/>')
        lines.append(f'  <rect x="{rx0}" y="{ry}" width="{bw:.1f}" height="18" fill="{col}" rx="4"/>')
        lines.append(f'  <text x="{rx0 + rw + 8}" y="{ry + 13}" fill="#f8fafc" font-size="11" font-weight="700">{val:.1%}</text>')

    # Target 95% line for first two coverage bars
    tx95 = rx0 + 0.95 * rw
    lines.append(f'  <line x1="{tx95:.1f}" y1="92" x2="{tx95:.1f}" y2="152" stroke="#f8fafc" stroke-dasharray="3,2" stroke-width="1.2"/>')
    lines.append('  <text x="654" y="302" text-anchor="middle" fill="#94a3b8" font-size="10">Dashed marker: 95% Pathogenic sensitivity target (alpha_path=0.05)</text>')
    lines.append("</svg>")

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target
