"""Command-line interface (`clingen`) for leakage-proof genomics benchmarks & clinical studio."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from clingen_omics.benchmark import (
    run_full_leakage_study,
    run_singlecell_benchmark,
    run_variant_benchmark,
)
from clingen_omics.singlecell.cohort import load_pbmc_cohort
from clingen_omics.variants.dataset import load_missense_cohort


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clingen",
        description="Leakage-proof clinical variant pathogenicity (ESM-2 650M + ClinGen SVI) and GSE96583 single-cell suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_var = sub.add_parser(
        "variant-bench",
        help="Run real ClinVar/ESM-2 650M leakage, ClinGen SVI & Mondrian conformal VUS benchmark.",
    )
    p_var.add_argument("--input", type=str, default=None, help="Optional missense cohort CSV path.")
    p_var.add_argument("--alpha-path", type=float, default=0.05, help="Pathogenic error rate alpha.")
    p_var.add_argument("--alpha-benign", type=float, default=0.08, help="Benign error rate alpha.")
    p_var.add_argument("--json", action="store_true", help="Emit JSON report.")

    p_sc = sub.add_parser(
        "sc-bench",
        help="Run real GSE96583 PBMC donor-disjoint pseudobulk vs leaky cell-split benchmark.",
    )
    p_sc.add_argument("--input", type=str, default=None, help="Optional PBMC cohort NPZ path.")
    p_sc.add_argument("--n-top-genes", type=int, default=150, help="Number of fold-isolated HVGs.")
    p_sc.add_argument("--json", action="store_true", help="Emit JSON report.")

    p_audit = sub.add_parser(
        "audit-leakage",
        help="Run full leakage audit across both modules and optionally export JSON/SVG charts.",
    )
    p_audit.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory to write leakage_study_results.json and SVG plots.",
    )
    p_audit.add_argument("--json", action="store_true", help="Emit JSON report.")

    p_serve = sub.add_parser(
        "serve",
        help="Launch the interactive Clinical Genomics & Single-Cell Studio FastAPI server.",
    )
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Bind host.")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "variant-bench":
        df = load_missense_cohort(args.input) if args.input else load_missense_cohort()
        res = run_variant_benchmark(
            df=df,
            alpha_path=args.alpha_path,
            alpha_benign=args.alpha_benign,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            nt = res["naive_random_tabular_constraint"]
            dt = res["paralog_disjoint_tabular_constraint"]
            zs = res["zero_shot_esm2_650m"]
            d_res = res["gene_family_disjoint_split"]
            cov = d_res["conformal"]
            svi = d_res["clinvar_svi"]
            print("=== Module A: Real ClinVar + UniProt + ESM-2 650M Benchmark ===")
            print(f"Cohort: {res['n_variants']} real variants | {res['n_genes']} genes | {res['n_families']} paralog families")
            print(f"Naive Tabular+Constraint : AUROC={nt['auroc']:.4f}  AUPRC={nt['auprc']:.4f}")
            print(f"Disjoint Tabular+Constr. : AUROC={dt['auroc']:.4f}  AUPRC={dt['auprc']:.4f}  (Leakage: +{res['leakage_inflation']['tabular_constraint_auroc_delta']:.4f})")
            print(f"Zero-Shot ESM-2 650M dLLR: AUROC={zs['raw_auroc']:.4f}  AUPRC={zs['raw_auprc']:.4f}")
            print(f"Disjoint ESM-2+Biophys   : AUROC={d_res['auroc']:.4f}  AUPRC={d_res['auprc']:.4f}  ECE={d_res['ece']:.4f}")
            print(
                f"Mondrian & ClinGen SVI   : PathCov={cov['pathogenic_coverage']:.3f}  "
                f"BenCov={cov['benign_coverage']:.3f}  SingAcc={cov['singleton_accuracy']:.3f}  "
                f"PP3={svi['pp3_assigned_rate']:.3f}  BP4={svi['bp4_assigned_rate']:.3f}"
            )
        return 0

    if args.command == "sc-bench":
        cohort = load_pbmc_cohort(args.input) if args.input else load_pbmc_cohort()
        res = run_singlecell_benchmark(cohort=cohort, n_top_genes=args.n_top_genes)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            bc = res["batch_confounding"]
            nl = res["naive_cell_split_leaky"]
            dc = res["donor_disjoint_cell_level"]
            dp = res["donor_disjoint_pseudobulk"]
            print("=== Module B: Real GSE96583 Human PBMC Single-Cell Benchmark ===")
            print(
                f"Cohort: {res['n_donors']} donors ({res['n_samples']} paired) | {res['qc_summary']['n_cells_kept']}/"
                f"{res['qc_summary']['n_cells_raw']} QC cells | {res['n_top_hvgs']} fold-isolated HVGs"
            )
            print(
                f"Donor Batch Confounding  : DonorProbeAcc={bc['donor_identifiability_acc']:.4f}  "
                f"Donor/Disease R2 Ratio={bc['donor_to_disease_variance_ratio']:.2f}x"
            )
            print(f"Naive Cell Split (Leaky) : CellAUROC={nl['cell_level_auroc']:.4f}  CellAcc={nl['cell_level_accuracy']:.4f}")
            print(f"Donor-Disjoint Cell      : CellAUROC={dc['cell_level_auroc']:.4f}  CellAcc={dc['cell_level_accuracy']:.4f}")
            print(f"Donor-Disjoint Pseudobulk: DonorAUROC={dp['auroc']:.4f}  DonorAcc={dp['accuracy']:.4f}  AUPRC={dp['auprc']:.4f}")
            top_g = ", ".join(f"{m['gene']}({m['top_celltype_context']})" for m in res["top_disease_markers"][:5])
            print(f"Top Disease Markers      : {top_g}")
        return 0

    if args.command == "audit-leakage":
        out_dir = Path(args.output_dir) if args.output_dir else None
        res = run_full_leakage_study(output_dir=out_dir)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            ma = res["module_a_variants"]
            mb = res["module_b_singlecell"]
            print("=== clingen-omics v2.0 Zero-Leakage Audit Summary ===")
            print(
                f"[Module A] Tabular Naive AUROC={ma['naive_random_tabular_constraint']['auroc']:.4f} -> "
                f"Disjoint Tabular={ma['paralog_disjoint_tabular_constraint']['auroc']:.4f} | "
                f"Disjoint ESM-2+Biophys={ma['gene_family_disjoint_split']['auroc']:.4f}"
            )
            print(
                f"[Module B] GSE96583 Disjoint Cell AUROC={mb['donor_disjoint_cell_level']['cell_level_auroc']:.4f} | "
                f"Pseudobulk AUROC={mb['donor_disjoint_pseudobulk']['auroc']:.4f}"
            )
            if out_dir is not None:
                print(f"Artifacts exported to: {out_dir}")
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run("clingen_omics.api:app", host=args.host, port=args.port, reload=False)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
