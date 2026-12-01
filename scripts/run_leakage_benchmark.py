"""Run the full Module A + Module B leakage study and generate JSON & SVG artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clingen_omics.benchmark import run_full_leakage_study


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    benchmarks_dir = repo_root / "benchmarks"
    results = run_full_leakage_study(output_dir=benchmarks_dir)

    ma = results["module_a_variants"]
    mb = results["module_b_singlecell"]
    print(f"Module A Naive AUROC={ma['naive_random_split']['auroc']:.4f}, "
          f"Disjoint AUROC={ma['gene_family_disjoint_split']['auroc']:.4f}, "
          f"PathCov={ma['gene_family_disjoint_split']['conformal']['pathogenic_coverage']:.4f}")
    print(f"Module B Leaky Cell AUROC={mb['naive_cell_split_leaky']['cell_level_auroc']:.4f}, "
          f"Disjoint Cell AUROC={mb['donor_disjoint_cell_level']['cell_level_auroc']:.4f}, "
          f"Disjoint Pseudobulk AUROC={mb['donor_disjoint_pseudobulk']['auroc']:.4f}")
    print(f"Artifacts written to {benchmarks_dir}")


if __name__ == "__main__":
    main()
