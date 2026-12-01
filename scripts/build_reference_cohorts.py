"""Generate deterministic reference cohorts for ClinVar missense and PBMC benchmarks."""

from __future__ import annotations

from pathlib import Path

from clingen_omics.variants.dataset import generate_missense_cohort


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    missense_df = generate_missense_cohort(variants_per_gene=20, seed=20260401)
    missense_path = data_dir / "clinvar_gnomad_missense_1200.csv"
    missense_df.to_csv(missense_path, index=False)
    print(
        f"Saved {len(missense_df)} missense variants across "
        f"{missense_df['gene_symbol'].nunique()} genes / "
        f"{missense_df['gene_family'].nunique()} families -> {missense_path}"
    )


if __name__ == "__main__":
    main()
