"""Generate deterministic reference cohorts for ClinVar missense and PBMC benchmarks."""

from __future__ import annotations

from pathlib import Path

from clingen_omics.singlecell.cohort import generate_pbmc_cohort, save_pbmc_cohort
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

    pbmc_cohort = generate_pbmc_cohort(n_donors=24, cells_per_donor=100, n_genes=600, seed=20260402)
    pbmc_path = save_pbmc_cohort(pbmc_cohort, data_dir / "pbmc_multidonor_24d.npz")
    print(
        f"Saved {pbmc_cohort.n_cells} PBMC cells x {pbmc_cohort.n_genes} genes across "
        f"{pbmc_cohort.obs['donor_id'].nunique()} donors -> {pbmc_path}"
    )


if __name__ == "__main__":
    main()
