"""Multi-donor PBMC scRNA-seq cohort generator, NPZ I/O, and optional AnnData bridge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CELL_TYPES: tuple[str, ...] = ("CD4_T", "CD8_T", "CD14_Mono", "B_cell", "NK")

CELL_TYPE_MARKERS: dict[str, tuple[str, ...]] = {
    "CD4_T": ("CD3D", "CD3E", "IL7R", "CCR7", "LEF1", "TCF7"),
    "CD8_T": ("CD8A", "CD8B", "GZMB", "PRF1", "GZMK", "CCL5"),
    "CD14_Mono": ("CD14", "LYZ", "S100A8", "S100A9", "FCN1", "VCAN"),
    "B_cell": ("MS4A1", "CD79A", "CD79B", "HLA-DRA", "BANK1", "PAX5"),
    "NK": ("GNLY", "NKG7", "NCAM1", "KLRD1", "PRF1", "FCGR3A"),
}

INTERFERON_GENES: tuple[str, ...] = (
    "ISG15", "IFI6", "IFIT1", "IFIT3", "CXCL10", "STAT1",
    "MX1", "OAS1", "IRF7", "IFI44L", "GBP1", "RSAD2",
)

MITO_GENES: tuple[str, ...] = (
    "MT-CO1", "MT-CO2", "MT-ND1", "MT-ND2", "MT-ND4", "MT-ATP6", "MT-CYB", "MT-RNR2",
)

DEFAULT_PBMC_PATH = Path(__file__).resolve().parents[3] / "data" / "pbmc_multidonor_24d.npz"


@dataclass
class PBMCCohort:
    """In-memory single-cell PBMC RNA-seq container backed by NumPy/Pandas.

    Provides optional `.to_anndata()` / `.from_anndata()` bridge methods when
    `anndata` is installed while remaining 100% functional on pure NumPy/SciPy.
    """

    counts: np.ndarray
    obs: pd.DataFrame
    gene_names: np.ndarray

    @property
    def n_cells(self) -> int:
        return int(self.counts.shape[0])

    @property
    def n_genes(self) -> int:
        return int(self.counts.shape[1])

    def to_anndata(self) -> Any:
        """Convert cohort to an `anndata.AnnData` object (requires optional `anndata`)."""
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError(
                "Optional dependency 'anndata' is not installed. "
                "Install with `pip install clingen-omics[anndata]` to export AnnData."
            ) from exc

        var = pd.DataFrame(index=pd.Index(self.gene_names.astype(str), name="gene_symbol"))
        obs_copy = self.obs.copy()
        obs_copy.index = obs_copy["cell_id"].astype(str) if "cell_id" in obs_copy else obs_copy.index.astype(str)
        return ad.AnnData(X=self.counts.astype(np.float32), obs=obs_copy, var=var)

    @classmethod
    def from_anndata(cls, adata: Any) -> "PBMCCohort":
        """Construct a `PBMCCohort` from an `anndata.AnnData` object."""
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        obs = adata.obs.reset_index(drop=True)
        gene_names = np.asarray(adata.var_names.astype(str))
        return cls(counts=np.asarray(X, dtype=np.int32), obs=obs, gene_names=gene_names)

    @classmethod
    def from_h5ad(cls, path: str | Path) -> "PBMCCohort":
        """Load a cohort from an `.h5ad` file (requires optional `anndata`)."""
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError(
                "Optional dependency 'anndata' is not installed for .h5ad loading."
            ) from exc
        return cls.from_anndata(ad.read_h5ad(str(path)))


def _build_gene_panel(n_genes: int = 600) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        if name not in seen:
            seen.add(name)
            ordered.append(name)

    for g in INTERFERON_GENES:
        _add(g)
    for genes in CELL_TYPE_MARKERS.values():
        for g in genes:
            _add(g)
    for g in MITO_GENES:
        _add(g)

    idx = 1
    while len(ordered) < n_genes:
        _add(f"GENE_{idx:04d}")
        idx += 1
    return ordered[:n_genes]


def generate_pbmc_cohort(
    n_donors: int = 24,
    cells_per_donor: int = 100,
    n_genes: int = 600,
    seed: int = 20260402,
) -> PBMCCohort:
    """Generate a realistic 24-donor PBMC scRNA-seq cohort (2,400 cells x 600 genes).

    Models:
      1. Donor-specific technical/biological batch offsets across broad genes,
         making cell-level random splits vulnerable to donor fingerprinting.
      2. Canonical PBMC cell-type expression programs across 5 immune lineages.
      3. Interferon/inflammatory disease signature (`ISG15`, `IFI6`, `IFIT1`,
         `CXCL10`, `STAT1`, `MX1`, etc.) enriched in `CD14_Mono` and `CD4_T`.
      4. Realistic low-quality / high-mitochondrial cells (~3%) filtered by QC.
    """
    if n_donors % 2 != 0:
        raise ValueError(f"n_donors must be even for balanced disease/healthy cohorts, got {n_donors}.")
    rng = np.random.default_rng(seed)
    gene_names = np.array(_build_gene_panel(n_genes), dtype=str)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    # Base mean log-expression per gene
    base_mu = rng.uniform(0.15, 1.35, size=n_genes)
    # Slightly higher baseline for canonical markers and housekeeping genes
    for g in MITO_GENES:
        base_mu[gene_to_idx[g]] = 1.6
    for g in INTERFERON_GENES:
        base_mu[gene_to_idx[g]] = 0.25

    # Donor-level batch signatures (distinct donor fingerprints across 85 batch-sensitive genes)
    batch_gene_indices = np.arange(len(INTERFERON_GENES) + 30, min(n_genes, len(INTERFERON_GENES) + 115))
    donor_labels = np.array([1] * (n_donors // 2) + [0] * (n_donors // 2), dtype=int)
    rng.shuffle(donor_labels)

    # Low-rank + sparse donor offsets so each donor has a strong unique technical signature
    donor_latent = rng.normal(0.0, 1.0, size=(n_donors, 6))
    gene_batch_loadings = rng.normal(0.0, 0.55, size=(6, len(batch_gene_indices)))
    donor_batch_matrix = donor_latent @ gene_batch_loadings

    # Donor-level disease penetrance (with realistic inter-donor clinical heterogeneity)
    donor_disease_strength = np.where(
        donor_labels == 1,
        rng.uniform(0.45, 1.55, size=n_donors),
        rng.uniform(0.00, 0.48, size=n_donors),
    )

    n_total_cells = n_donors * cells_per_donor
    counts = np.zeros((n_total_cells, n_genes), dtype=np.int32)
    obs_records: list[dict[str, object]] = []

    cell_type_probs = np.array([0.30, 0.20, 0.22, 0.15, 0.13])
    row_ptr = 0

    for d_idx in range(n_donors):
        donor_id = f"DONOR_{d_idx + 1:02d}"
        disease = int(donor_labels[d_idx])
        batch_id = f"BATCH_{(d_idx % 4) + 1}"
        # Slight donor-specific cell-type proportion shift
        d_ct_probs = cell_type_probs + rng.normal(0.0, 0.02, size=len(CELL_TYPES))
        d_ct_probs = np.clip(d_ct_probs, 0.05, None)
        d_ct_probs /= d_ct_probs.sum()

        cell_types_d = rng.choice(CELL_TYPES, size=cells_per_donor, p=d_ct_probs)

        for c_local in range(cells_per_donor):
            ct = str(cell_types_d[c_local])
            log_rate = base_mu.copy()

            # Cell-type program
            for marker in CELL_TYPE_MARKERS[ct]:
                log_rate[gene_to_idx[marker]] += 2.35

            # Donor batch offset
            log_rate[batch_gene_indices] += donor_batch_matrix[d_idx]

            # Disease / interferon response (concentrated in CD14_Mono and CD4_T)
            if ct == "CD14_Mono":
                ct_ifn_mult = 1.65
            elif ct == "CD4_T":
                ct_ifn_mult = 1.25
            elif ct == "NK":
                ct_ifn_mult = 0.70
            else:
                ct_ifn_mult = 0.45

            ifn_effect = donor_disease_strength[d_idx] * ct_ifn_mult
            for g in INTERFERON_GENES:
                log_rate[gene_to_idx[g]] += ifn_effect

            # Inject ~3% low-quality / high-mitochondrial stressed cells for QC testing
            is_low_qc = rng.random() < 0.03
            lib_scale = rng.uniform(0.20, 0.35) if is_low_qc else rng.lognormal(mean=0.0, sigma=0.22)
            if is_low_qc:
                for g in MITO_GENES:
                    log_rate[gene_to_idx[g]] += 2.75
                # Dropout across non-mito genes
                non_mito = np.ones(n_genes, dtype=bool)
                for g in MITO_GENES:
                    non_mito[gene_to_idx[g]] = False
                log_rate[non_mito] -= 1.6

            lam = np.exp(np.clip(log_rate, -4.0, 5.5)) * lib_scale
            # Gamma-Poisson (Negative Binomial) overdispersed UMI counts
            gamma_rate = rng.gamma(shape=4.0, scale=lam / 4.0)
            cell_counts = rng.poisson(np.clip(gamma_rate, 0.0, 2000.0)).astype(np.int32)
            counts[row_ptr] = cell_counts

            obs_records.append(
                {
                    "cell_id": f"{donor_id}_C{c_local + 1:03d}",
                    "donor_id": donor_id,
                    "batch_id": batch_id,
                    "cell_type": ct,
                    "disease_status": disease,
                }
            )
            row_ptr += 1

    obs = pd.DataFrame(obs_records)
    return PBMCCohort(counts=counts, obs=obs, gene_names=gene_names)


def save_pbmc_cohort(cohort: PBMCCohort, path: str | Path | None = None) -> Path:
    """Persist PBMC cohort deterministically to compressed `.npz`."""
    target = Path(path) if path is not None else DEFAULT_PBMC_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        counts=cohort.counts.astype(np.int32),
        gene_names=cohort.gene_names.astype(str),
        cell_id=cohort.obs["cell_id"].to_numpy().astype(str),
        donor_id=cohort.obs["donor_id"].to_numpy().astype(str),
        batch_id=cohort.obs["batch_id"].to_numpy().astype(str),
        cell_type=cohort.obs["cell_type"].to_numpy().astype(str),
        disease_status=cohort.obs["disease_status"].to_numpy().astype(np.int32),
    )
    return target


def load_pbmc_cohort(path: str | Path | None = None) -> PBMCCohort:
    """Load the multi-donor PBMC cohort from `.npz`."""
    target = Path(path) if path is not None else DEFAULT_PBMC_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"PBMC cohort NPZ not found at {target}. Run scripts/build_reference_cohorts.py."
        )
    with np.load(target, allow_pickle=False) as data:
        counts = np.asarray(data["counts"], dtype=np.int32)
        gene_names = np.asarray(data["gene_names"], dtype=str)
        obs = pd.DataFrame(
            {
                "cell_id": np.asarray(data["cell_id"], dtype=str),
                "donor_id": np.asarray(data["donor_id"], dtype=str),
                "batch_id": np.asarray(data["batch_id"], dtype=str),
                "cell_type": np.asarray(data["cell_type"], dtype=str),
                "disease_status": np.asarray(data["disease_status"], dtype=np.int32),
            }
        )
    return PBMCCohort(counts=counts, obs=obs, gene_names=gene_names)
