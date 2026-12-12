"""Real multi-donor human PBMC scRNA-seq cohort (NCBI GEO: GSE96583) & AnnData bridge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from clingen_omics._resources import data_path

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
    "MT-CO1", "MT-CO2", "MT-ND1", "MT-ND2", "MT-ND4", "MT-ATP6", "MT-CYB",
)

DEFAULT_PBMC_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "gse96583_real_pbmc.npz"
)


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
        obs_copy.index = (
            obs_copy["cell_id"].astype(str)
            if "cell_id" in obs_copy
            else obs_copy.index.astype(str)
        )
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


def save_pbmc_cohort(cohort: PBMCCohort, path: str | Path | None = None) -> Path:
    """Persist PBMC cohort deterministically to compact CSR `.npz`."""
    target = data_path(path, DEFAULT_PBMC_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    csr = sparse.csr_matrix(cohort.counts.astype(np.int32))
    csr.eliminate_zeros()

    payload: dict[str, Any] = {
        "csr_data": np.clip(csr.data, 0, 65535).astype(np.uint16),
        "csr_indices": csr.indices.astype(np.uint16),
        "csr_indptr": csr.indptr.astype(np.int32),
        "shape": np.array(csr.shape, dtype=np.int32),
        "gene_names": cohort.gene_names.astype(str),
        "cell_id": cohort.obs["cell_id"].to_numpy().astype(str),
        "donor_id": cohort.obs["donor_id"].to_numpy().astype(str),
        "batch_id": cohort.obs["batch_id"].to_numpy().astype(str),
        "cell_type": cohort.obs["cell_type"].to_numpy().astype(str),
        "disease_status": cohort.obs["disease_status"].to_numpy().astype(np.int32),
    }
    for optional_col in ("sample_id", "condition"):
        if optional_col in cohort.obs.columns:
            payload[optional_col] = cohort.obs[optional_col].to_numpy().astype(str)
    for coord_col in ("tsne1", "tsne2"):
        if coord_col in cohort.obs.columns:
            payload[coord_col] = cohort.obs[coord_col].to_numpy().astype(np.float32)

    np.savez_compressed(target, **payload)
    return target


def load_pbmc_cohort(path: str | Path | None = None) -> PBMCCohort:
    """Load the 100% real human lupus PBMC cohort (NCBI GEO: GSE96583) from `.npz`."""
    target = data_path(path, DEFAULT_PBMC_PATH)
    if not target.exists():
        raise FileNotFoundError(
            f"Real PBMC cohort NPZ not found at {target}. Run scripts/fetch_real_gse96583.py."
        )
    with np.load(target, allow_pickle=False) as data:
        if "csr_data" in data:
            csr = sparse.csr_matrix(
                (data["csr_data"], data["csr_indices"], data["csr_indptr"]),
                shape=tuple(data["shape"].tolist()),
            )
            counts = csr.toarray().astype(np.int32)
        else:
            counts = np.asarray(data["counts"], dtype=np.int32)

        gene_names = np.asarray(data["gene_names"], dtype=str)
        obs_dict: dict[str, Any] = {
            "cell_id": np.asarray(data["cell_id"], dtype=str),
            "donor_id": np.asarray(data["donor_id"], dtype=str),
            "batch_id": np.asarray(data["batch_id"], dtype=str),
            "cell_type": np.asarray(data["cell_type"], dtype=str),
            "disease_status": np.asarray(data["disease_status"], dtype=np.int32),
        }
        if "sample_id" in data:
            obs_dict["sample_id"] = np.asarray(data["sample_id"], dtype=str)
        else:
            obs_dict["sample_id"] = obs_dict["donor_id"]
        if "condition" in data:
            obs_dict["condition"] = np.asarray(data["condition"], dtype=str)
        else:
            obs_dict["condition"] = np.where(
                obs_dict["disease_status"] == 1, "stim", "ctrl"
            )
        if "tsne1" in data and "tsne2" in data:
            obs_dict["tsne1"] = np.asarray(data["tsne1"], dtype=np.float32)
            obs_dict["tsne2"] = np.asarray(data["tsne2"], dtype=np.float32)

        obs = pd.DataFrame(obs_dict)
    return PBMCCohort(counts=counts, obs=obs, gene_names=gene_names)
