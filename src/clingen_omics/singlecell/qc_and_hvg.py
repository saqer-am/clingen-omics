"""Single-cell QC filtering, log(CP10K) normalization, and fold-isolated HVG selection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_qc_metrics(
    counts: np.ndarray,
    gene_names: np.ndarray | list[str],
) -> pd.DataFrame:
    """Compute per-cell UMI count, detected genes, and mitochondrial read percentage."""
    X = np.asarray(counts, dtype=np.float64)
    genes = np.asarray(gene_names, dtype=str)
    if X.shape[1] != len(genes):
        raise ValueError(f"counts width ({X.shape[1]}) != len(gene_names) ({len(genes)}).")

    total_counts = np.sum(X, axis=1)
    n_genes_by_counts = np.sum(X > 0, axis=1)
    is_mt = np.char.startswith(np.char.upper(genes), "MT-")
    mt_counts = np.sum(X[:, is_mt], axis=1) if np.any(is_mt) else np.zeros(X.shape[0])
    pct_counts_mt = np.where(total_counts > 0, 100.0 * mt_counts / np.maximum(total_counts, 1.0), 100.0)

    return pd.DataFrame(
        {
            "n_genes_by_counts": n_genes_by_counts.astype(int),
            "total_counts": total_counts.astype(np.float64),
            "pct_counts_mt": pct_counts_mt.astype(np.float64),
        }
    )


def filter_qc_cells(
    counts: np.ndarray,
    obs: pd.DataFrame,
    gene_names: np.ndarray | list[str],
    min_genes: int = 80,
    min_counts: int = 300,
    max_pct_mt: float = 12.0,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, int]]:
    """Filter low-quality or stressed mitochondrial-outlier cells."""
    qc_df = compute_qc_metrics(counts, gene_names)
    keep_mask = (
        (qc_df["n_genes_by_counts"].to_numpy() >= min_genes)
        & (qc_df["total_counts"].to_numpy() >= min_counts)
        & (qc_df["pct_counts_mt"].to_numpy() <= max_pct_mt)
    )
    obs_filtered = obs.loc[keep_mask].reset_index(drop=True).copy()
    qc_kept = qc_df.loc[keep_mask].reset_index(drop=True)
    for col in ("n_genes_by_counts", "total_counts", "pct_counts_mt"):
        obs_filtered[col] = qc_kept[col]

    summary = {
        "n_cells_raw": int(counts.shape[0]),
        "n_cells_kept": int(np.sum(keep_mask)),
        "n_cells_removed": int(counts.shape[0] - np.sum(keep_mask)),
    }
    return counts[keep_mask], obs_filtered, summary


def normalize_log_cp10k(
    counts: np.ndarray,
    target_sum: float = 1e4,
) -> np.ndarray:
    """Library-size normalize counts to `target_sum` per cell and apply `log1p`."""
    X = np.asarray(counts, dtype=np.float64)
    lib_sizes = np.sum(X, axis=1, keepdims=True)
    scale = np.where(lib_sizes > 0, target_sum / np.maximum(lib_sizes, 1.0), 0.0)
    return np.log1p(X * scale)


def _rank_hvgs_by_binned_dispersion(
    norm_counts: np.ndarray,
    gene_names: np.ndarray | list[str],
    n_top_genes: int = 150,
    n_bins: int = 20,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Compute standardized dispersion within expression bins (Seurat/Scanpy style)."""
    X = np.asarray(norm_counts, dtype=np.float64)
    genes = np.asarray(gene_names, dtype=str)
    n_genes = X.shape[1]
    if n_top_genes <= 0 or n_top_genes > n_genes:
        raise ValueError(f"n_top_genes must be in [1, {n_genes}], got {n_top_genes}.")

    means = np.mean(X, axis=0)
    vars_ = np.var(X, axis=0, ddof=1) if X.shape[0] > 1 else np.zeros(n_genes)
    dispersion = np.where(means > 1e-8, vars_ / np.maximum(means, 1e-8), 0.0)
    log_disp = np.log1p(np.maximum(dispersion, 0.0))

    # Bin genes by mean expression to decouple variance from mean abundance
    if np.allclose(means, means[0]):
        bin_ids = np.zeros(n_genes, dtype=int)
    else:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(means, quantiles))
        bin_ids = np.digitize(means, edges[1:-1], right=True)

    disp_norm = np.zeros(n_genes, dtype=np.float64)
    for b in np.unique(bin_ids):
        mask = bin_ids == b
        vals = log_disp[mask]
        if len(vals) <= 1:
            disp_norm[mask] = 0.0
            continue
        mu_b = float(np.mean(vals))
        sd_b = float(np.std(vals, ddof=1))
        disp_norm[mask] = (vals - mu_b) / sd_b if sd_b > 1e-12 else 0.0

    # Deterministic tie-breaking via stable sort on (-disp_norm, gene_index)
    order = np.lexsort((np.arange(n_genes), -disp_norm))
    top_indices = np.sort(order[:n_top_genes])
    top_names = [str(genes[i]) for i in top_indices]

    disp_df = pd.DataFrame(
        {
            "gene": genes,
            "mean": means,
            "dispersion": dispersion,
            "dispersion_norm": disp_norm,
            "highly_variable": np.isin(np.arange(n_genes), top_indices),
        }
    )
    return top_indices, top_names, disp_df


def select_hvgs_train_only(
    norm_counts_train: np.ndarray,
    gene_names: np.ndarray | list[str],
    n_top_genes: int = 150,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Select highly variable genes strictly from training-fold cells only.

    Never sees held-out validation/test donors, preventing distribution leakage.
    """
    return _rank_hvgs_by_binned_dispersion(
        norm_counts_train, gene_names=gene_names, n_top_genes=n_top_genes
    )


def select_hvgs_global_leaky(
    norm_counts_all: np.ndarray,
    gene_names: np.ndarray | list[str],
    n_top_genes: int = 150,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """ANTI-PATTERN: Select HVGs globally across train + test cells prior to CV split.

    Retained strictly for the leakage quantification benchmark to measure how
    pre-split feature selection leaks held-out donor variance.
    """
    return _rank_hvgs_by_binned_dispersion(
        norm_counts_all, gene_names=gene_names, n_top_genes=n_top_genes
    )
