"""Harvest 100% real human lupus PBMC scRNA-seq cohort (NCBI GEO: GSE96583).

Downloads GSE96583 batch 2 metadata, gene symbols, and GSM2560248 (ctrl) /
GSM2560249 (IFN-beta stim) sparse UMI matrices into a temporary directory,
keeps verified singlet cells across all 8 human donors x 2 conditions (16 paired
samples), selects top expressed real HGNC genes (retaining canonical interferon,
lineage marker, and mitochondrial genes), stores compact sparse CSR + real
t-SNE coordinates in `data/gse96583_real_pbmc.npz` (< 1.6 MiB), and deletes
the temporary download folder.
"""

from __future__ import annotations

import gzip
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io as sp_io
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMP_DIR = Path(tempfile.gettempdir()) / "gse96583_dl"
OUT_NPZ = REPO_ROOT / "data" / "gse96583_real_pbmc.npz"

GSE_FILES: dict[str, str] = {
    "tsne.tsv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_batch2.total.tsne.df.tsv.gz",
    "genes.tsv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_batch2.genes.tsv.gz",
    "ctrl.mtx.gz": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560248/suppl/GSM2560248_2.1.mtx.gz",
    "ctrl_barcodes.tsv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560248/suppl/GSM2560248_barcodes.tsv.gz",
    "stim.mtx.gz": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560249/suppl/GSM2560249_2.2.mtx.gz",
    "stim_barcodes.tsv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2560nnn/GSM2560249/suppl/GSM2560249_barcodes.tsv.gz",
}

CELL_MAP: dict[str, str] = {
    "CD4 T cells": "CD4_T",
    "CD8 T cells": "CD8_T",
    "CD14+ Monocytes": "CD14_Mono",
    "B cells": "B_cell",
    "NK cells": "NK",
}

PRIORITY_GENES: set[str] = {
    "ISG15", "IFI6", "IFIT1", "IFIT3", "CXCL10", "STAT1",
    "MX1", "OAS1", "IRF7", "IFI44L", "GBP1", "RSAD2",
    "CD3D", "CD3E", "IL7R", "CCR7", "LEF1", "TCF7",
    "CD8A", "CD8B", "GZMB", "PRF1", "GZMK", "CCL5",
    "CD14", "LYZ", "S100A8", "S100A9", "FCN1", "VCAN",
    "MS4A1", "CD79A", "CD79B", "HLA-DRA", "BANK1", "PAX5",
    "GNLY", "NKG7", "NCAM1", "KLRD1", "FCGR3A",
    "MT-CO1", "MT-CO2", "MT-ND1", "MT-ND2", "MT-ND4", "MT-ATP6", "MT-CYB",
}


def _download_all() -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in GSE_FILES.items():
        dest = TEMP_DIR / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  Using cached {fname} ({dest.stat().st_size / 1024:.1f} KiB)")
            continue
        print(f"  Downloading {fname}...")
        urllib.request.urlretrieve(url, dest)
        print(f"    -> {dest.stat().st_size / 1024:.1f} KiB")


def _read_lines_gz(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


def _load_mtx_csr(mtx_path: Path) -> sparse.csr_matrix:
    with gzip.open(mtx_path, "rb") as fh:
        mat = sp_io.mmread(fh)
    # 10x MTX is (n_genes, n_cells) -> transpose to (n_cells, n_genes)
    return mat.T.tocsr()


def main() -> None:
    print("Stage 1/3: Fetching NCBI GEO GSE96583 batch 2 PBMC data...")
    _download_all()

    tsne_df = pd.read_csv(TEMP_DIR / "tsne.tsv.gz", sep="\t")
    tsne_df.index.name = "barcode"
    tsne_df = tsne_df.reset_index()

    genes_raw = _read_lines_gz(TEMP_DIR / "genes.tsv.gz")
    raw_gene_symbols = [line.split("\t")[1] if "\t" in line else line for line in genes_raw]

    ctrl_barcodes = _read_lines_gz(TEMP_DIR / "ctrl_barcodes.tsv.gz")
    stim_barcodes = _read_lines_gz(TEMP_DIR / "stim_barcodes.tsv.gz")
    ctrl_idx_map = {bc: i for i, bc in enumerate(ctrl_barcodes)}
    stim_idx_map = {bc: i for i, bc in enumerate(stim_barcodes)}

    # Keep verified singlet cells across the 5 canonical PBMC lineages
    singlets = tsne_df[
        (tsne_df["multiplets"] == "singlet") & (tsne_df["cell"].isin(CELL_MAP))
    ].copy()
    singlets["cell_type"] = singlets["cell"].map(CELL_MAP)
    singlets["donor_id"] = singlets["ind"].astype(str)
    singlets["condition"] = singlets["stim"].astype(str)
    singlets["disease_status"] = (singlets["condition"] == "stim").astype(np.int32)
    singlets["sample_id"] = singlets["donor_id"] + "_" + singlets["condition"]

    # Map each singlet to its row index in ctrl or stim MTX
    def _mtx_row(row: pd.Series) -> int:
        bc = str(row["barcode"])
        if row["condition"] == "ctrl":
            return ctrl_idx_map.get(bc, -1)
        return stim_idx_map.get(bc, -1)

    singlets["mtx_row"] = singlets.apply(_mtx_row, axis=1)
    singlets = singlets[singlets["mtx_row"] >= 0].reset_index(drop=True)
    print(f"  Verified singlets matched to MTX: {len(singlets)} across {singlets['donor_id'].nunique()} donors")

    # Stratified sample: 175 cells per (donor, condition) => 2,800 real cells total
    rng = np.random.default_rng(20261201)
    target_per_sample = 175
    sampled_parts: list[pd.DataFrame] = []
    for (_donor, _cond), grp in singlets.groupby(["donor_id", "condition"], sort=True):
        n_avail = len(grp)
        n_take = min(target_per_sample, n_avail)
        # Proportional stratification by cell_type with minimum representation
        ct_counts = grp["cell_type"].value_counts()
        chosen_idx: list[int] = []
        for ct, cnt in ct_counts.items():
            sub = grp[grp["cell_type"] == ct]
            alloc = max(min(cnt, 4), int(round(n_take * (cnt / n_avail))))
            alloc = min(alloc, len(sub))
            pick = rng.choice(sub.index.to_numpy(), size=alloc, replace=False)
            chosen_idx.extend(pick.tolist())
        # Adjust to exact n_take
        if len(chosen_idx) > n_take:
            chosen_idx = rng.choice(np.array(chosen_idx), size=n_take, replace=False).tolist()
        elif len(chosen_idx) < n_take:
            rem = np.setdiff1d(grp.index.to_numpy(), np.array(chosen_idx))
            extra = rng.choice(rem, size=min(len(rem), n_take - len(chosen_idx)), replace=False)
            chosen_idx.extend(extra.tolist())
        sampled_parts.append(grp.loc[chosen_idx])

    sampled = pd.concat(sampled_parts, ignore_index=True)
    sampled = sampled.sort_values(["donor_id", "condition", "cell_type", "barcode"]).reset_index(drop=True)
    print(f"  Stratified real cohort: {len(sampled)} cells across {sampled['sample_id'].nunique()} (donor, condition) samples")

    print("Stage 2/3: Extracting sparse CSR count matrix for sampled cells...")
    ctrl_csr = _load_mtx_csr(TEMP_DIR / "ctrl.mtx.gz")
    stim_csr = _load_mtx_csr(TEMP_DIR / "stim.mtx.gz")

    ctrl_mask = (sampled["condition"] == "ctrl").to_numpy()
    stim_mask = ~ctrl_mask
    ctrl_rows = sampled.loc[ctrl_mask, "mtx_row"].to_numpy(dtype=int)
    stim_rows = sampled.loc[stim_mask, "mtx_row"].to_numpy(dtype=int)

    # Assemble combined CSR matrix in `sampled` row order
    sub_ctrl = ctrl_csr[ctrl_rows]
    sub_stim = stim_csr[stim_rows]
    full_rows = [None] * len(sampled)
    c_pos = np.where(ctrl_mask)[0]
    s_pos = np.where(stim_mask)[0]
    for i, r_idx in enumerate(c_pos):
        full_rows[r_idx] = sub_ctrl[i]
    for i, r_idx in enumerate(s_pos):
        full_rows[r_idx] = sub_stim[i]
    X_sampled = sparse.vstack(full_rows, format="csr")

    # Deduplicate gene symbols (keep first occurrence with highest total counts)
    gene_totals = np.asarray(X_sampled.sum(axis=0)).ravel()
    seen_sym: dict[str, int] = {}
    for g_idx, sym in enumerate(raw_gene_symbols):
        sym_clean = str(sym).strip()
        if not sym_clean:
            continue
        if sym_clean not in seen_sym or gene_totals[g_idx] > gene_totals[seen_sym[sym_clean]]:
            seen_sym[sym_clean] = g_idx

    unique_gene_idx = np.array(sorted(seen_sym.values()), dtype=int)
    unique_gene_syms = np.array([raw_gene_symbols[i] for i in unique_gene_idx], dtype=str)
    X_uniq = X_sampled[:, unique_gene_idx].tocsr()

    # Select top ~1,100 expressed genes while preserving all PRIORITY_GENES present
    totals_u = np.asarray(X_uniq.sum(axis=0)).ravel()
    priority_mask = np.isin(unique_gene_syms, list(PRIORITY_GENES))
    n_target_genes = 1100
    n_priority = int(np.sum(priority_mask))
    non_prio_idx = np.where(~priority_mask)[0]
    top_non_prio = non_prio_idx[np.argsort(totals_u[non_prio_idx])[-(n_target_genes - n_priority):]]
    keep_gene_idx = np.sort(np.concatenate([np.where(priority_mask)[0], top_non_prio]))

    gene_names = unique_gene_syms[keep_gene_idx]
    X_final = X_uniq[:, keep_gene_idx].tocsr()
    X_final.sum_duplicates()
    X_final.eliminate_zeros()

    print(
        f"Stage 3/3: Saving compact CSR NPZ ({X_final.shape[0]} cells x {X_final.shape[1]} genes, "
        f"nnz={X_final.nnz})..."
    )
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        csr_data=np.clip(X_final.data, 0, 65535).astype(np.uint16),
        csr_indices=X_final.indices.astype(np.uint16),
        csr_indptr=X_final.indptr.astype(np.int32),
        shape=np.array(X_final.shape, dtype=np.int32),
        gene_names=gene_names.astype(str),
        cell_id=sampled["barcode"].to_numpy().astype(str),
        donor_id=sampled["donor_id"].to_numpy().astype(str),
        sample_id=sampled["sample_id"].to_numpy().astype(str),
        condition=sampled["condition"].to_numpy().astype(str),
        batch_id=("batch2_" + sampled["condition"]).to_numpy().astype(str),
        cell_type=sampled["cell_type"].to_numpy().astype(str),
        disease_status=sampled["disease_status"].to_numpy().astype(np.int32),
        tsne1=sampled["tsne1"].to_numpy().astype(np.float32),
        tsne2=sampled["tsne2"].to_numpy().astype(np.float32),
    )

    size_mib = OUT_NPZ.stat().st_size / (1024.0 * 1024.0)
    print(f"  Saved {OUT_NPZ} ({size_mib:.3f} MiB)")
    if size_mib >= 1.60:
        raise RuntimeError(f"Output NPZ {size_mib:.3f} MiB exceeds 1.60 MiB safety threshold!")

    # Clean up temporary download folder
    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    print(f"  Cleaned up temporary folder {TEMP_DIR}")


if __name__ == "__main__":
    main()
