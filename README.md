# clingen-omics v2.0

**Clinical Variant Pathogenicity Triage (`Meta ESM-2 650M` + ClinGen SVI + Mondrian Conformal) & `GSE96583` Single-Cell Genomics Studio**

[![CI](https://github.com/saqer-am/clingen-omics/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/saqer-am/clingen-omics/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/pytest-57%20tests-146c53?style=flat-square)](#testing--verification)
[![Variants](https://img.shields.io/badge/ClinVar%20%2B%20ESM--2%20650M-0.8891%20AUROC-0e6968?style=flat-square)](#empirical-leakage--calibration-study-100-real-data)
[![Single-Cell](https://img.shields.io/badge/GEO%20GSE96583-1.000%20Pseudobulk%20AUROC-2b58a6?style=flat-square)](#module-b-real-human-gse96583-pbmc-scrna-seq-8-donors-16-paired-samples-2783--2800-qc-cells-1100-genes)
[![License: MIT](https://img.shields.io/badge/License-MIT-1e293b?style=flat-square)](./LICENSE)

`clingen-omics` enforces **biological split firewalls** and **clinical calibration guarantees** across real human clinical genomics datasets, quantifying how naive random cross-validation inflates accuracy and demonstrating generalization across unseen paralog families and human donors:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/variant-studio-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="./docs/assets/variant-studio-light.png">
  <img alt="ClinGen-Omics v2.0 — TP53 20x393 ESM-2 Saturation Matrix and Variant Dossier" src="./docs/assets/variant-studio-dark.png" width="100%">
</picture>

<details>
<summary>Single-Cell PBMC IFN-β Atlas Preview (NCBI GEO: GSE96583)</summary>

![ClinGen-Omics v2.0 — GSE96583 Single-Cell PBMC t-SNE & Volcano Atlas](./docs/assets/singlecell-atlas-dark.png)

</details>

1. **Module A — Real ClinVar + UniProt + gnomAD v4 + Meta `ESM-2 650M` Variant Triage (`n = 1,840`, `45` genes, `15` paralog families) + Live Gene Lookup**:
   - Harvests sequence-verified germline missense variants from **NCBI ClinVar** paired with reviewed **UniProt** sequences/functional domains and **gnomAD v4** gene constraints (`LOEUF`, `pLI`, `mis_z`), plus live UniProt + ClinVar lookup (`GET /api/variants/live-gene/{gene}`) for any human gene.
   - Scores every variant (plus full `20×L` saturation mutagenesis landscapes for `TP53`, `GJB2`, and `PAH`) using **Meta `ESM-2 650M` (`facebook/esm2_t33_650M_UR50D`)** exact masked-marginal $\Delta\text{LLR}$ with sliding `1,022`-aa centered windows.
   - Calibrates out-of-fold probabilities to **ClinGen SVI `PP3/BP4` local Positive Likelihood Ratios** (Pejaver et al., *AJHG* 2022) and **Mondrian Split Conformal VUS prediction sets** (`alpha_path=0.05`, `alpha_benign=0.08`).
2. **Module B — Real Human Multi-Donor Lupus PBMC scRNA-seq (`NCBI GEO: GSE96583`, `2,800` cells, `8` donors, `16` paired samples, `1,100` genes)**:
   - Enforces strict **Donor-Disjoint `GroupKFold`** holding out entire human subjects (`donor_id`) across `ctrl` and `IFN-β stim` conditions with zero cross-condition donor leakage.
   - Runs fold-isolated `log1p(CP10K)` normalization, binned-dispersion HVG selection (`select_hvgs_train_only`), `(sample_id, cell_type)` pseudobulk aggregation, and **Benjamini-Hochberg FDR Volcano differential expression** recovering canonical interferon markers (`ISG15`, `IFIT3`, `IFIT1`, `IFI6`, `RSAD2`, `MX1`, `OAS1`, `CXCL10`).
3. **Interactive Clinical Genomics Studio (`FastAPI` + Light/Dark Web UI) & `.vcf` / HGVS Workbench**:
   - Interactive `20×L` `ESM-2 650M` saturation mutagenesis canvas, UniProt domain & SVI calibration dossier, live `.vcf` / HGVS-p clinical triage, and interactive `GSE96583` t-SNE + Volcano DE dashboard.

---

## Architecture

```mermaid
flowchart LR
    subgraph A["Module A: Real ClinVar + ESM-2 650M (1,840 Variants, 45 Genes, 15 Paralog Families)"]
        A1["ClinVar + UniProt + gnomAD v4"] --> A2["ESM-2 650M Masked-Marginal\nDelta-LLR + Site Entropy"]
        A2 --> A3["GeneFamilyStratifiedSplitter\n& LeakageError Firewall"]
        A3 --> A4["Calibrated HistGBDT + MLP + L2\n& ClinGen SVI LR+ (PP3/BP4)"]
        A4 --> A5["Mondrian Split Conformal\n(alpha_path=0.05, alpha_benign=0.08)"]
    end

    subgraph B["Module B: Real GSE96583 PBMC (2,800 Cells, 8 Donors, 16 Paired Samples)"]
        B1["GSE96583 Sparse CSR + t-SNE"] --> B2["QC Filtering (2,783 Kept)\n& DonorStratifiedGroupSplitter"]
        B2 --> B3["Train-Only log(CP10K)\n& Binned HVG Selection (Top 150)"]
        B3 --> B4["(Sample, Cell-Type) Pseudobulk\n& BH-FDR Volcano DE"]
    end

    A5 --> C["FastAPI Studio + Live .vcf / HGVS Triage"]
    B4 --> C
```

---

## Empirical Leakage & Calibration Study (100% Real Data)

All numbers below are measured directly on the real reference cohorts via `scripts/run_leakage_benchmark.py` (`benchmarks/leakage_study_results.json`).

![Biological Leakage Quantification](benchmarks/leakage_inflation.svg)

### Module A: Real ClinVar Missense Variants (`n = 1,840`, `45` genes, `15` paralog families)

| Evaluation Protocol | AUROC | AUPRC | Accuracy | ECE | Pathogenic Cov. | Benign Cov. | Singleton Acc. | PP3 / BP4 Assigned |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Random Split** *(Tabular + gnomAD)* | `0.7627` | `0.7991` | `0.7082` | `0.0310` | `95.1%` | `91.9%` | `83.1%` | `33.5% / 21.9%` |
| **Paralog-Disjoint Split** *(Tabular + gnomAD)* | `0.6592` | `0.7125` | `0.6380` | `0.0351` | `95.5%` | `90.7%` | `75.9%` | `21.0% / 7.0%` |
| **Zero-Shot Meta `ESM-2 650M` $\Delta\text{LLR}$** | **`0.8891`** | **`0.9094`** | `0.8375` | `0.0382` | `95.3%` | `91.8%` | `90.6%` | `47.9% / 40.6%` |
| **Naive Random Split** *(`ESM-2` + Constraint)* | `0.9144` | `0.9361` | `0.8538` | `0.0213` | `94.5%` | `91.9%` | `91.3%` | `49.2% / 38.6%` |
| **Paralog-Disjoint** *(`ESM-2` + Domain + Biophys)* | **`0.8819`** | **`0.8916`** | `0.8359` | `0.0383` | **`94.8%`** | **`92.2%`** | **`89.8%`** | **`49.5% / 39.1%`** |
| **Paralog-Disjoint** *(`ESM-2` + Constraint)* | `0.8877` | `0.9012` | `0.8435` | `0.0286` | `95.5%` | `92.6%` | `90.8%` | `51.1% / 37.6%` |

> **Key Finding:** Tabular + gnomAD gene constraint alone suffers a **`+0.1035` AUROC leakage drop** (`0.7627` → `0.6592`) when evaluated on unseen paralog families. In contrast, masked-marginal **Meta `ESM-2 650M`** transfers zero-shot across unseen gene families at **`0.8891` AUROC**, and the calibrated Paralog-Disjoint ensemble achieves **`94.8%` Pathogenic coverage**, **`92.2%` Benign coverage**, **`89.8%` singleton accuracy**, and **`92.2%` empirical pathogenic PPV** in `PP3_Moderate` (`n = 783`).

![Conformal Calibration & ClinGen SVI Evidence](benchmarks/conformal_calibration.svg)

### Module B: Real Human `GSE96583` PBMC scRNA-seq (`8` donors, `16` paired samples, `2,783 / 2,800` QC cells, `1,100` genes)

| Evaluation Protocol | Cell AUROC | Cell Acc. | Donor-Sample AUROC | Donor-Sample AUPRC | Biological Signal |
| --- | :---: | :---: | :---: | :---: | --- |
| **Donor Identity Linear Probe** *(8-class)* | — | `29.14%` (`2.3×` chance) | — | — | `mean_donor_r2 = 0.0174` vs `mean_disease_r2 = 0.0529` |
| **Naive Cell-Level Split** *(leaky global HVGs)* | `0.9954` | `0.9741` | `1.0000` | — | Mixes cells from same human donors across folds |
| **Donor-Disjoint Cell Split** *(fold-isolated HVGs)* | `0.9961` | `0.9763` | `1.0000` | — | Zero cross-condition donor leakage (`ctrl` + `stim` held out together) |
| **Donor-Disjoint Pseudobulk** *(cell-type stratified)* | — | — | **`1.0000`** | **`1.0000`** | Top DE / markers: `ISG15` (`log2FC=+5.39`), `IFIT3`, `IFIT1`, `IFI6`, `RSAD2`, `MX1`, `OAS1` |

---

## Installation, Studio UI & CLI Usage

```bash
# Core + FastAPI Clinical Studio UI + dev tests
pip install -e ".[dev,studio]"

# Optional GPU ESM-2 scoring / AnnData export
pip install -e ".[esm2,anndata]"
```

The loaders use the repository’s `data/` directory by default. To use an external copy, set `CLINGEN_HOME` to the directory containing `data/`. Explicit file paths take precedence.

Launch the interactive **Clinical Genomics Studio** at `http://127.0.0.1:8000`:

```bash
clingen serve --host 127.0.0.1 --port 8000
```

The local panel covers 45 genes. Other gene symbols trigger a live UniProt and ClinVar lookup. The local cohort has 86 GRCh38 positions with multiple protein changes and lacks genomic REF/ALT fields. For those positions, batch triage returns `ambiguous_coordinate` and `candidate_variants` without a score until you supply the protein change, for example `SCN2A p.Met136Lys`.

Run the CLI benchmarks & leakage audit:

```bash
# Module A: Real ClinVar + ESM-2 650M + ClinGen SVI + Mondrian benchmark
clingen variant-bench

# Module B: Real GSE96583 PBMC donor-disjoint pseudobulk benchmark
clingen sc-bench

# Full leakage audit + export JSON & SVG plots
clingen audit-leakage --output-dir benchmarks
```

Regenerate cohorts from live APIs (`UniProt`, `gnomAD`, `ClinVar`, `NCBI GEO GSE96583`) and GPU `ESM-2 650M`:

```bash
python scripts/fetch_real_clinvar_esm2.py
python scripts/fetch_real_gse96583.py
python scripts/run_leakage_benchmark.py
```

---

## Testing & Verification

```bash
pytest -q
```

All `57` tests run offline on CPU. They cover split firewalls, fold-isolated HVG selection, pseudobulk classification, ESM-2 landscapes, ClinGen SVI calibration, VCF/HGVS triage, differential expression and FastAPI Studio endpoints.

## License

MIT License — see [LICENSE](LICENSE).

[github.com/saqer-am](https://github.com/saqer-am)
