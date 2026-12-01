# clingen-omics

**Leakage-Proof Clinical Variant Pathogenicity Triage & Donor-Disjoint Single-Cell Omics Benchmark Suite**

`clingen-omics` demonstrates and enforces **biological split firewalls** across two high-stakes clinical genomics domains where naive random cross-validation systematically inflates accuracy:

1. **Module A — Clinical Missense Variant Triage (`ClinVar` / `gnomAD`)**: Enforces gene- and paralog-family-disjoint cross-validation (`GeneFamilyStratifiedSplitter`) paired with a calibrated `HistGradientBoosting` + `MLP` ensemble and a **class-conditional Mondrian Split Conformal Predictor** for ACMG-aligned Variant of Uncertain Significance (VUS) abstention.
2. **Module B — Multi-Donor Single-Cell PBMC Disease Classification**: Enforces donor-disjoint splitting (`DonorStratifiedGroupSplitter`), strictly fold-isolated `log1p(CP10K)` normalization and binned-dispersion HVG selection (`select_hvgs_train_only`), and `(donor_id, cell_type)` pseudobulk aggregation to prevent donor fingerprinting.

---

## Architecture

```mermaid
flowchart LR
    subgraph A["Module A: Missense Variant Triage (1,200 Variants, 60 Genes, 20 Paralog Families)"]
        A1["ClinVar + gnomAD Cohort"] --> A2["GeneFamilyStratifiedSplitter\n& LeakageError Firewall"]
        A2 --> A3["Biophysics Engine\n(BLOSUM62, Grantham, KD, phyloP, AF)"]
        A3 --> A4["Calibrated HistGBDT + MLP\n(OOF Sigmoid / Isotonic)"]
        A4 --> A5["Mondrian Split Conformal\n(alpha_path=0.05, alpha_benign=0.08)"]
        A5 --> A6["Likely Pathogenic / Likely Benign\n/ Abstain VUS / OOD Flag"]
    end

    subgraph B["Module B: Multi-Donor PBMC scRNA-seq (2,400 Cells, 24 Donors, 600 Genes)"]
        B1["Raw UMI Matrix + Obs"] --> B2["QC Filtering\n(min_genes, min_counts, pct_mt <= 12%)"]
        B2 --> B3["DonorStratifiedGroupSplitter\n& Batch Confounding Probe"]
        B3 --> B4["Train-Only log(CP10K)\n& Binned HVG Selection (Top 150)"]
        B4 --> B5["(Donor, Cell-Type) Pseudobulk\nL1/L2 Logistic + HistGBDT"]
        B5 --> B6["Donor Disease Probability\n& Interferon Marker Ranking"]
    end
```

---

## Empirical Leakage Quantification Study

All numbers below are measured directly on the deterministic reference cohorts via `scripts/run_leakage_benchmark.py` (`benchmarks/leakage_study_results.json`).

![Biological Leakage Quantification](benchmarks/leakage_inflation.svg)

### Module A: ClinVar / gnomAD Missense Variants (`n = 1,200`, `60` genes, `20` paralog families)

| Evaluation Protocol | AUROC | AUPRC | Accuracy | Brier | ECE | Pathogenic Cov. | Benign Cov. | VUS Abstain | Singleton Acc. |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive Random Split** *(gene leakage)* | `0.8981` | `0.9143` | `0.8008` | `0.1320` | `0.0465` | `95.7%` | `94.3%` | `37.3%` | `92.2%` |
| **Gene-Family-Disjoint Split** *(full features)* | `0.8664` | `0.8904` | `0.7658` | `0.1504` | `0.0465` | `93.9%` | `90.9%` | `38.9%` | `87.7%` |
| **Gene-Family-Disjoint** *(biophysics only)* | `0.8738` | `0.8914` | `0.7750` | `0.1457` | `0.0396` | `95.2%` | `91.4%` | `39.7%` | `89.2%` |
| **Measured Leakage Inflation** *(Naive − Disjoint)* | **`+0.0316`** | **`+0.0239`** | **`+0.0350`** | `-0.0184` | `0.0000` | — | — | — | — |

> **Key Finding:** On naive random variant splits, tree/neural models memorize gene-specific ClinVar submission priors via `(gene_loeuf, gene_pli)` coordinates (`+0.0316` AUROC inflation). Blocking gene and paralog overlap via `GeneFamilyStratifiedSplitter` forces true biophysical generalization—and ablating the leaky gene-constraint block improves out-of-family AUROC (`0.8738`) and calibration (`ECE = 0.0396`) while hitting `95.2%` Pathogenic coverage.

![Conformal Calibration & Mondrian VUS Triage](benchmarks/conformal_calibration.svg)

### Module B: Multi-Donor PBMC scRNA-seq (`n = 24` donors, `2,216 / 2,400` QC-passed cells, `150` HVGs)

| Evaluation Protocol | Cell AUROC | Cell Acc. | Donor AUROC | Donor AUPRC | Donor Acc. | Biological Signal |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Donor Identity Linear Probe** *(confounding check)* | — | — | — | — | `99.01%` donor ID | `13.05x` donor-to-disease $R^2$ ratio |
| **Naive Cell-Level Split** *(leaky global HVGs)* | `0.9310` | `0.8488` | `1.0000` | — | — | Memorizes donor batch fingerprints |
| **Donor-Disjoint Cell-Level Split** *(fold-isolated HVGs)* | `0.8342` | `0.7459` | `0.8889` | — | — | **`-0.0968` AUROC** once donor cheating is blocked |
| **Donor-Disjoint Pseudobulk** *(cell-type stratified)* | — | — | **`0.9514`** | **`0.9456`** | **`0.8333`** | Top markers: `RSAD2`, `CXCL10`, `IFI6`, `GBP1`, `OAS1` |

> **Key Finding:** Because donor batch variance exceeds disease variance by `13.05x` (`99.01%` linear probe donor identifiability), a naive cell-level split achieves `0.9310` cell-level AUROC by fingerprinting donors. Blocking donor leakage drops cell-level AUROC by `-0.0968` (`0.8342`), whereas cell-type-stratified pseudobulk aggregation over fold-isolated HVGs recovers `0.9514` donor AUROC driven by canonical monocyte/CD4 T-cell interferon markers (`RSAD2`, `CXCL10`, `IFI6`, `GBP1`, `OAS1`).

---

## Installation & CLI Usage

```bash
# Editable install with dev/test dependencies
pip install -e ".[dev]"

# Optional AnnData / Scanpy bridge
pip install -e ".[anndata]"
```

Run the three CLI workflows:

```bash
# Module A: Missense variant leakage & Mondrian conformal VUS benchmark
clingen variant-bench

# Module B: Multi-donor PBMC donor-disjoint pseudobulk benchmark
clingen sc-bench

# Full leakage audit + export JSON & SVG plots
clingen audit-leakage --output-dir benchmarks
```

Regenerate deterministic cohorts or benchmark artifacts from scratch:

```bash
python scripts/build_reference_cohorts.py
python scripts/run_leakage_benchmark.py
```

---

## Testing & Verification

```bash
pytest -q
```

The test suite verifies:
- `LeakageError` enforcement for shared gene symbols, paralog families, and patient donors.
- **Zero-HVG-leakage invariance**: adversarially mutating held-out donor counts alters `select_hvgs_train_only` by `0` genes (while altering the leaky global baseline).
- Finite-sample Mondrian conformal conditional coverage guarantees across gene-family-disjoint folds.
- End-to-end CLI and JSON/SVG benchmark generation.

---

## License

MIT License — see [LICENSE](LICENSE).
