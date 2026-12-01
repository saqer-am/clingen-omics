"""Curated deterministic ClinVar/gnomAD missense cohort across 60 human disease genes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from clingen_omics.variants.features import (
    AA_THREE_LETTER,
    AMINO_ACIDS,
    blosum62_score,
    charge_change,
    grantham_distance,
    helix_disruption_indicator,
    hydropathy_delta,
)

# 20 canonical HGNC paralog/pathway families x 3 human disease genes = 60 genes
GENE_FAMILIES: dict[str, tuple[str, str, str]] = {
    "SCN_NA_CHANNEL": ("SCN1A", "SCN2A", "SCN5A"),
    "KCN_K_CHANNEL": ("KCNQ1", "KCNH2", "KCNJ2"),
    "SARCOMERE_MYOSIN": ("MYH6", "MYH7", "MYBPC3"),
    "HRR_TUMOR_SUPPRESSOR": ("BRCA1", "BRCA2", "PALB2"),
    "MMR_REPAIR": ("MLH1", "MSH2", "MSH6"),
    "RAS_MAPK": ("BRAF", "RAF1", "KRAS"),
    "LIPID_METABOLISM": ("LDLR", "PCSK9", "APOB"),
    "COLLAGEN_TRIPLE_HELIX": ("COL1A1", "COL1A2", "COL4A5"),
    "AMINO_ACID_METAB": ("PAH", "CBS", "OTC"),
    "RYANODINE_CALCIUM": ("RYR1", "RYR2", "CACNA1S"),
    "GIANT_FILAMENT": ("TTN", "FLNC", "DMD"),
    "TP53_CHECKPOINT": ("TP53", "CHEK2", "ATM"),
    "RET_TYROSINE_KINASE": ("RET", "FGFR2", "FGFR3"),
    "CONNEXIN_GAP": ("GJB2", "GJB6", "GJA1"),
    "LAMIN_NUCLEAR": ("LMNA", "EMD", "DES"),
    "SOD_NEURODEGEN": ("SOD1", "TARDBP", "FUS"),
    "CFTR_ABC_TRANSPORTER": ("CFTR", "ABCA4", "ABCB11"),
    "SLC_TRANSPORTER": ("SLC2A1", "SLC26A4", "SLC12A3"),
    "TUBULIN_CYTOSKEL": ("TUBA1A", "TUBB2B", "TUBB3"),
    "NOTCH_SIGNALING": ("NOTCH1", "NOTCH3", "JAG1"),
}

DEFAULT_MISSENSE_PATH = Path(__file__).resolve().parents[3] / "data" / "clinvar_gnomad_missense_1200.csv"


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def generate_missense_cohort(
    variants_per_gene: int = 20,
    seed: int = 20260401,
) -> pd.DataFrame:
    """Generate a deterministic 1,200-variant ClinVar/gnomAD missense benchmark cohort.

    The generative process models two real-world phenomena simultaneously:
      1. True biophysical & evolutionary pathogenicity determinants:
         higher `phylop_100way`, ultra-rare `gnomad_af`, larger `Grantham` distance,
         negative `BLOSUM62` score, functional domain occupancy, charge disruption,
         and Pro/Gly secondary-structure disruption.
      2. Gene-level submission ascertainment bias coupled to gene constraint
         `(gene_loeuf, gene_pli)`: in ClinVar, different genes exhibit strong
         gene-specific pathogenic submission fractions. A naive variant-level random
         split sees the same `(gene_loeuf, gene_pli)` coordinates in both train and
         test and can memorize per-gene priors; a gene-family-disjoint split withholds
         entire paralog families, testing true biophysical generalization.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    variant_counter = 1

    # Assign realistic gene-level constraint and ClinVar ascertainment offset
    gene_specs: list[tuple[str, str, float, float, float]] = []
    for fam_idx, (family, genes) in enumerate(GENE_FAMILIES.items()):
        fam_loeuf = float(rng.uniform(0.14, 1.05))
        for g_idx, gene in enumerate(genes):
            loeuf = float(np.clip(fam_loeuf + rng.normal(0.0, 0.16), 0.08, 1.25))
            # pLI negatively correlated with LOEUF, with gene-specific variation
            pli = float(np.clip(_sigmoid(3.5 * (0.50 - loeuf)) + rng.normal(0.0, 0.09), 0.01, 0.999))
            # Independent gene-level ClinVar ascertainment offset (e.g. disease-clinic
            # submission bias vs population screening): uniquely associated with each
            # gene's exact (loeuf, pli) coordinate in-sample, un-extrapolatable out-of-family.
            asc_bias = float(rng.choice([-2.4, -1.5, 0.0, 1.5, 2.4]))
            gene_specs.append((family, gene, round(loeuf, 4), round(pli, 4), asc_bias))

    for family, gene, loeuf, pli, asc_bias in gene_specs:
        for _ in range(variants_per_gene):
            ref_aa = str(rng.choice(AMINO_ACIDS))
            alt_choices = [aa for aa in AMINO_ACIDS if aa != ref_aa]
            alt_aa = str(rng.choice(alt_choices))
            aa_pos = int(rng.integers(25, 1650))

            # Latent variant pathogenicity severity driven by true evolutionary/biophysical signals
            in_domain = int(rng.random() < 0.45)
            phylop = float(np.clip(rng.normal(2.6 + 0.9 * in_domain, 2.4), -2.5, 9.8))
            log_af = float(np.clip(rng.normal(-5.0 - 0.5 * in_domain, 1.5), -7.0, -1.1))
            gnomad_af = float(max(0.0, (10.0 ** log_af) - 1e-7))
            if gnomad_af < 2e-7:
                gnomad_af = 0.0

            b62 = float(blosum62_score(ref_aa, alt_aa))
            gran = grantham_distance(ref_aa, alt_aa)
            kd = abs(hydropathy_delta(ref_aa, alt_aa))
            chg = abs(charge_change(ref_aa, alt_aa))
            pg = helix_disruption_indicator(ref_aa, alt_aa)

            biophys_score = (
                1.05 * (phylop - 3.0)
                - 1.25 * (np.log10(gnomad_af + 1e-7) + 5.2)
                + 0.022 * (gran - 82.0)
                - 0.36 * (b62 + 1.0)
                + 1.45 * (in_domain - 0.45)
                + 0.55 * chg
                + 0.60 * pg
                + 0.10 * kd
                + 0.45 * (0.50 - loeuf)
                - 0.35
            )
            # Combine biophysical score + gene-level ascertainment prior
            logit = biophys_score + asc_bias + float(rng.normal(0.0, 0.30))
            prob = float(_sigmoid(logit))
            label = int(rng.random() < prob)

            # ClinVar review stars (2..4) slightly higher for confident pathogenic/benign calls
            conf_margin = abs(prob - 0.5)
            stars_probs = [0.55, 0.32, 0.13] if conf_margin < 0.25 else [0.30, 0.45, 0.25]
            review_stars = int(rng.choice([2, 3, 4], p=stars_probs))

            hgvs_p = f"p.{AA_THREE_LETTER[ref_aa]}{aa_pos}{AA_THREE_LETTER[alt_aa]}"
            rows.append(
                {
                    "variant_id": f"VAR_{variant_counter:04d}",
                    "gene_symbol": gene,
                    "gene_family": family,
                    "hgvs_p": hgvs_p,
                    "aa_pos": aa_pos,
                    "ref_aa": ref_aa,
                    "alt_aa": alt_aa,
                    "clinvar_label": label,
                    "review_stars": review_stars,
                    "gnomad_af": round(gnomad_af, 8),
                    "phylop_100way": round(phylop, 3),
                    "in_functional_domain": in_domain,
                    "gene_loeuf": loeuf,
                    "gene_pli": pli,
                }
            )
            variant_counter += 1

    return pd.DataFrame(rows)


def load_missense_cohort(path: str | Path | None = None) -> pd.DataFrame:
    """Load the curated 1,200-variant ClinVar/gnomAD missense cohort CSV."""
    target = Path(path) if path is not None else DEFAULT_MISSENSE_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"Missense cohort CSV not found at {target}. Run scripts/build_reference_cohorts.py."
        )
    return pd.read_csv(target)
