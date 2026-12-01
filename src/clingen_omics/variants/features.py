"""Biophysical and evolutionary feature engine for missense variants."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

AMINO_ACIDS: tuple[str, ...] = (
    "A", "R", "N", "D", "C", "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V",
)

AA_THREE_LETTER: dict[str, str] = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
}

# Standard NCBI BLOSUM62 substitution matrix (Henikoff & Henikoff, 1992)
_BLOSUM62_ROWS: dict[str, tuple[int, ...]] = {
    "A": ( 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0),
    "R": (-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3),
    "N": (-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3),
    "D": (-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3),
    "C": ( 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1),
    "Q": (-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2),
    "E": (-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2),
    "G": ( 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3),
    "H": (-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3),
    "I": (-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3),
    "L": (-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1),
    "K": (-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2),
    "M": (-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1),
    "F": (-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1),
    "P": (-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2),
    "S": ( 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2),
    "T": ( 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0),
    "W": (-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3),
    "Y": (-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1),
    "V": ( 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4),
}

BLOSUM62: dict[tuple[str, str], int] = {
    (aa1, aa2): _BLOSUM62_ROWS[aa1][j]
    for aa1 in AMINO_ACIDS
    for j, aa2 in enumerate(AMINO_ACIDS)
}

# Grantham (1974) amino acid properties: (composition c, polarity p, molecular volume v)
_GRANTHAM_PROPS: dict[str, tuple[float, float, float]] = {
    "S": (1.42,  9.2,  32.0),
    "R": (0.65, 10.5, 124.0),
    "L": (0.00,  4.9, 111.0),
    "P": (0.39,  8.0,  32.5),
    "T": (0.71,  8.6,  61.0),
    "A": (0.00,  8.1,  31.0),
    "V": (0.00,  5.9,  84.0),
    "G": (0.74,  9.0,   3.0),
    "I": (0.00,  5.2, 111.0),
    "F": (0.00,  5.2, 132.0),
    "Y": (0.20,  6.2, 136.0),
    "C": (2.75,  5.5,  55.0),
    "H": (0.58, 10.4,  96.0),
    "Q": (0.89, 10.5,  85.0),
    "N": (1.33, 11.6,  56.0),
    "K": (0.33, 11.3, 119.0),
    "D": (1.38, 13.0,  54.0),
    "E": (0.92, 12.3,  83.0),
    "M": (0.00,  5.7, 105.0),
    "W": (0.13,  5.4, 170.0),
}

# Kyte-Doolittle (1982) hydropathy index
KYTE_DOOLITTLE: dict[str, float] = {
    "I":  4.5, "V":  4.2, "L":  3.8, "F":  2.8, "C":  2.5,
    "M":  1.9, "A":  1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Approximate physiological net side-chain charge at pH 7.4
SIDE_CHAIN_CHARGE: dict[str, float] = {
    "D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1,
    "A": 0.0, "R": 1.0, "N": 0.0, "C": 0.0, "Q": 0.0,
    "G": 0.0, "I": 0.0, "L": 0.0, "M": 0.0, "F": 0.0,
    "P": 0.0, "S": 0.0, "T": 0.0, "W": 0.0, "Y": 0.0, "V": 0.0,
}

# Residue van der Waals side-chain + backbone volume (Zamyatnin, A^3)
RESIDUE_VOLUME_A3: dict[str, float] = {
    "G":  60.1, "A":  88.6, "S":  89.0, "C": 108.5, "D": 111.1,
    "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
    "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
    "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}


def blosum62_score(ref_aa: str, alt_aa: str) -> int:
    """Return the BLOSUM62 substitution log-odds score for `ref_aa` -> `alt_aa`."""
    r = ref_aa.strip().upper()
    a = alt_aa.strip().upper()
    if (r, a) not in BLOSUM62:
        raise ValueError(f"Unsupported amino acid substitution: {ref_aa!r} -> {alt_aa!r}")
    return BLOSUM62[(r, a)]


def grantham_distance(ref_aa: str, alt_aa: str) -> float:
    """Compute Grantham (1974) physico-chemical distance between two amino acids."""
    r = ref_aa.strip().upper()
    a = alt_aa.strip().upper()
    if r not in _GRANTHAM_PROPS or a not in _GRANTHAM_PROPS:
        raise ValueError(f"Unsupported amino acid pair: {ref_aa!r}, {alt_aa!r}")
    if r == a:
        return 0.0
    c1, p1, v1 = _GRANTHAM_PROPS[r]
    c2, p2, v2 = _GRANTHAM_PROPS[a]
    dist = 50.723 * math.sqrt(
        1.833 * (c1 - c2) ** 2 + 0.1018 * (p1 - p2) ** 2 + 0.000399 * (v1 - v2) ** 2
    )
    return float(dist)


def hydropathy_delta(ref_aa: str, alt_aa: str) -> float:
    """Signed Kyte-Doolittle hydropathy change (`alt - ref`)."""
    return float(KYTE_DOOLITTLE[alt_aa.upper()] - KYTE_DOOLITTLE[ref_aa.upper()])


def charge_change(ref_aa: str, alt_aa: str) -> float:
    """Signed net physiological charge change (`alt - ref`)."""
    return float(SIDE_CHAIN_CHARGE[alt_aa.upper()] - SIDE_CHAIN_CHARGE[ref_aa.upper()])


def volume_ratio(ref_aa: str, alt_aa: str) -> float:
    """Side-chain + residue volume ratio (`V_alt / V_ref`)."""
    return float(RESIDUE_VOLUME_A3[alt_aa.upper()] / RESIDUE_VOLUME_A3[ref_aa.upper()])


def helix_disruption_indicator(ref_aa: str, alt_aa: str) -> float:
    """Binary indicator for Proline/Glycine substitution events disrupting secondary structure."""
    r = ref_aa.upper()
    a = alt_aa.upper()
    if r == a:
        return 0.0
    return 1.0 if (r in {"P", "G"} or a in {"P", "G"}) else 0.0


class VariantFeatureExtractor:
    """Deterministic missense variant feature builder with ESM-2 and gene-constraint blocks.

    Features generated:
      - Biophysical & UniProt context block (`BIOPHYSICAL_COLUMNS`):
        - `blosum62`: BLOSUM62 log-odds substitution score
        - `grantham`: Grantham (1974) physico-chemical distance
        - `kd_delta`: Signed Kyte-Doolittle hydropathy shift
        - `abs_kd_delta`: Magnitude of hydropathy shift
        - `charge_delta`: Signed net charge change
        - `abs_charge_delta`: Absolute net charge change
        - `volume_ratio`: Residue volume ratio (`alt / ref`)
        - `log_volume_ratio`: `abs(log(volume_ratio))`
        - `pro_gly_disruption`: Proline/Glycine helix-disruption indicator
        - `in_functional_domain`: UniProt functional domain/site occupancy binary flag
        - `relative_seq_pos`: Normalized residue position `aa_pos / protein_length`
      - Optional Meta `ESM-2 650M` protein LM block (`include_esm2=True`):
        - `esm2_delta_llr`: Masked-marginal `log P(alt | x_\\i) - log P(ref | x_\\i)`
        - `esm2_wt_logprob`: Wild-type residue log-probability
        - `esm2_site_entropy`: 20-AA Shannon site entropy (bits)
      - Optional gnomAD gene-constraint block (`include_gene_constraint=True`):
        - `gene_loeuf`: gnomAD v4 LoF observed/expected upper bound fraction
        - `gene_pli`: Probability of loss-of-function intolerance
        - `gene_mis_z`: Missense constraint Z-score
    """

    BIOPHYSICAL_COLUMNS: tuple[str, ...] = (
        "blosum62",
        "grantham",
        "kd_delta",
        "abs_kd_delta",
        "charge_delta",
        "abs_charge_delta",
        "volume_ratio",
        "log_volume_ratio",
        "pro_gly_disruption",
        "in_functional_domain",
        "relative_seq_pos",
    )
    ESM2_COLUMNS: tuple[str, ...] = (
        "esm2_delta_llr",
        "esm2_wt_logprob",
        "esm2_site_entropy",
    )
    CONSTRAINT_COLUMNS: tuple[str, ...] = ("gene_loeuf", "gene_pli", "gene_mis_z")

    def __init__(
        self,
        include_gene_constraint: bool = True,
        include_esm2: bool = True,
    ) -> None:
        self.include_gene_constraint = include_gene_constraint
        self.include_esm2 = include_esm2

    @property
    def feature_names(self) -> list[str]:
        cols = list(self.BIOPHYSICAL_COLUMNS)
        if self.include_esm2:
            cols.extend(self.ESM2_COLUMNS)
        if self.include_gene_constraint:
            cols.extend(self.CONSTRAINT_COLUMNS)
        return cols

    def transform_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute biophysical, ESM-2, and constraint features aligned to input rows."""
        required = {"ref_aa", "alt_aa", "in_functional_domain"}
        if self.include_esm2:
            required |= set(self.ESM2_COLUMNS)
        if self.include_gene_constraint:
            required |= {"gene_loeuf", "gene_pli"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise KeyError(f"Missing required variant columns: {missing}")

        has_rel_pos = "relative_seq_pos" in df.columns
        has_pos_len = "aa_pos" in df.columns and "protein_length" in df.columns
        has_mis_z = "gene_mis_z" in df.columns

        records: list[dict[str, float]] = []
        for row in df.itertuples(index=False):
            r = str(row.ref_aa).strip().upper()
            a = str(row.alt_aa).strip().upper()
            kd = hydropathy_delta(r, a)
            chg = charge_change(r, a)
            v_rat = volume_ratio(r, a)
            if has_rel_pos:
                rel_pos = float(row.relative_seq_pos)
            elif has_pos_len:
                rel_pos = float(row.aa_pos) / max(float(row.protein_length), 1.0)
            else:
                rel_pos = 0.5

            rec: dict[str, float] = {
                "blosum62": float(blosum62_score(r, a)),
                "grantham": grantham_distance(r, a),
                "kd_delta": kd,
                "abs_kd_delta": abs(kd),
                "charge_delta": chg,
                "abs_charge_delta": abs(chg),
                "volume_ratio": v_rat,
                "log_volume_ratio": abs(math.log(v_rat)),
                "pro_gly_disruption": helix_disruption_indicator(r, a),
                "in_functional_domain": float(row.in_functional_domain),
                "relative_seq_pos": float(np.clip(rel_pos, 0.0, 1.0)),
            }
            if self.include_esm2:
                rec["esm2_delta_llr"] = float(row.esm2_delta_llr)
                rec["esm2_wt_logprob"] = float(row.esm2_wt_logprob)
                rec["esm2_site_entropy"] = float(row.esm2_site_entropy)
            if self.include_gene_constraint:
                rec["gene_loeuf"] = float(row.gene_loeuf)
                rec["gene_pli"] = float(row.gene_pli)
                rec["gene_mis_z"] = float(row.gene_mis_z) if has_mis_z else 0.0
            records.append(rec)

        return pd.DataFrame.from_records(records, columns=self.feature_names, index=df.index)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Return dense float64 feature matrix of shape `(n_variants, n_features)`."""
        return self.transform_dataframe(df).to_numpy(dtype=np.float64)

    def summarize_feature_blocks(self) -> dict[str, Sequence[str]]:
        """Describe biophysical, ESM-2, and gene-constraint feature groups."""
        return {
            "biophysical_domain": self.BIOPHYSICAL_COLUMNS,
            "esm2_plm": self.ESM2_COLUMNS if self.include_esm2 else (),
            "gene_constraint": self.CONSTRAINT_COLUMNS if self.include_gene_constraint else (),
        }
