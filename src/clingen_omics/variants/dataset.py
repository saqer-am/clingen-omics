"""Real human ClinVar + UniProt + gnomAD + Meta ESM-2 650M missense dataset loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from clingen_omics._resources import data_path

# 15 canonical HGNC paralog/pathway families x 3 human disease genes = 45 genes
GENE_FAMILIES: dict[str, tuple[str, str, str]] = {
    "SCN_NA_CHANNEL": ("SCN1A", "SCN2A", "SCN5A"),
    "KCN_K_CHANNEL": ("KCNQ1", "KCNH2", "KCNJ2"),
    "SARCOMERE_MYOSIN": ("MYH7", "MYH6", "TNNT2"),
    "HRR_TUMOR_SUPPRESSOR": ("BRCA1", "BRCA2", "PALB2"),
    "MMR_REPAIR": ("MLH1", "MSH2", "MSH6"),
    "CHECKPOINT_TP53": ("TP53", "ATM", "CHEK2"),
    "RAS_MAPK": ("BRAF", "RAF1", "KRAS"),
    "RASOPATHY": ("PTPN11", "SOS1", "RIT1"),
    "AMINO_ACID_METAB": ("PAH", "GCH1", "PTS"),
    "CFTR_ABC_TRANSPORTER": ("CFTR", "ABCA4", "ABCB11"),
    "LIPID_METABOLISM": ("LDLR", "PCSK9", "APOB"),
    "RTK_RECEPTOR": ("RET", "FGFR2", "FGFR3"),
    "LAMIN_INTERMEDIATE": ("LMNA", "EMD", "DES"),
    "CONNEXIN_GAP": ("GJB2", "GJB6", "GJA1"),
    "LYSOSOMAL_STORAGE": ("GBA1", "GLA", "GAA"),
}

DEFAULT_MISSENSE_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "clinvar_real_esm2_variants.csv.gz"
)


def load_missense_cohort(path: str | Path | None = None) -> pd.DataFrame:
    """Load the 100% real ClinVar + UniProt + gnomAD + ESM-2 650M missense cohort."""
    target = data_path(path, DEFAULT_MISSENSE_PATH)
    if not target.exists():
        raise FileNotFoundError(
            f"Real missense cohort not found at {target}. Run scripts/fetch_real_clinvar_esm2.py."
        )
    return pd.read_csv(target)
