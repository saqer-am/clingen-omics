"""VCF & HGVS-p clinical missense variant parser, annotator, and triage workbench."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from clingen_omics.variants.clingen_svi import ClinGenSVICalibrator, assign_svi_code, SVI_POINTS
from clingen_omics.variants.conformal_vus import MondrianConformalVUS, map_conformal_set_to_acmg
from clingen_omics.variants.dataset import load_missense_cohort
from clingen_omics.variants.esm2_scorer import (
    list_available_landscapes,
    load_saturation_landscape,
    load_uniprot_metadata,
)
from clingen_omics.variants.features import (
    AA_THREE_LETTER,
    AMINO_ACIDS,
    VariantFeatureExtractor,
    blosum62_score,
    grantham_distance,
)
from clingen_omics.variants.models import CalibratedVariantClassifier

THREE_TO_ONE: dict[str, str] = {v.lower(): k for k, v in AA_THREE_LETTER.items()}
VALID_AAS = set(AMINO_ACIDS)

_RE_HGVS_3 = re.compile(
    r"^(?P<gene>[A-Za-z0-9_-]+)\s*[:\s]\s*(?:p\.)?(?P<ref>[A-Za-z]{3})(?P<pos>\d+)(?P<alt>[A-Za-z]{3})$"
)
_RE_HGVS_1 = re.compile(
    r"^(?P<gene>[A-Za-z0-9_-]+)\s*[:\s]\s*(?:p\.)?(?P<ref>[ACDEFGHIKLMNPQRSTVWY])(?P<pos>\d+)(?P<alt>[ACDEFGHIKLMNPQRSTVWY])$"
)
_RE_COORD = re.compile(
    r"^(?:chr)?(?P<chr>[0-9XYM]+)\s*[:\s]\s*(?P<pos>\d+)\s+(?P<ref>[ACGTNacgtn]+)\s*[/>\s]\s*(?P<alt>[ACGTNacgtn]+)$"
)


@dataclass
class ParsedVariantQuery:
    """Normalized representation of a user-submitted HGVS or GRCh38 VCF line."""

    raw_line: str
    query_type: str  # "hgvs" or "vcf"
    gene_symbol: str | None = None
    aa_pos: int | None = None
    ref_aa: str | None = None
    alt_aa: str | None = None
    chrom: str | None = None
    grch38_pos: int | None = None
    ref_allele: str | None = None
    alt_allele: str | None = None


def parse_variant_line(line: str) -> ParsedVariantQuery | None:
    """Parse a single HGVS-p string, `chr:pos ref>alt`, or VCF line."""
    text = line.strip()
    if not text or text.startswith("#"):
        return None

    m3 = _RE_HGVS_3.match(text)
    if m3:
        r1 = THREE_TO_ONE.get(m3.group("ref").lower())
        a1 = THREE_TO_ONE.get(m3.group("alt").lower())
        if r1 and a1:
            return ParsedVariantQuery(
                raw_line=text,
                query_type="hgvs",
                gene_symbol=m3.group("gene").upper(),
                aa_pos=int(m3.group("pos")),
                ref_aa=r1,
                alt_aa=a1,
            )

    m1 = _RE_HGVS_1.match(text)
    if m1:
        return ParsedVariantQuery(
            raw_line=text,
            query_type="hgvs",
            gene_symbol=m1.group("gene").upper(),
            aa_pos=int(m1.group("pos")),
            ref_aa=m1.group("ref").upper(),
            alt_aa=m1.group("alt").upper(),
        )

    # Standard tab/space VCF line: CHROM POS ID REF ALT [QUAL FILTER INFO...]
    parts = text.split()
    if len(parts) >= 5 and parts[1].isdigit():
        chrom = parts[0].removeprefix("chr").upper()
        pos = int(parts[1])
        ref_al = parts[3].upper()
        alt_al = parts[4].split(",")[0].upper()
        info = parts[7] if len(parts) >= 8 else ""
        gene_sym = None
        aa_pos = None
        ref_aa = None
        alt_aa = None
        m_gene = re.search(r"GENE=([A-Za-z0-9_-]+)", info)
        if m_gene:
            gene_sym = m_gene.group(1).upper()
        m_aa = re.search(r"p\.([A-Z](?:[a-z]{2})?)(\d+)([A-Z](?:[a-z]{2})?)\b", info)
        if m_aa:
            ref, alt = m_aa.group(1), m_aa.group(3)
            ref_aa = ref if ref in VALID_AAS else THREE_TO_ONE.get(ref.lower())
            aa_pos = int(m_aa.group(2))
            alt_aa = alt if alt in VALID_AAS else THREE_TO_ONE.get(alt.lower())
            if ref_aa is None or alt_aa is None:
                raise ValueError(f"Unsupported missense change in VCF INFO: {m_aa.group(0)}.")
        return ParsedVariantQuery(
            raw_line=text,
            query_type="vcf",
            gene_symbol=gene_sym,
            aa_pos=aa_pos,
            ref_aa=ref_aa,
            alt_aa=alt_aa,
            chrom=chrom,
            grch38_pos=pos,
            ref_allele=ref_al,
            alt_allele=alt_al,
        )

    mc = _RE_COORD.match(text)
    if mc:
        return ParsedVariantQuery(
            raw_line=text,
            query_type="vcf",
            chrom=mc.group("chr").upper(),
            grch38_pos=int(mc.group("pos")),
            ref_allele=mc.group("ref").upper(),
            alt_allele=mc.group("alt").upper(),
        )

    raise ValueError(
        f"Could not parse variant line {text!r}. Expected HGVS (e.g. 'TP53 p.Arg175His') "
        "or GRCh38 VCF/coordinate (e.g. 'chr17:7675088 C>T')."
    )


class ClinicalVariantAnnotator:
    """Offline clinical variant triage engine (ESM-2 + Biophysics + Mondrian + ClinGen SVI)."""

    def __init__(
        self,
        cohort_df: pd.DataFrame,
        uniprot_meta: dict[str, dict[str, Any]],
        landscapes: dict[str, dict[str, Any]],
        alpha_path: float = 0.05,
        alpha_benign: float = 0.08,
        random_state: int = 42,
    ) -> None:
        self.cohort_df = cohort_df.copy()
        self.uniprot_meta = uniprot_meta
        self.landscapes = landscapes
        self.extractor = VariantFeatureExtractor(
            include_gene_constraint=False, include_esm2=True
        )
        self._fit_models(alpha_path=alpha_path, alpha_benign=alpha_benign, random_state=random_state)
        self._build_lookup_indices()

    @classmethod
    def from_artifacts(
        cls,
        alpha_path: float = 0.05,
        alpha_benign: float = 0.08,
    ) -> "ClinicalVariantAnnotator":
        cohort_df = load_missense_cohort()
        uniprot_meta = load_uniprot_metadata()
        landscapes = {g: load_saturation_landscape(g) for g in list_available_landscapes()}
        return cls(
            cohort_df=cohort_df,
            uniprot_meta=uniprot_meta,
            landscapes=landscapes,
            alpha_path=alpha_path,
            alpha_benign=alpha_benign,
        )

    def _fit_models(
        self,
        alpha_path: float,
        alpha_benign: float,
        random_state: int,
    ) -> None:
        from sklearn.model_selection import StratifiedGroupKFold

        X = self.extractor.transform(self.cohort_df)
        y = self.cohort_df["clinvar_label"].to_numpy(dtype=int)
        groups = self.cohort_df["gene_family"].astype(str).to_numpy()

        # Out-of-fold probabilities across paralog-disjoint folds for unbiased SVI & Mondrian calibration
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
        oof_probs = np.zeros(len(y), dtype=np.float64)
        for fold_i, (tr_idx, cal_idx) in enumerate(sgkf.split(X, y, groups)):
            fold_clf = CalibratedVariantClassifier(random_state=random_state + fold_i).fit(
                X[tr_idx], y[tr_idx], groups=groups[tr_idx]
            )
            oof_probs[cal_idx] = fold_clf.predict_proba(X[cal_idx])[:, 1]

        self.conformal = MondrianConformalVUS(
            alpha_path=alpha_path, alpha_benign=alpha_benign
        ).fit(oof_probs, y)
        self.svi = ClinGenSVICalibrator().fit(oof_probs, y)
        self.classifier = CalibratedVariantClassifier(random_state=random_state).fit(
            X, y, groups=groups
        )

    def _build_lookup_indices(self) -> None:
        self._by_hgvs: dict[tuple[str, int, str, str], dict[str, Any]] = {}
        self._by_coord: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for row in self.cohort_df.to_dict(orient="records"):
            key_h = (
                str(row["gene_symbol"]).upper(),
                int(row["aa_pos"]),
                str(row["ref_aa"]).upper(),
                str(row["alt_aa"]).upper(),
            )
            self._by_hgvs[key_h] = row
            pos_38 = int(row.get("grch38_pos", -1))
            chrom = str(row.get("chr", "")).upper()
            if chrom and pos_38 > 0:
                variants = self._by_coord.setdefault((chrom, pos_38), [])
                if row not in variants:
                    variants.append(row)

    def _resolve_query(self, parsed: ParsedVariantQuery) -> dict[str, Any]:
        clinvar_rec: dict[str, Any] | None = None

        if parsed.query_type == "hgvs" and parsed.gene_symbol and parsed.aa_pos:
            key = (
                parsed.gene_symbol,
                int(parsed.aa_pos),
                str(parsed.ref_aa),
                str(parsed.alt_aa),
            )
            clinvar_rec = self._by_hgvs.get(key)
        elif parsed.query_type == "vcf" and parsed.chrom and parsed.grch38_pos:
            candidates = self._by_coord.get((parsed.chrom, parsed.grch38_pos), [])
            if candidates:
                # The cohort lacks genomic REF/ALT. A shared position alone cannot
                # identify which protein substitution to score.
                matches = [
                    row for row in candidates
                    if (parsed.gene_symbol is None or row["gene_symbol"] == parsed.gene_symbol)
                    and (parsed.aa_pos is None or row["aa_pos"] == parsed.aa_pos)
                    and (parsed.ref_aa is None or row["ref_aa"] == parsed.ref_aa)
                    and (parsed.alt_aa is None or row["alt_aa"] == parsed.alt_aa)
                ]
                if not matches:
                    raise ValueError(
                        f"No local variant at chr{parsed.chrom}:{parsed.grch38_pos} "
                        "matches the supplied gene or protein change."
                    )
                if len(matches) > 1:
                    fields = ("variant_id", "gene_symbol", "hgvs_p", "aa_pos", "ref_aa", "alt_aa")
                    return {
                        "chr": parsed.chrom,
                        "grch38_pos": parsed.grch38_pos,
                        "ambiguous_coordinate": True,
                        "clinvar_match": None,
                        "candidate_variants": [
                            {field: row[field] for field in fields} for row in matches
                        ],
                    }
                clinvar_rec = matches[0]
            elif parsed.gene_symbol and parsed.aa_pos and parsed.ref_aa and parsed.alt_aa:
                clinvar_rec = self._by_hgvs.get(
                    (parsed.gene_symbol, parsed.aa_pos, parsed.ref_aa, parsed.alt_aa)
                )

        if clinvar_rec is not None:
            gene = str(clinvar_rec["gene_symbol"]).upper()
            aa_pos = int(clinvar_rec["aa_pos"])
            ref_aa = str(clinvar_rec["ref_aa"]).upper()
            alt_aa = str(clinvar_rec["alt_aa"]).upper()
            u_meta = self.uniprot_meta.get(gene, {})
            return {
                "gene_symbol": gene,
                "uniprot_acc": str(clinvar_rec["uniprot_acc"]),
                "hgvs_p": str(clinvar_rec["hgvs_p"]),
                "aa_pos": aa_pos,
                "ref_aa": ref_aa,
                "alt_aa": alt_aa,
                "protein_length": int(clinvar_rec["protein_length"]),
                "relative_seq_pos": float(clinvar_rec["relative_seq_pos"]),
                "in_functional_domain": int(clinvar_rec["in_functional_domain"]),
                "domain_name": str(clinvar_rec.get("domain_name", "None")),
                "esm2_delta_llr": float(clinvar_rec["esm2_delta_llr"]),
                "esm2_wt_logprob": float(clinvar_rec["esm2_wt_logprob"]),
                "esm2_site_entropy": float(clinvar_rec["esm2_site_entropy"]),
                "esm2_source": "clinvar_esm2_650m",
                "chr": str(clinvar_rec.get("chr", "")),
                "grch38_pos": int(clinvar_rec.get("grch38_pos", -1)),
                "clinvar_match": {
                    "variant_id": str(clinvar_rec["variant_id"]),
                    "clinical_significance": str(clinvar_rec["clinical_significance"]),
                    "review_stars": int(clinvar_rec["review_stars"]),
                    "trait_name": str(clinvar_rec["trait_name"]),
                },
            }

        # Novel / non-ClinVar variant: validate strictly against UniProt canonical sequence
        if not parsed.gene_symbol or not parsed.aa_pos or not parsed.ref_aa or not parsed.alt_aa:
            raise ValueError(
                f"GRCh38 locus {parsed.raw_line!r} not in pre-indexed ClinVar cohort; "
                "include INFO GENE=<SYMBOL> and p.XaaPosYaa or submit HGVS-p (e.g. 'TP53 p.Arg248Trp')."
            )

        gene = parsed.gene_symbol
        if gene not in self.uniprot_meta:
            raise KeyError(
                f"Gene {gene!r} is not in the 45-gene curated UniProt panel."
            )
        u_meta = self.uniprot_meta[gene]
        seq = str(u_meta["sequence"])
        length = len(seq)
        aa_pos = int(parsed.aa_pos)
        ref_aa = str(parsed.ref_aa).upper()
        alt_aa = str(parsed.alt_aa).upper()
        if aa_pos < 1 or aa_pos > length:
            raise ValueError(f"{gene} position {aa_pos} out of bounds (1..{length}).")
        if seq[aa_pos - 1] != ref_aa:
            raise ValueError(
                f"{gene} reference mismatch at {aa_pos}: UniProt has {seq[aa_pos - 1]}, got {ref_aa}."
            )
        if ref_aa == alt_aa:
            raise ValueError(f"Synonymous substitution {ref_aa}{aa_pos}{alt_aa} is not missense.")

        domains = [
            d["description"]
            for d in u_meta.get("domains", [])
            if d["start"] <= aa_pos <= d["end"]
        ]
        in_domain = 1 if domains else 0
        domain_name = "; ".join(domains[:2]) if domains else "None"

        if gene in self.landscapes:
            land = self.landscapes[gene]
            aa_idx = land["amino_acids"].index(alt_aa)
            col = aa_pos - 1
            delta_llr = float(land["delta_llr"][aa_idx, col])
            wt_lp = float(land["wt_logprob"][col])
            site_ent = float(land["site_entropy"][col])
            esm_source = "esm2_650m_saturation_landscape"
        else:
            # Offline biophysical fallback if gene has no precomputed 20xL landscape
            b62 = blosum62_score(ref_aa, alt_aa)
            gran = grantham_distance(ref_aa, alt_aa)
            delta_llr = float(-2.5 + 0.65 * b62 - 0.015 * gran - 1.2 * in_domain)
            wt_lp = -1.25
            site_ent = 1.65 if in_domain else 2.45
            esm_source = "biophysical_fallback"

        hgvs_p = f"p.{AA_THREE_LETTER[ref_aa]}{aa_pos}{AA_THREE_LETTER[alt_aa]}"
        return {
            "gene_symbol": gene,
            "uniprot_acc": str(u_meta["uniprot_acc"]),
            "hgvs_p": hgvs_p,
            "aa_pos": aa_pos,
            "ref_aa": ref_aa,
            "alt_aa": alt_aa,
            "protein_length": length,
            "relative_seq_pos": round(aa_pos / float(length), 5),
            "in_functional_domain": in_domain,
            "domain_name": domain_name[:120],
            "esm2_delta_llr": round(delta_llr, 5),
            "esm2_wt_logprob": round(wt_lp, 5),
            "esm2_site_entropy": round(site_ent, 5),
            "esm2_source": esm_source,
            "chr": parsed.chrom or "",
            "grch38_pos": parsed.grch38_pos or -1,
            "clinvar_match": None,
        }

    def score_text(self, vcf_or_hgvs_text: str) -> list[dict[str, Any]]:
        """Annotate one or more newline-separated HGVS/VCF variant lines."""
        lines = [ln.strip() for ln in vcf_or_hgvs_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            raise ValueError("No valid variant lines submitted.")

        resolved: list[dict[str, Any]] = []
        for ln in lines:
            parsed = parse_variant_line(ln)
            if parsed is not None:
                resolved.append(self._resolve_query(parsed))

        # Leave ambiguous rows in input order without assigning a score or tier.
        scoreable = [item for item in resolved if not item.get("ambiguous_coordinate")]
        if not scoreable:
            return resolved
        feat_df = pd.DataFrame(scoreable)
        X = self.extractor.transform(feat_df)
        probs = self.classifier.predict_proba(X)[:, 1]
        sets = self.conformal.predict_sets(probs)
        lrs = self.svi.predict_lr_plus(probs)

        for item, p, pred_set, lr in zip(scoreable, probs, sets, lrs):
            svi_code = assign_svi_code(float(lr))
            item.update(
                {
                    "blosum62": blosum62_score(item["ref_aa"], item["alt_aa"]),
                    "grantham": round(grantham_distance(item["ref_aa"], item["alt_aa"]), 2),
                    "prob_pathogenic": round(float(p), 4),
                    "conformal_set": sorted(pred_set),
                    "triage_tier": map_conformal_set_to_acmg(pred_set),
                    "local_lr_plus": round(float(lr), 3),
                    "svi_code": svi_code,
                    "acmg_points": SVI_POINTS[svi_code],
                }
            )
        return resolved
