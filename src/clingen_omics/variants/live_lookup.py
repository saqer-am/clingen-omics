"""Live UniProt + NCBI ClinVar missense gene panel fetcher using Python stdlib only."""

from __future__ import annotations

import copy
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
CLINVAR_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
CLINVAR_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
DEFAULT_TIMEOUT_SECONDS = 8.0

_GENE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_HGVS3_RE = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})")
_HGVS1_RE = re.compile(r"(?:^|[\s(:])(?:p\.)?([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])(?:$|[\s),;])")

_TARGET_FEATURE_TYPES = frozenset({"Domain", "Region", "Active site", "Binding site"})

_AA1_TO_3: dict[str, str] = {
    "A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "F": "Phe",
    "G": "Gly", "H": "His", "I": "Ile", "K": "Lys", "L": "Leu",
    "M": "Met", "N": "Asn", "P": "Pro", "Q": "Gln", "R": "Arg",
    "S": "Ser", "T": "Thr", "V": "Val", "W": "Trp", "Y": "Tyr",
}
_AA3_TO_1: dict[str, str] = {v.lower(): k for k, v in _AA1_TO_3.items()}

_LIVE_GENE_CACHE: dict[str, dict[str, Any]] = {}


def clear_live_gene_cache() -> None:
    """Clear the in-memory live gene lookup cache."""
    _LIVE_GENE_CACHE.clear()


def _http_get_json(url: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "clingen-omics/2.0",
        },
    )
    clamped_timeout = min(8.0, max(0.5, float(timeout)))
    with urllib.request.urlopen(req, timeout=clamped_timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def _review_stars_from_status(review_status: str) -> int:
    s = review_status.lower()
    if "practice guideline" in s:
        return 4
    if "reviewed by expert panel" in s:
        return 3
    if "multiple submitters, no conflicts" in s:
        return 2
    if "single submitter" in s or "conflicting" in s:
        return 1
    return 0


def _clinvar_label_from_sig(sig: str) -> int | None:
    s = sig.lower()
    if "conflicting" in s or "uncertain" in s or "vus" in s:
        return None
    if "pathogenic" in s:
        return 1
    if "benign" in s:
        return 0
    return None


def _extract_missense_change(rec: dict[str, Any]) -> tuple[str, int, str] | None:
    candidates: list[str] = []
    if rec.get("title"):
        candidates.append(str(rec["title"]))
    for vs in rec.get("variation_set") or []:
        if isinstance(vs, dict) and vs.get("variation_name"):
            candidates.append(str(vs["variation_name"]))
    if rec.get("protein_change"):
        candidates.append(str(rec["protein_change"]))

    for text in candidates:
        m3 = _HGVS3_RE.search(text)
        if m3:
            r1 = _AA3_TO_1.get(m3.group(1).lower())
            a1 = _AA3_TO_1.get(m3.group(3).lower())
            pos = int(m3.group(2))
            if r1 and a1 and r1 != a1 and pos >= 1:
                return r1, pos, a1

    for text in candidates:
        m1 = _HGVS1_RE.search(text)
        if m1:
            r1, pos_s, a1 = m1.group(1), m1.group(2), m1.group(3)
            pos = int(pos_s)
            if r1 != a1 and pos >= 1:
                return r1, pos, a1

    return None


def _parse_uniprot_entry(entry: dict[str, Any], gene_symbol: str) -> dict[str, Any]:
    acc = str(entry.get("primaryAccession") or "")
    pdesc = entry.get("proteinDescription") or {}
    rec_name = ((pdesc.get("recommendedName") or {}).get("fullName") or {}).get("value")
    if not rec_name:
        sub_names = pdesc.get("submissionNames") or pdesc.get("alternativeNames") or []
        if sub_names and isinstance(sub_names[0], dict):
            rec_name = (sub_names[0].get("fullName") or {}).get("value")
    protein_name = str(rec_name or f"{gene_symbol} protein")

    seq_obj = entry.get("sequence") or {}
    sequence = str(seq_obj.get("value") or "")
    length = int(seq_obj.get("length") or len(sequence) or 0)

    domains: list[dict[str, Any]] = []
    for feat in entry.get("features") or []:
        if not isinstance(feat, dict):
            continue
        ftype = str(feat.get("type") or "")
        if ftype not in _TARGET_FEATURE_TYPES:
            continue
        loc = feat.get("location") or {}
        start_val = (loc.get("start") or {}).get("value")
        end_val = (loc.get("end") or {}).get("value")
        if start_val is None or end_val is None:
            continue
        desc = str(feat.get("description") or "").strip()
        if not desc:
            ligand = feat.get("ligand") or {}
            desc = str(ligand.get("name") or ftype).strip()
        domains.append(
            {
                "type": ftype,
                "start": int(start_val),
                "end": int(end_val),
                "description": desc,
            }
        )

    return {
        "gene_symbol": gene_symbol,
        "uniprot_acc": acc,
        "protein_name": protein_name,
        "length": length,
        "sequence": sequence,
        "domains": domains,
    }


def _parse_clinvar_esummary(
    summary_json: dict[str, Any],
    idlist: list[str],
    domains: list[dict[str, Any]],
    seq_length: int,
) -> list[dict[str, Any]]:
    result = summary_json.get("result") or {}
    uids = result.get("uids") or idlist
    variants: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str, str]] = set()

    for uid in uids:
        rec = result.get(str(uid))
        if not isinstance(rec, dict):
            continue
        parsed = _extract_missense_change(rec)
        if parsed is None:
            continue
        ref_aa, aa_pos, alt_aa = parsed
        if seq_length > 0 and aa_pos > seq_length:
            continue

        dedup_key = (aa_pos, ref_aa, alt_aa)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        germline = rec.get("germline_classification") or {}
        clin_sig_obj = rec.get("clinical_significance") or {}
        sig = str(
            germline.get("description")
            or clin_sig_obj.get("description")
            or "Uncertain significance"
        ).strip()
        review_status = str(
            germline.get("review_status")
            or clin_sig_obj.get("review_status")
            or ""
        ).strip()
        stars = _review_stars_from_status(review_status)

        raw_traits = germline.get("trait_set") or rec.get("trait_set") or []
        trait_names: list[str] = []
        for t in raw_traits:
            if isinstance(t, dict) and t.get("trait_name"):
                name = str(t["trait_name"]).strip()
                if name and name.lower() not in {"not provided", "not specified"}:
                    trait_names.append(name)
        trait_name = "; ".join(trait_names[:2]) if trait_names else "Not specified"

        domain_match = next(
            (d for d in domains if d["start"] <= aa_pos <= d["end"]),
            None,
        )
        accession = str(rec.get("accession") or f"VCV{str(uid).zfill(9)}")
        hgvs_p = f"p.{_AA1_TO_3[ref_aa]}{aa_pos}{_AA1_TO_3[alt_aa]}"
        label = _clinvar_label_from_sig(sig)

        variants.append(
            {
                "variant_id": accession,
                "hgvs_p": hgvs_p,
                "aa_pos": aa_pos,
                "ref_aa": ref_aa,
                "alt_aa": alt_aa,
                "clinvar_label": label,
                "clinical_significance": sig,
                "review_stars": stars,
                "trait_name": trait_name,
                "in_functional_domain": domain_match is not None,
                "domain_name": domain_match["description"] if domain_match else "None",
                "esm2_delta_llr": None,
                "esm2_site_entropy": None,
                "prob_pathogenic": None,
                "triage_tier": sig,
                "svi_code": "Live ClinVar",
                "local_lr_plus": None,
            }
        )

    variants.sort(key=lambda v: (v["aa_pos"], v["hgvs_p"]))
    return variants


def fetch_live_gene_panel(gene: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Fetch live human UniProt domain architecture and up to 40 ClinVar missense variants."""
    g = gene.strip().upper()
    if not g or not _GENE_RE.match(g):
        raise ValueError(f"Invalid gene symbol {gene!r}.")

    if g in _LIVE_GENE_CACHE:
        return copy.deepcopy(_LIVE_GENE_CACHE[g])

    uniprot_query = urllib.parse.quote(
        f"gene_exact:{g} AND organism_id:9606 AND reviewed:true",
        safe="",
    )
    uniprot_url = f"{UNIPROT_SEARCH_URL}?query={uniprot_query}&format=json&size=1"

    try:
        up_json = _http_get_json(uniprot_url, timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Live UniProt lookup failed for {g}: {exc}") from exc

    results = up_json.get("results") or []
    if not results:
        raise KeyError(f"Gene {g!r} not found in reviewed human UniProt.")

    protein = _parse_uniprot_entry(results[0], gene_symbol=g)

    clinvar_term = urllib.parse.quote(f"{g}[gene] AND missense_variant", safe="")
    esearch_url = f"{CLINVAR_ESEARCH_URL}?db=clinvar&term={clinvar_term}&retmax=40&retmode=json"
    clinvar_variants: list[dict[str, Any]] = []

    try:
        esearch_json = _http_get_json(esearch_url, timeout=timeout)
        idlist = [str(x) for x in (esearch_json.get("esearchresult") or {}).get("idlist") or []][:40]
        if idlist:
            ids_param = urllib.parse.quote(",".join(idlist), safe=",")
            esummary_url = f"{CLINVAR_ESUMMARY_URL}?db=clinvar&id={ids_param}&retmode=json"
            esummary_json = _http_get_json(esummary_url, timeout=timeout)
            clinvar_variants = _parse_clinvar_esummary(
                esummary_json,
                idlist=idlist,
                domains=protein["domains"],
                seq_length=protein["length"],
            )
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Live ClinVar lookup failed for {g}: {exc}") from exc

    payload: dict[str, Any] = {
        "gene_symbol": protein["gene_symbol"],
        "uniprot_acc": protein["uniprot_acc"],
        "protein_name": protein["protein_name"],
        "gene_family": "Human Reviewed (UniProt)",
        "length": protein["length"],
        "sequence": protein["sequence"],
        "gnomad_constraint": {"loeuf": None, "pli": None},
        "domains": protein["domains"],
        "clinvar_variants": clinvar_variants,
        "has_saturation_landscape": False,
        "source": "live_uniprot_clinvar",
    }
    _LIVE_GENE_CACHE[g] = copy.deepcopy(payload)
    return payload
