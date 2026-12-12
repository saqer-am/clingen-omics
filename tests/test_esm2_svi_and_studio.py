"""Tests for ESM-2 650M windowing/landscapes, ClinGen SVI calibration, VCF/HGVS annotator, and Studio API."""

from __future__ import annotations

import html
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from clingen_omics.api import WEB_INDEX_PATH, StudioService, app, get_studio_service
from clingen_omics.singlecell.cohort import load_pbmc_cohort
from clingen_omics.variants import (
    SVI_THRESHOLDS,
    ClinicalVariantAnnotator,
    ClinGenSVICalibrator,
    assign_svi_code,
    compute_centered_window,
    list_available_landscapes,
    load_saturation_landscape,
    load_uniprot_metadata,
    parse_variant_line,
    svi_tier_breakdown,
)
from clingen_omics.variants.dataset import load_missense_cohort
from clingen_omics.variants.esm2_scorer import shannon_entropy_bits


def test_clingen_home_lookup_and_explicit_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLINGEN_HOME", str(tmp_path))
    data = tmp_path / "data"
    data.mkdir()
    (data / "uniprot_gene_metadata.json").write_text('{"TEST": {}}', encoding="utf-8")
    assert load_uniprot_metadata() == {"TEST": {}}
    explicit = tmp_path / "other.json"
    explicit.write_text('{"OTHER": {}}', encoding="utf-8")
    assert load_uniprot_metadata(explicit) == {"OTHER": {}}
    assert list_available_landscapes() == []
    for loader in (load_pbmc_cohort, load_missense_cohort, lambda: load_saturation_landscape("TP53")):
        with pytest.raises(FileNotFoundError) as error:
            loader()
        assert str(data) in str(error.value)


def test_esm2_centered_window_short_and_long_proteins() -> None:
    short_seq = "M" * 393
    w_seq, start, local_pos = compute_centered_window(short_seq, 175, max_residues=1022)
    assert w_seq == short_seq
    assert start == 0
    assert local_pos == 174

    # Long protein (BRCA2-scale 3418 aa) centers cleanly around residue 2000
    long_seq = "".join("A" if i != 1999 else "R" for i in range(3418))
    w_long, w_start, l_pos = compute_centered_window(long_seq, 2000, max_residues=1022)
    assert len(w_long) == 1022
    assert w_long[l_pos] == "R"
    assert w_start + l_pos == 1999

    # Boundary near C-terminus
    w_tail, tail_start, tail_local = compute_centered_window(long_seq, 3410, max_residues=1022)
    assert len(w_tail) == 1022
    assert tail_start == 3418 - 1022
    assert tail_start + tail_local == 3409

    with pytest.raises(ValueError):
        compute_centered_window(short_seq, 0)
    with pytest.raises(ValueError):
        compute_centered_window(short_seq, 394)


def test_shannon_entropy_bits_bounds() -> None:
    uniform = np.full(20, 0.05)
    assert shannon_entropy_bits(uniform) == pytest.approx(np.log2(20), abs=1e-4)
    peaked = np.array([1.0] + [0.0] * 19)
    assert shannon_entropy_bits(peaked) == pytest.approx(0.0)


def test_saturation_landscapes_and_uniprot_metadata_loaded() -> None:
    avail = list_available_landscapes()
    assert avail == ["GJB2", "PAH", "TP53"]

    meta = load_uniprot_metadata()
    assert len(meta) == 45
    assert meta["TP53"]["uniprot_acc"] == "P04637"
    assert meta["TP53"]["length"] == 393

    tp53 = load_saturation_landscape("TP53")
    assert tp53["delta_llr"].shape == (20, 393)
    assert tp53["site_entropy"].shape == (393,)
    # Classic hotspot R175H should be strongly deleterious (negative Delta-LLR)
    h_idx = tp53["amino_acids"].index("H")
    assert tp53["sequence"][174] == "R"
    assert tp53["delta_llr"][h_idx, 174] < -4.0


def test_clingen_svi_thresholds_and_monotonicity() -> None:
    assert assign_svi_code(25.0) == "PP3_Strong"
    assert assign_svi_code(SVI_THRESHOLDS["PP3_Moderate"]) == "PP3_Moderate"
    assert assign_svi_code(2.5) == "PP3_Supporting"
    assert assign_svi_code(1.0) == "Indeterminate"
    assert assign_svi_code(0.35) == "BP4_Supporting"
    assert assign_svi_code(0.15) == "BP4_Moderate"
    assert assign_svi_code(0.02) == "BP4_Strong"

    rng = np.random.default_rng(7)
    y_cal = np.array([0] * 150 + [1] * 150)
    scores_cal = np.concatenate(
        [rng.beta(1.5, 6.0, size=150), rng.beta(6.0, 1.5, size=150)]
    )
    cal = ClinGenSVICalibrator().fit(scores_cal, y_cal)
    grid_probs = np.linspace(0.02, 0.98, 25)
    lrs = cal.predict_lr_plus(grid_probs)
    assert np.all(np.diff(lrs) >= -1e-9)
    assert lrs[-1] > lrs[0]

    ev_df = cal.predict_evidence(grid_probs)
    assert set(ev_df.columns) == {"lr_plus", "svi_code", "acmg_points"}
    summary = cal.summarize_thresholds()
    assert summary.prior_pathogenic == pytest.approx(0.5)
    rep = svi_tier_breakdown(np.array([0, 0, 1, 1]), np.array([0.1, 0.3, 3.0, 10.0]))
    assert rep["pp3_assigned_rate"] == pytest.approx(0.5)
    assert rep["bp4_assigned_rate"] == pytest.approx(0.5)


def test_vcf_and_hgvs_parser_formats() -> None:
    q1 = parse_variant_line("TP53 p.Arg175His")
    assert q1 is not None and q1.gene_symbol == "TP53" and q1.aa_pos == 175
    assert (q1.ref_aa, q1.alt_aa) == ("R", "H")

    q2 = parse_variant_line("PAH:p.R408W")
    assert q2 is not None and q2.gene_symbol == "PAH" and q2.aa_pos == 408
    assert (q2.ref_aa, q2.alt_aa) == ("R", "W")

    q3 = parse_variant_line("chr17:7675088 C>T")
    assert q3 is not None and q3.chrom == "17" and q3.grch38_pos == 7675088

    q4 = parse_variant_line("chr17\t7675088\t.\tC\tT\t.\tPASS\tGENE=TP53;AA=p.Arg175His")
    assert q4 is not None and q4.gene_symbol == "TP53" and q4.aa_pos == 175

    assert parse_variant_line("# header comment") is None
    with pytest.raises(ValueError):
        parse_variant_line("not_a_valid_variant_string")


def test_clinical_variant_annotator_clinvar_and_novel_landscape_variants() -> None:
    annotator = ClinicalVariantAnnotator.from_artifacts()
    res = annotator.score_text(
        "TP53 p.Arg175His\n"
        "TP53 p.Pro72Arg\n"
        "PAH p.Arg408Trp\n"
        "TP53 p.Gly245Ser\n"
    )
    assert len(res) == 4
    r175h, p72r, r408w, g245s = res
    assert r175h["prob_pathogenic"] > 0.70
    assert r175h["svi_code"].startswith("PP3")
    assert r408w["prob_pathogenic"] > 0.70
    assert p72r["prob_pathogenic"] < r175h["prob_pathogenic"]
    assert g245s["esm2_source"] in {"clinvar_esm2_650m", "esm2_650m_saturation_landscape"}

    with pytest.raises(ValueError, match="reference mismatch"):
        annotator.score_text("TP53 p.Ala175His")


def test_shared_vcf_positions_preserve_all_candidates() -> None:
    annotator = get_studio_service().annotator
    df = annotator.cohort_df
    shared = df[df.duplicated(["chr", "grch38_pos"], keep=False)]
    groups = shared.groupby(["chr", "grch38_pos"])["variant_id"].apply(set)
    assert len(groups) == 86
    queries = "\n".join(f"chr{chrom}:{pos} A>T" for chrom, pos in groups.index)
    results = annotator.score_text(queries)
    assert len(results) == len(groups)
    for result, expected in zip(results, groups):
        assert result["ambiguous_coordinate"] is True
        assert result["clinvar_match"] is None
        assert "prob_pathogenic" not in result and "svi_code" not in result
        assert {v["variant_id"] for v in result["candidate_variants"]} == expected


def test_vcf_protein_change_resolves_shared_position_in_mixed_batch() -> None:
    svc = get_studio_service()
    records = svc.triage_vcf(
        "chr2 165307868 . T A . PASS GENE=SCN2A;AA=p.Met136Lys\n"
        "chr2 165307868 . T A . PASS .\n"
        "chr2 165307868 . T G . PASS AA=p.M136R"
    )["results"]
    lys, ambiguous, arg = records
    assert lys["clinvar_match"]["variant_id"] == "VCV003753649"
    assert arg["clinvar_match"]["variant_id"] == "VCV001929277"
    assert "prob_pathogenic" in lys and "prob_pathogenic" in arg
    assert {v["hgvs_p"] for v in ambiguous["candidate_variants"]} == {"p.Met136Lys", "p.Met136Arg"}
    with pytest.raises(ValueError, match="protein change"):
        svc.triage_vcf("chr2 165307868 . T A . PASS AA=p.Val136Lys")
    with pytest.raises(ValueError, match="Unsupported missense"):
        svc.triage_vcf("chr2 165307868 . T A . PASS AA=p.Met136Ter")


def test_studio_default_batch_has_five_local_clinvar_matches() -> None:
    page = WEB_INDEX_PATH.read_text(encoding="utf-8")
    example = re.search(r'<textarea id="triageInput"[^>]*>(.*?)</textarea>', page, re.DOTALL)
    assert example is not None
    result = get_studio_service().triage_vcf(html.unescape(example.group(1)))
    assert result["count"] == 5
    assert len({v["clinvar_match"]["variant_id"] for v in result["results"]}) == 5
    assert all(v["esm2_source"] == "clinvar_esm2_650m" for v in result["results"])


def test_studio_service_and_fastapi_endpoints() -> None:
    svc: StudioService = get_studio_service()
    health = svc.healthz()
    assert health["status"] == "ok"
    assert health["n_genes"] == 45
    assert health["n_pbmc_cells"] == 2800

    search = svc.search_variants(query="TP53", limit=20)
    assert search["total_matches"] >= 40
    assert search["returned"] == 20

    tp53 = svc.protein_detail("TP53")
    assert tp53["has_saturation_landscape"] is True
    assert len(tp53["landscape"]["delta_llr"]) == 20
    assert len(tp53["landscape"]["delta_llr"][0]) == 393
    assert "trait_name" in tp53["clinvar_variants"][0]

    sc = svc.singlecell_summary()
    assert sc["n_donors"] == 8
    assert sc["n_samples"] == 16
    assert len(sc["tsne_points"]) == sc["qc_summary"]["n_cells_kept"]
    assert any(g["gene"] == "ISG15" and g["is_interferon"] for g in sc["volcano_genes"])

    if importlib.util.find_spec("fastapi") is not None and app is not None:
        from fastapi.testclient import TestClient

        client = TestClient(app)
        assert client.get("/").status_code == 200
        assert "clingen-omics v2.0" in client.get("/").text
        assert client.get("/healthz").json()["status"] == "ok"
        assert client.get("/api/variants/summary").status_code == 200
        assert client.get("/api/variants/search?q=PAH&limit=10").status_code == 200
        assert client.get("/api/variants/protein/GJB2").json()["length"] == 226
        assert client.get("/api/variants/protein/UNKNOWN_GENE").status_code == 404
        triage_resp = client.post(
            "/api/variants/triage-vcf",
            json={"text": "TP53 p.Arg175His\nGJB2 p.Val37Ile"},
        )
        assert triage_resp.status_code == 200
        assert triage_resp.json()["count"] == 2
        assert client.get("/api/singlecell/summary").status_code == 200


def test_esm2_saturation_landscape_missing_gene_raises() -> None:
    with pytest.raises(KeyError, match="No precomputed ESM-2 saturation landscape"):
        load_saturation_landscape("NONEXISTENT_GENE")


def test_vcf_annotator_rejects_empty_and_unknown_gene() -> None:
    annotator = ClinicalVariantAnnotator.from_artifacts()
    with pytest.raises(ValueError, match="No valid variant lines"):
        annotator.score_text("# only comments\n\n")
    with pytest.raises(KeyError, match="45-gene curated UniProt panel"):
        annotator.score_text("FAKEGENE p.Arg10His")


def test_studio_service_triage_and_unknown_protein_errors() -> None:
    svc = get_studio_service()
    with pytest.raises(KeyError, match="Unknown gene"):
        svc.protein_detail("NOT_IN_PANEL")
    triage = svc.triage_vcf("chr17:7675089 C>G")
    assert triage["count"] == 1
    assert triage["results"][0]["gene_symbol"] == "TP53"
    assert triage["results"][0]["clinvar_match"] is not None
