"""Offline mocked tests for live UniProt + NCBI ClinVar gene lookup and FastAPI route."""

from __future__ import annotations

import importlib.util
import io
import json
import urllib.error
from typing import Any

import pytest

from clingen_omics.api import app, get_studio_service
from clingen_omics.variants.live_lookup import clear_live_gene_cache, fetch_live_gene_panel


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self._buf.close()


def _mock_myh7_uniprot() -> dict[str, Any]:
    return {
        "results": [
            {
                "primaryAccession": "P12883",
                "proteinDescription": {
                    "recommendedName": {"fullName": {"value": "Myosin-7"}}
                },
                "sequence": {
                    "value": "M" * 1935,
                    "length": 1935,
                },
                "features": [
                    {
                        "type": "Domain",
                        "location": {"start": {"value": 85}, "end": {"value": 778}},
                        "description": "Myosin motor",
                    },
                    {
                        "type": "Binding site",
                        "location": {"start": {"value": 178}, "end": {"value": 185}},
                        "description": "",
                        "ligand": {"name": "ATP"},
                    },
                    {
                        "type": "Region",
                        "location": {"start": {"value": 844}, "end": {"value": 1935}},
                        "description": "Coiled-coil rod",
                    },
                    {
                        "type": "Active site",
                        "location": {"start": {"value": 463}, "end": {"value": 463}},
                        "description": "Catalytic residue",
                    },
                    {
                        "type": "Mutagenesis",
                        "location": {"start": {"value": 403}, "end": {"value": 403}},
                        "description": "Ignored non-domain feature",
                    },
                ],
            }
        ]
    }


def _mock_myh7_esearch() -> dict[str, Any]:
    return {"esearchresult": {"idlist": ["14088", "14095", "99999"]}}


def _mock_myh7_esummary() -> dict[str, Any]:
    return {
        "result": {
            "uids": ["14088", "14095", "99999"],
            "14088": {
                "accession": "VCV000014088",
                "title": "NM_000257.4(MYH7):c.1208G>A (p.Arg403Gln)",
                "germline_classification": {
                    "description": "Pathogenic",
                    "review_status": "reviewed by expert panel",
                    "trait_set": [{"trait_name": "Hypertrophic cardiomyopathy 1"}],
                },
            },
            "14095": {
                "accession": "VCV000014095",
                "title": "NM_000257.4(MYH7):c.2722C>T (p.Arg908Cys)",
                "germline_classification": {
                    "description": "Uncertain significance",
                    "review_status": "criteria provided, single submitter",
                    "trait_set": [{"trait_name": "Dilated cardiomyopathy"}],
                },
            },
            "99999": {
                "accession": "VCV000099999",
                "title": "NM_000257.4(MYH7):c.100G>T (p.Gly34Ter)",
                "germline_classification": {
                    "description": "Pathogenic",
                    "review_status": "criteria provided, multiple submitters, no conflicts",
                    "trait_set": [{"trait_name": "Cardiomyopathy"}],
                },
            },
        }
    }


def test_fetch_live_gene_panel_myh7_mocked_and_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_live_gene_cache()
    calls: list[tuple[str, float]] = []

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        calls.append((url, timeout))
        if "rest.uniprot.org" in url:
            return _FakeHTTPResponse(_mock_myh7_uniprot())
        if "esearch.fcgi" in url:
            return _FakeHTTPResponse(_mock_myh7_esearch())
        if "esummary.fcgi" in url:
            return _FakeHTTPResponse(_mock_myh7_esummary())
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    panel = fetch_live_gene_panel("myh7")
    assert len(calls) == 3
    assert all(t <= 8.0 for _, t in calls)
    assert "gene_exact%3AMYH7" in calls[0][0]
    assert "organism_id%3A9606" in calls[0][0]
    assert "reviewed%3Atrue" in calls[0][0]
    assert "MYH7%5Bgene%5D" in calls[1][0]
    assert "missense_variant" in calls[1][0]

    assert panel["gene_symbol"] == "MYH7"
    assert panel["uniprot_acc"] == "P12883"
    assert panel["protein_name"] == "Myosin-7"
    assert panel["length"] == 1935
    assert panel["source"] == "live_uniprot_clinvar"
    assert panel["has_saturation_landscape"] is False

    domain_types = {d["type"] for d in panel["domains"]}
    assert domain_types == {"Domain", "Binding site", "Region", "Active site"}
    assert any(d["description"] == "ATP" for d in panel["domains"])

    # Nonsense (p.Gly34Ter) is skipped; 2 missense variants retained
    assert len(panel["clinvar_variants"]) == 2
    r403q, r908c = panel["clinvar_variants"]
    assert r403q["hgvs_p"] == "p.Arg403Gln"
    assert r403q["aa_pos"] == 403
    assert r403q["clinvar_label"] == 1
    assert r403q["review_stars"] == 3
    assert r403q["trait_name"] == "Hypertrophic cardiomyopathy 1"
    assert r403q["in_functional_domain"] is True
    assert r403q["domain_name"] == "Myosin motor"

    assert r908c["hgvs_p"] == "p.Arg908Cys"
    assert r908c["clinvar_label"] is None
    assert r908c["review_stars"] == 1
    assert r908c["trait_name"] == "Dilated cardiomyopathy"

    # Second call uses in-memory cache (no new urlopen calls)
    cached = fetch_live_gene_panel("MYH7")
    assert cached["uniprot_acc"] == "P12883"
    assert len(calls) == 3


def test_fetch_live_gene_panel_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_live_gene_cache()

    with pytest.raises(ValueError):
        fetch_live_gene_panel("BAD GENE!")

    def fake_empty(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        return _FakeHTTPResponse({"results": []})

    monkeypatch.setattr("urllib.request.urlopen", fake_empty)
    with pytest.raises(KeyError, match="not found"):
        fetch_live_gene_panel("UNKNOWN99")

    def fake_offline(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", fake_offline)
    with pytest.raises(RuntimeError, match="failed"):
        fetch_live_gene_panel("BRCA1")


def _mock_egfr_uniprot() -> dict[str, Any]:
    return {
        "results": [
            {
                "primaryAccession": "P00533",
                "proteinDescription": {
                    "recommendedName": {"fullName": {"value": "Epidermal growth factor receptor"}}
                },
                "sequence": {"value": "M" * 1210, "length": 1210},
                "features": [
                    {
                        "type": "Domain",
                        "location": {"start": {"value": 712}, "end": {"value": 979}},
                        "description": "Protein kinase",
                    },
                    {
                        "type": "Active site",
                        "location": {"start": {"value": 837}, "end": {"value": 837}},
                        "description": "Proton acceptor",
                    },
                ],
            }
        ]
    }


def _mock_egfr_esearch() -> dict[str, Any]:
    return {"esearchresult": {"idlist": ["16609", "16610"]}}


def _mock_egfr_esummary() -> dict[str, Any]:
    return {
        "result": {
            "uids": ["16609", "16610"],
            "16609": {
                "accession": "VCV000016609",
                "title": "NM_005228.5(EGFR):c.2573T>G (p.Leu858Arg)",
                "germline_classification": {
                    "description": "Pathogenic",
                    "review_status": "reviewed by expert panel",
                    "trait_set": [{"trait_name": "Non-small cell lung cancer"}],
                },
            },
            "16610": {
                "accession": "VCV000016610",
                "title": "NM_005228.5(EGFR):c.2369C>T (p.Thr790Met)",
                "germline_classification": {
                    "description": "Likely pathogenic",
                    "review_status": "criteria provided, multiple submitters, no conflicts",
                    "trait_set": [{"trait_name": "Lung adenocarcinoma"}],
                },
            },
        }
    }


def test_api_live_gene_endpoints_and_studio_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_live_gene_cache()
    svc = get_studio_service()

    tp53 = svc.live_gene_detail("TP53")
    assert tp53["source"] == "local_esm2_cohort"
    assert tp53["has_saturation_landscape"] is True
    assert tp53["uniprot_acc"] == "P04637"

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "rest.uniprot.org" in url:
            if "UNKNOWN99" in url:
                return _FakeHTTPResponse({"results": []})
            if "OFFLINEGENE" in url:
                raise urllib.error.URLError("offline")
            if "EGFR" in url:
                return _FakeHTTPResponse(_mock_egfr_uniprot())
            return _FakeHTTPResponse(_mock_myh7_uniprot())
        if "esearch.fcgi" in url:
            if "EGFR" in url:
                return _FakeHTTPResponse(_mock_egfr_esearch())
            return _FakeHTTPResponse(_mock_myh7_esearch())
        if "esummary.fcgi" in url:
            if "16609" in url:
                return _FakeHTTPResponse(_mock_egfr_esummary())
            return _FakeHTTPResponse(_mock_myh7_esummary())
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    if importlib.util.find_spec("fastapi") is not None and app is not None:
        from fastapi.testclient import TestClient

        client = TestClient(app)

        tp53_resp = client.get("/api/variants/live-gene/TP53")
        assert tp53_resp.status_code == 200
        assert tp53_resp.json()["source"] == "local_esm2_cohort"

        myh7_resp = client.get("/api/variants/live-gene/MYH7")
        assert myh7_resp.status_code == 200
        myh7_data = myh7_resp.json()
        assert myh7_data["source"] == "local_esm2_cohort"
        assert myh7_data["uniprot_acc"] == "P12883"
        assert myh7_data["has_saturation_landscape"] is False

        egfr_resp = client.get("/api/variants/live-gene/EGFR")
        assert egfr_resp.status_code == 200
        egfr_data = egfr_resp.json()
        assert egfr_data["source"] == "live_uniprot_clinvar"
        assert egfr_data["uniprot_acc"] == "P00533"
        assert egfr_data["has_saturation_landscape"] is False
        assert len(egfr_data["clinvar_variants"]) == 2
        assert egfr_data["clinvar_variants"][1]["hgvs_p"] == "p.Leu858Arg"

        assert client.get("/api/variants/live-gene/UNKNOWN99").status_code == 404
        assert client.get("/api/variants/live-gene/OFFLINEGENE").status_code == 404

        html = client.get("/").text
        assert "clingen-omics v2.0" in html
        assert '<meta name="color-scheme" content="light dark">' in html
        assert 'role="tablist"' in html
        assert 'role="region"' in html
        assert "TRANSLATIONAL GENOMICS & SINGLE-CELL STUDIO" not in html
        assert "Why Standard Clinical Variant" not in html
        assert "Benchmarks" in html
