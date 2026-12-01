"""FastAPI backend and pure-Python service layer for the Clinical Genomics Studio."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from clingen_omics.benchmark import run_singlecell_benchmark, run_variant_benchmark
from clingen_omics.singlecell.cohort import INTERFERON_GENES, load_pbmc_cohort
from clingen_omics.singlecell.pseudobulk_classifier import compute_volcano_de
from clingen_omics.singlecell.qc_and_hvg import filter_qc_cells, normalize_log_cp10k
from clingen_omics.variants.clingen_svi import assign_svi_code
from clingen_omics.variants.conformal_vus import map_conformal_set_to_acmg
from clingen_omics.variants.esm2_scorer import (
    list_available_landscapes,
    load_saturation_landscape,
    load_uniprot_metadata,
)
from clingen_omics.variants.live_lookup import fetch_live_gene_panel
from clingen_omics.variants.vcf_annotator import ClinicalVariantAnnotator

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_INDEX_PATH = Path(__file__).resolve().parent / "web" / "index.html"
BENCHMARK_JSON_PATH = REPO_ROOT / "benchmarks" / "leakage_study_results.json"


class StudioService:
    """Cached clinical variant, ESM-2 landscape, and GSE96583 single-cell service."""

    def __init__(self) -> None:
        self.annotator = ClinicalVariantAnnotator.from_artifacts()
        self.cohort_df = self.annotator.cohort_df.copy()
        self.uniprot_meta = self.annotator.uniprot_meta
        self.landscapes = self.annotator.landscapes
        self.available_landscapes = list_available_landscapes()
        self.pbmc = load_pbmc_cohort()

        # Pre-score all cohort variants with the fitted annotator models
        X = self.annotator.extractor.transform(self.cohort_df)
        probs = self.annotator.classifier.predict_proba(X)[:, 1]
        sets = self.annotator.conformal.predict_sets(probs)
        lrs = self.annotator.svi.predict_lr_plus(probs)

        self.cohort_df["prob_pathogenic"] = np.round(probs, 4)
        self.cohort_df["triage_tier"] = [map_conformal_set_to_acmg(s) for s in sets]
        self.cohort_df["local_lr_plus"] = np.round(lrs, 3)
        self.cohort_df["svi_code"] = [assign_svi_code(float(v)) for v in lrs]

        self._benchmark_cache: dict[str, Any] | None = None
        self._singlecell_cache: dict[str, Any] | None = None

    def _load_or_compute_benchmarks(self) -> dict[str, Any]:
        if self._benchmark_cache is not None:
            return self._benchmark_cache
        if BENCHMARK_JSON_PATH.exists():
            self._benchmark_cache = json.loads(BENCHMARK_JSON_PATH.read_text(encoding="utf-8"))
            return self._benchmark_cache
        self._benchmark_cache = {
            "module_a_variants": run_variant_benchmark(df=self.cohort_df),
            "module_b_singlecell": run_singlecell_benchmark(cohort=self.pbmc),
        }
        return self._benchmark_cache

    def healthz(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "2.0.0",
            "n_variants": int(len(self.cohort_df)),
            "n_genes": int(self.cohort_df["gene_symbol"].nunique()),
            "n_families": int(self.cohort_df["gene_family"].nunique()),
            "n_pbmc_cells": int(self.pbmc.n_cells),
            "landscape_genes": self.available_landscapes,
        }

    def variants_summary(self) -> dict[str, Any]:
        bench = self._load_or_compute_benchmarks()["module_a_variants"]
        gene_list = sorted(self.uniprot_meta.keys())
        return {
            "n_variants": int(len(self.cohort_df)),
            "n_pathogenic": int((self.cohort_df["clinvar_label"] == 1).sum()),
            "n_benign": int((self.cohort_df["clinvar_label"] == 0).sum()),
            "n_genes": int(self.cohort_df["gene_symbol"].nunique()),
            "n_families": int(self.cohort_df["gene_family"].nunique()),
            "genes": gene_list,
            "landscape_genes": self.available_landscapes,
            "benchmarks": bench,
        }

    def search_variants(self, query: str = "", limit: int = 50) -> dict[str, Any]:
        q = query.strip().lower()
        limit_clamped = max(1, min(200, int(limit)))
        df = self.cohort_df
        if q:
            mask = (
                df["gene_symbol"].astype(str).str.lower().str.contains(q, regex=False)
                | df["hgvs_p"].astype(str).str.lower().str.contains(q, regex=False)
                | df["variant_id"].astype(str).str.lower().str.contains(q, regex=False)
                | df["gene_family"].astype(str).str.lower().str.contains(q, regex=False)
                | df["clinical_significance"].astype(str).str.lower().str.contains(q, regex=False)
                | df["trait_name"].astype(str).str.lower().str.contains(q, regex=False)
            )
            sub = df.loc[mask]
        else:
            sub = df

        cols = [
            "variant_id",
            "gene_symbol",
            "gene_family",
            "hgvs_p",
            "aa_pos",
            "clinvar_label",
            "clinical_significance",
            "review_stars",
            "in_functional_domain",
            "domain_name",
            "esm2_delta_llr",
            "esm2_site_entropy",
            "prob_pathogenic",
            "triage_tier",
            "svi_code",
            "local_lr_plus",
            "chr",
            "grch38_pos",
        ]
        records = sub.head(limit_clamped)[cols].to_dict(orient="records")
        return {
            "query": query,
            "total_matches": int(len(sub)),
            "returned": len(records),
            "variants": records,
        }

    def protein_detail(self, gene: str) -> dict[str, Any]:
        g = gene.strip().upper()
        if g not in self.uniprot_meta:
            raise KeyError(f"Unknown gene {gene!r} in curated 45-gene panel.")

        meta = self.uniprot_meta[g]
        g_df = self.cohort_df[self.cohort_df["gene_symbol"] == g].sort_values("aa_pos")
        pins = g_df[
            [
                "variant_id",
                "hgvs_p",
                "aa_pos",
                "ref_aa",
                "alt_aa",
                "clinvar_label",
                "clinical_significance",
                "review_stars",
                "trait_name",
                "in_functional_domain",
                "domain_name",
                "esm2_delta_llr",
                "esm2_site_entropy",
                "prob_pathogenic",
                "triage_tier",
                "svi_code",
                "local_lr_plus",
            ]
        ].to_dict(orient="records")

        payload: dict[str, Any] = {
            "gene_symbol": g,
            "uniprot_acc": meta["uniprot_acc"],
            "protein_name": meta["protein_name"],
            "gene_family": meta["gene_family"],
            "length": int(meta["length"]),
            "gnomad_constraint": meta["gnomad_constraint"],
            "domains": meta["domains"],
            "clinvar_variants": pins,
            "has_saturation_landscape": g in self.landscapes,
        }
        if g in self.landscapes:
            land = self.landscapes[g]
            payload["landscape"] = {
                "amino_acids": land["amino_acids"],
                "sequence": land["sequence"],
                "delta_llr": np.round(land["delta_llr"], 3).tolist(),
                "site_entropy": np.round(land["site_entropy"], 3).tolist(),
                "wt_logprob": np.round(land["wt_logprob"], 3).tolist(),
            }
        return payload

    def live_gene_detail(self, gene: str) -> dict[str, Any]:
        g = gene.strip().upper()
        if g in self.uniprot_meta:
            payload = self.protein_detail(g)
            payload["source"] = "local_esm2_cohort"
            return payload
        return fetch_live_gene_panel(g)

    def triage_vcf(self, text: str) -> dict[str, Any]:
        results = self.annotator.score_text(text)
        return {"count": len(results), "results": results}

    def singlecell_summary(self) -> dict[str, Any]:
        if self._singlecell_cache is not None:
            return self._singlecell_cache

        bench = self._load_or_compute_benchmarks()["module_b_singlecell"]
        counts_qc, obs_qc, qc_summary = filter_qc_cells(
            self.pbmc.counts, self.pbmc.obs, self.pbmc.gene_names
        )
        norm_qc = normalize_log_cp10k(counts_qc)
        gene_list = self.pbmc.gene_names.tolist()
        isg15_idx = gene_list.index("ISG15") if "ISG15" in gene_list else None

        tsne_points: list[dict[str, Any]] = []
        has_tsne = "tsne1" in obs_qc.columns and "tsne2" in obs_qc.columns
        for idx, row in enumerate(obs_qc.itertuples(index=False)):
            pt: dict[str, Any] = {
                "cell_id": str(row.cell_id),
                "donor_id": str(row.donor_id),
                "condition": str(getattr(row, "condition", "stim" if row.disease_status == 1 else "ctrl")),
                "cell_type": str(row.cell_type),
                "tsne1": round(float(row.tsne1), 3) if has_tsne else 0.0,
                "tsne2": round(float(row.tsne2), 3) if has_tsne else 0.0,
            }
            if isg15_idx is not None:
                pt["isg15_expr"] = round(float(norm_qc[idx, isg15_idx]), 3)
            tsne_points.append(pt)

        volcano_df = compute_volcano_de(self.pbmc)
        ifn_set = set(INTERFERON_GENES)
        volcano_records = []
        for rec in volcano_df.head(300).to_dict(orient="records"):
            volcano_records.append(
                {
                    "gene": str(rec["gene"]),
                    "log2_fc": float(rec["log2_fc"]),
                    "neg_log10_fdr": min(float(rec["neg_log10_fdr"]), 300.0),
                    "fdr": float(rec["fdr"]),
                    "mean_ctrl_cp10k": float(rec["mean_ctrl_cp10k"]),
                    "mean_stim_cp10k": float(rec["mean_stim_cp10k"]),
                    "is_interferon": str(rec["gene"]) in ifn_set,
                }
            )

        self._singlecell_cache = {
            "dataset": "NCBI GEO GSE96583 (Kang et al. Nature Biotech 2018)",
            "n_donors": int(self.pbmc.obs["donor_id"].nunique()),
            "donor_ids": sorted(self.pbmc.obs["donor_id"].astype(str).unique().tolist()),
            "n_samples": int(bench["n_samples"]),
            "n_genes": int(self.pbmc.n_genes),
            "qc_summary": qc_summary,
            "benchmarks": bench,
            "tsne_points": tsne_points,
            "volcano_genes": volcano_records,
        }
        return self._singlecell_cache


@lru_cache(maxsize=1)
def get_studio_service() -> StudioService:
    """Return cached `StudioService` singleton."""
    return StudioService()


def create_app() -> Any:
    """Build FastAPI application when `fastapi` is installed, else return None."""
    try:
        from fastapi import Body, FastAPI, HTTPException, Query
        from fastapi.responses import HTMLResponse
    except ImportError:
        return None

    app = FastAPI(
        title="clingen-omics v2.0 Clinical Genomics Studio",
        version="2.0.0",
        description="Real ClinVar + ESM-2 650M + ClinGen SVI + GSE96583 PBMC Studio",
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not WEB_INDEX_PATH.exists():
            raise HTTPException(status_code=404, detail="Studio UI HTML not found.")
        return HTMLResponse(WEB_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return get_studio_service().healthz()

    @app.get("/api/variants/summary")
    def variants_summary() -> dict[str, Any]:
        return get_studio_service().variants_summary()

    @app.get("/api/variants/search")
    def variants_search(
        q: str = Query(default="", description="Gene, HGVS, ClinVar ID, or trait query"),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        return get_studio_service().search_variants(query=q, limit=limit)

    @app.get("/api/variants/protein/{gene}")
    def protein_detail(gene: str) -> dict[str, Any]:
        try:
            return get_studio_service().protein_detail(gene)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/variants/live-gene/{gene}")
    def live_gene_detail(gene: str) -> dict[str, Any]:
        try:
            return get_studio_service().live_gene_detail(gene)
        except (KeyError, LookupError, ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/variants/triage-vcf")
    def triage_vcf(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        text = str(payload.get("text") or payload.get("lines") or "")
        if not text.strip():
            raise HTTPException(status_code=400, detail="Missing 'text' field with HGVS/VCF lines.")
        try:
            return get_studio_service().triage_vcf(text)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/singlecell/summary")
    def singlecell_summary() -> dict[str, Any]:
        return get_studio_service().singlecell_summary()

    return app


app = create_app()
