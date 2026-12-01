"""Meta ESM-2 650M masked-marginal protein language model scorer & landscape loader.

Computes exact masked-marginal log-likelihood ratios:
    Delta LLR(i, ref -> alt) = log P(alt | x_\\i) - log P(ref | x_\\i)
by masking residue `i` so wild-type identity has zero self-leakage, alongside
20-amino-acid Shannon site entropy and wild-type log-probability.

Supports sliding centered 1,022-aa context windows for arbitrarily long human
proteins (e.g., BRCA2, SCN1A, MYH7). Heavy dependencies (`torch`, `transformers`)
are imported lazily so offline CPU inference, API serving, and benchmarks run
without requiring a GPU runtime.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from clingen_omics.variants.features import AMINO_ACIDS

DEFAULT_ESM2_MODEL = "facebook/esm2_t33_650M_UR50D"
DEFAULT_MAX_RESIDUES = 1022
DEFAULT_LANDSCAPES_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "esm2_saturation_landscapes.npz"
)
DEFAULT_UNIPROT_META_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "uniprot_gene_metadata.json"
)


def compute_centered_window(
    sequence: str,
    pos_1based: int,
    max_residues: int = DEFAULT_MAX_RESIDUES,
) -> tuple[str, int, int]:
    """Extract a centered residue window of length `<= max_residues` around `pos_1based`.

    Returns:
        `(window_seq, window_start_0based, local_pos_0based)`
    """
    seq = sequence.strip().upper()
    length = len(seq)
    if length == 0:
        raise ValueError("Protein sequence cannot be empty.")
    if pos_1based < 1 or pos_1based > length:
        raise ValueError(f"1-based position {pos_1based} out of bounds for length {length}.")
    if max_residues < 1:
        raise ValueError(f"max_residues must be >= 1, got {max_residues}.")

    idx0 = pos_1based - 1
    if length <= max_residues:
        return seq, 0, idx0

    half = max_residues // 2
    start = max(0, min(length - max_residues, idx0 - half))
    end = start + max_residues
    return seq[start:end], start, idx0 - start


def shannon_entropy_bits(probs: np.ndarray) -> float:
    """Compute Shannon entropy H = -sum(p * log2(p)) in bits for a probability vector."""
    p = np.asarray(probs, dtype=np.float64)
    p = p / max(float(np.sum(p)), 1e-12)
    mask = p > 1e-12
    return float(-np.sum(p[mask] * np.log2(p[mask])))


class ESM2VariantScorer:
    """GPU/CPU masked-marginal scorer backed by Meta `ESM-2 650M` (`EsmForMaskedLM`)."""

    def __init__(
        self,
        model_name: str = DEFAULT_ESM2_MODEL,
        max_residues: int = DEFAULT_MAX_RESIDUES,
        batch_size: int = 32,
        device: str | None = None,
        local_files_only: bool | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_residues = max_residues
        self.batch_size = batch_size
        self.device_override = device
        self.local_files_only = local_files_only
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str | None = None
        self._aa_token_ids: dict[str, int] | None = None

    def load(self) -> "ESM2VariantScorer":
        """Lazily load tokenizer and model weights onto GPU (fp16) or CPU (fp32)."""
        if self._model is not None:
            return self

        try:
            import torch
            from transformers import AutoTokenizer, EsmForMaskedLM
        except ImportError as exc:
            raise ImportError(
                "ESM2VariantScorer requires `torch` and `transformers` to run live protein LM inference."
            ) from exc

        device = self.device_override
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device

        def _load_with_flag(local_only: bool) -> tuple[Any, Any]:
            tok = AutoTokenizer.from_pretrained(self.model_name, local_files_only=local_only)
            mdl = EsmForMaskedLM.from_pretrained(self.model_name, local_files_only=local_only)
            return tok, mdl

        if self.local_files_only is not None:
            tok, mdl = _load_with_flag(self.local_files_only)
        else:
            try:
                tok, mdl = _load_with_flag(True)
            except Exception:
                tok, mdl = _load_with_flag(False)

        if device.startswith("cuda"):
            mdl = mdl.half().to(device)
        else:
            mdl = mdl.to(device)
        mdl.eval()

        self._tokenizer = tok
        self._model = mdl
        self._aa_token_ids = {
            aa: int(tok.convert_tokens_to_ids(aa)) for aa in AMINO_ACIDS
        }
        return self

    def score_positions(
        self,
        sequence: str,
        positions_1based: Sequence[int],
    ) -> dict[int, dict[str, Any]]:
        """Score masked 20-AA log-probabilities at a collection of 1-based positions.

        Returns a mapping `pos_1based -> {"log_probs_20": np.ndarray(20,), "wt_log_prob": float, "site_entropy": float}`.
        """
        self.load()
        import torch

        seq = sequence.strip().upper()
        unique_pos = sorted({int(p) for p in positions_1based})
        if not unique_pos:
            return {}

        tok = self._tokenizer
        mdl = self._model
        mask_id = int(tok.mask_token_id)
        aa_ids = [self._aa_token_ids[aa] for aa in AMINO_ACIDS]
        aa_to_idx = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}

        win_cache: dict[tuple[int, int], list[int]] = {}
        tasks: list[tuple[int, list[int], int]] = []
        for pos in unique_pos:
            w_seq, w_start, local_pos = compute_centered_window(
                seq, pos, max_residues=self.max_residues
            )
            w_key = (w_start, len(w_seq))
            if w_key not in win_cache:
                enc = tok(w_seq, add_special_tokens=True, return_attention_mask=False)
                win_cache[w_key] = enc["input_ids"]
            base_ids = list(win_cache[w_key])
            tok_pos = local_pos + 1  # +1 for <cls>
            base_ids[tok_pos] = mask_id
            tasks.append((pos, base_ids, tok_pos))

        tasks_by_len: dict[int, list[tuple[int, list[int], int]]] = {}
        for item in tasks:
            tasks_by_len.setdefault(len(item[1]), []).append(item)

        results: dict[int, dict[str, Any]] = {}
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 1)

        with torch.no_grad():
            for _seq_len, group in tasks_by_len.items():
                for start_idx in range(0, len(group), self.batch_size):
                    batch = group[start_idx : start_idx + self.batch_size]
                    input_ids = torch.tensor(
                        [b[1] for b in batch], dtype=torch.long, device=self._device
                    )
                    attention_mask = (input_ids != pad_id).long()
                    logits = mdl(input_ids=input_ids, attention_mask=attention_mask).logits
                    tok_positions = torch.tensor(
                        [b[2] for b in batch], dtype=torch.long, device=self._device
                    )
                    batch_indices = torch.arange(len(batch), device=self._device)
                    pos_logits = logits[batch_indices, tok_positions, :].float()
                    aa_logits = pos_logits[:, aa_ids]
                    aa_log_probs = torch.log_softmax(aa_logits, dim=-1).cpu().numpy()
                    aa_probs = np.exp(aa_log_probs)

                    for row_i, (pos, _, _) in enumerate(batch):
                        ref_aa = seq[pos - 1]
                        lp20 = aa_log_probs[row_i].astype(np.float32)
                        wt_lp = (
                            float(lp20[aa_to_idx[ref_aa]])
                            if ref_aa in aa_to_idx
                            else float(np.min(lp20))
                        )
                        ent = shannon_entropy_bits(aa_probs[row_i])
                        results[pos] = {
                            "log_probs_20": lp20,
                            "wt_log_prob": wt_lp,
                            "site_entropy": ent,
                        }
        return results

    def score_variants(
        self,
        sequence: str,
        variants: Sequence[tuple[int, str, str]],
    ) -> list[dict[str, float]]:
        """Score `(pos_1based, ref_aa, alt_aa)` variants on a protein sequence.

        Strictly validates `sequence[pos - 1] == ref_aa`.
        """
        seq = sequence.strip().upper()
        aa_to_idx = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}
        positions: list[int] = []
        for pos, ref_aa, alt_aa in variants:
            p = int(pos)
            r = ref_aa.strip().upper()
            a = alt_aa.strip().upper()
            if p < 1 or p > len(seq):
                raise ValueError(f"Position {p} outside sequence length {len(seq)}.")
            if seq[p - 1] != r:
                raise ValueError(
                    f"Reference mismatch at position {p}: sequence has {seq[p - 1]!r}, got {r!r}."
                )
            if r not in aa_to_idx or a not in aa_to_idx:
                raise ValueError(f"Unsupported amino acid substitution {r}->{a}.")
            positions.append(p)

        site_scores = self.score_positions(seq, positions)
        out: list[dict[str, float]] = []
        for pos, ref_aa, alt_aa in variants:
            p = int(pos)
            r = ref_aa.strip().upper()
            a = alt_aa.strip().upper()
            site = site_scores[p]
            lp20 = site["log_probs_20"]
            ref_lp = float(lp20[aa_to_idx[r]])
            alt_lp = float(lp20[aa_to_idx[a]])
            out.append(
                {
                    "esm2_delta_llr": float(alt_lp - ref_lp),
                    "esm2_wt_logprob": ref_lp,
                    "esm2_alt_logprob": alt_lp,
                    "esm2_site_entropy": float(site["site_entropy"]),
                }
            )
        return out

    def score_saturation_landscape(self, sequence: str) -> dict[str, np.ndarray]:
        """Compute full `20 x L` masked-marginal Delta-LLR matrix for a protein."""
        seq = sequence.strip().upper()
        length = len(seq)
        site_scores = self.score_positions(seq, range(1, length + 1))

        delta_llr = np.zeros((len(AMINO_ACIDS), length), dtype=np.float16)
        site_entropy = np.zeros(length, dtype=np.float16)
        wt_logprob = np.zeros(length, dtype=np.float16)

        for pos in range(1, length + 1):
            col = pos - 1
            site = site_scores[pos]
            lp20 = site["log_probs_20"]
            wt_lp = float(site["wt_log_prob"])
            delta_llr[:, col] = (lp20 - wt_lp).astype(np.float16)
            site_entropy[col] = np.float16(site["site_entropy"])
            wt_logprob[col] = np.float16(wt_lp)

        return {
            "delta_llr": delta_llr,
            "site_entropy": site_entropy,
            "wt_logprob": wt_logprob,
        }


def load_uniprot_metadata(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load cached UniProt gene sequences, accessions, constraint, and functional domains."""
    target = Path(path) if path is not None else DEFAULT_UNIPROT_META_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"UniProt gene metadata JSON not found at {target}. Run scripts/fetch_real_clinvar_esm2.py."
        )
    return json.loads(target.read_text(encoding="utf-8"))


def load_saturation_landscape(
    gene_symbol: str,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Load precomputed 20xL ESM-2 650M saturation mutagenesis landscape for a gene."""
    gene = gene_symbol.strip().upper()
    target = Path(path) if path is not None else DEFAULT_LANDSCAPES_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"Saturation landscapes NPZ not found at {target}. Run scripts/fetch_real_clinvar_esm2.py."
        )
    with np.load(target, allow_pickle=False) as data:
        key_llr = f"{gene}__delta_llr"
        if key_llr not in data:
            available = sorted({k.split("__", 1)[0] for k in data.files})
            raise KeyError(
                f"No precomputed ESM-2 saturation landscape for {gene!r}. Available: {available}"
            )
        delta_llr = np.asarray(data[key_llr], dtype=np.float32)
        site_entropy = np.asarray(data[f"{gene}__site_entropy"], dtype=np.float32)
        wt_logprob = np.asarray(data[f"{gene}__wt_logprob"], dtype=np.float32)
        sequence = str(data[f"{gene}__sequence"].item())

    return {
        "gene_symbol": gene,
        "amino_acids": list(AMINO_ACIDS),
        "sequence": sequence,
        "length": len(sequence),
        "delta_llr": delta_llr,
        "site_entropy": site_entropy,
        "wt_logprob": wt_logprob,
    }


def list_available_landscapes(path: str | Path | None = None) -> list[str]:
    """Return sorted list of gene symbols with precomputed 20xL ESM-2 landscapes."""
    target = Path(path) if path is not None else DEFAULT_LANDSCAPES_PATH
    if not target.exists():
        return []
    with np.load(target, allow_pickle=False) as data:
        return sorted({k.split("__", 1)[0] for k in data.files if k.endswith("__delta_llr")})
