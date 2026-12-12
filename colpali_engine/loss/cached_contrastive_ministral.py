"""ColBERT MaxSim scoring used by ColMinistral3 (query x page relevance scores)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.utils.checkpoint
from torch import Tensor


# ---------------------------------------------------------------------------
# Scoring — chunked to avoid materializing (B_q, B_d, seq_q, seq_d) at once
# ---------------------------------------------------------------------------

def _maxsim_chunk(
    q_chunk: Tensor,                         # (chunk, seq_q, dim)
    doc_embs: Tensor,                        # (B_d, seq_d, dim)
    q_mask_chunk: Optional[Tensor],          # (chunk, seq_q) bool, True = valid token
    doc_mask: Optional[Tensor],              # (B_d, seq_d)   bool, True = valid token
) -> Tensor:
    raw = torch.einsum("qid,pjd->qpij", q_chunk, doc_embs)          # (chunk, B_d, seq_q, seq_d)
    if doc_mask is not None:
        # Padded doc tokens must never win the max (a zero vector would floor it at 0)
        raw = raw.masked_fill(~doc_mask[None, :, None, :], float("-inf"))
    best = raw.amax(dim=-1)                                          # (chunk, B_d, seq_q)
    if q_mask_chunk is not None:
        best = best * q_mask_chunk[:, None, :].to(best.dtype)
    return best.sum(dim=-1)                                          # (chunk, B_d)  — SUM over query tokens


def _compute_scores(
    query_embs: Tensor,                      # (B_q, seq_q, dim)
    doc_embs: Tensor,                        # (B_d, seq_d, dim)
    normalize: bool = True,
    norm_tol: float = 1e-3,
    chunk_size: int = 32,
    query_mask: Optional[Tensor] = None,     # (B_q, seq_q), True/1 = valid token
    doc_mask: Optional[Tensor] = None,       # (B_d, seq_d), True/1 = valid token
) -> Tuple[Tensor, Tensor]:
    """
    Compute ColBERT MaxSim scores with chunked einsum, in fp32.

    score(q, d) = sum over valid query tokens i of max over valid doc tokens j of <q_i, d_j>

    Processes `chunk_size` query rows at a time. When gradients are needed, each chunk
    is wrapped in a (non-reentrant) checkpoint so its (chunk, B_d, seq_q, seq_d) tensor
    is recomputed during backward instead of being kept alive for every chunk:

        peak_memory ≈ chunk_size × B_d × seq_q × seq_d × 4 bytes

    Mathematically identical to the unchunked computation — no approximation.

    Masks: padded doc tokens are set to -inf before the max; padded query tokens
    contribute 0 to the sum. Without masks the legacy behaviour is kept (padded
    vectors are zero vectors).

    Returns
    -------
    scores  : Tensor (B_q, B_d), fp32
    lengths : Tensor (B_q,)
    """
    B_q = query_embs.size(0)

    query_embs = query_embs.float()
    doc_embs = doc_embs.float()
    q_mask = query_mask.bool() if query_mask is not None else None
    d_mask = doc_mask.bool() if doc_mask is not None else None

    if q_mask is not None:
        lengths = q_mask.sum(dim=1).float().clamp(min=1)
    else:
        lengths = (query_embs[:, :, 0] != 0).sum(dim=1).float().clamp(min=1)

    needs_grad = torch.is_grad_enabled() and (query_embs.requires_grad or doc_embs.requires_grad)
    chunks = []
    for q_start in range(0, B_q, chunk_size):
        q_end = min(q_start + chunk_size, B_q)
        args = (
            query_embs[q_start:q_end],
            doc_embs,
            q_mask[q_start:q_end] if q_mask is not None else None,
            d_mask,
        )
        if needs_grad:
            chunks.append(torch.utils.checkpoint.checkpoint(_maxsim_chunk, *args, use_reentrant=False))
        else:
            chunks.append(_maxsim_chunk(*args))
    scores = torch.cat(chunks, dim=0)

    if normalize:
        scores = scores / lengths.unsqueeze(1)
        mn, mx = torch.aminmax(scores)
        if mn < -norm_tol or mx > 1 + norm_tol:
            print(
                f"⚠️  Scores out of bounds after normalization: "
                f"min={mn.item():.4f}, max={mx.item():.4f}"
            )

    return scores, lengths
