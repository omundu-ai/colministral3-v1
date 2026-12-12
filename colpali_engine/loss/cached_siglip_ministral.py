"""
Training losses of ColMinistral3, on top of GradCache (memory: the encoders run in mini-batches, the loss sees the
whole batch).

  - CachedContrastiveMinistral: GradCache for a ColBERT-style MaxSim model (cross-entropy over in-batch pairs).
  - CachedSigLIPMinistral: the loss used to train the released models: SigLIP sigmoid loss on MaxSim scores
    (sum over query tokens), learnable scale and bias, in-batch negatives gathered over all GPUs, optional hard
    negative pages, negative questions and false-negative masking (see its docstring).

MaxSim scoring (_compute_scores) is the one of the inference package (cached_contrastive_ministral.py).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from functools import partial
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import tqdm
from torch import Tensor, nn
from torch.utils.checkpoint import get_device_states, set_device_states

from colpali_engine.loss.cached_contrastive_ministral import _compute_scores


# ---------------------------------------------------------------------------
# Random state context (identical to PyLate)
# ---------------------------------------------------------------------------

class RandContext:
    """Saves and restores PyTorch random state for exact forward replay."""

    def __init__(self, *tensors) -> None:
        self.fwd_cpu_state = torch.get_rng_state()
        self.fwd_gpu_devices, self.fwd_gpu_states = get_device_states(*tensors)

    def __enter__(self) -> None:
        self._fork = torch.random.fork_rng(devices=self.fwd_gpu_devices, enabled=True)
        self._fork.__enter__()
        torch.set_rng_state(self.fwd_cpu_state)
        set_device_states(self.fwd_gpu_devices, self.fwd_gpu_states)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._fork.__exit__(exc_type, exc_val, exc_tb)
        self._fork = None


def _filter_high_negatives(
    scores: Tensor,
    batch_size: int,
    filter_threshold: float = 0.95,
    filter_factor: float = 0.5,
) -> None:
    idx = torch.arange(batch_size, device=scores.device)
    pos_scores = scores[idx, idx]
    thresh = filter_threshold * pos_scores.unsqueeze(1)
    mask = scores > thresh
    mask[idx, idx] = False
    scores[mask] *= filter_factor


# ---------------------------------------------------------------------------
# Minibatch slicing helpers
# ---------------------------------------------------------------------------

def _slice_feature(feature: Dict[str, Tensor], begin: int, end: int) -> Dict[str, Tensor]:
    return {k: v[begin:end] if isinstance(v, Tensor) else v for k, v in feature.items()}


def _batch_size_of(feature: Dict[str, Tensor]) -> int:
    for v in feature.values():
        if isinstance(v, Tensor):
            return v.size(0)
    raise ValueError("Feature dict contains no tensors.")


# ---------------------------------------------------------------------------
# Backward hook
# ---------------------------------------------------------------------------

def _backward_hook(
    grad_output: Tensor,
    sentence_features: List[Dict[str, Tensor]],
    loss_obj: "CachedContrastiveMinistral",
) -> None:
    assert loss_obj.cache is not None
    assert loss_obj.random_states is not None

    with torch.enable_grad():
        for feat_idx, (sentence_feature, grads, random_states) in enumerate(zip(
            sentence_features, loss_obj.cache, loss_obj.random_states
        )):
            for (reps_mb, _), grad_mb in zip(
                loss_obj._embed_minibatch_iter(
                    sentence_feature=sentence_feature,
                    with_grad=True,
                    copy_random_state=False,
                    random_states=random_states,
                ),
                grads,
            ):
                surrogate = torch.dot(reps_mb.flatten(), grad_mb.flatten()) * grad_output
                if surrogate.requires_grad:   # e.g. --train-projector-only: queries have no trainable path
                    surrogate.backward()


# ---------------------------------------------------------------------------
# Main loss class
# ---------------------------------------------------------------------------

class CachedContrastiveMinistral(nn.Module):
    """
    GradCache-style cached contrastive loss for ColMinistral.

    Parameters
    ----------
    model : nn.Module
    mini_batch_size : int
        Chunk size for GradCache encoding. Controls encoder memory per forward pass.
    score_chunk_size : int
        Chunk size for chunked ColBERT scoring (query dimension).
        Peak einsum memory = score_chunk_size × B_d × seq_q × seq_d × 2 bytes.
        Default 32 is safe for B=256 on A100 40GB.
        Raise to 64-128 on H200 for better throughput.
    temperature : float
    normalize_scores : bool
    pos_aware_negative_filtering : bool
    """

    def __init__(
        self,
        model: nn.Module,
        mini_batch_size: int = 4,
        score_chunk_size: int = 32,
        temperature: float = 0.02,
        normalize_scores: bool = True,
        pos_aware_negative_filtering: bool = False,
        filter_threshold: float = 0.95,
        filter_factor: float = 0.5,
        norm_tol: float = 1e-3,
        show_progress_bar: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.mini_batch_size = mini_batch_size
        self.score_chunk_size = score_chunk_size
        self.temperature = temperature
        self.normalize_scores = normalize_scores
        self.pos_aware_negative_filtering = pos_aware_negative_filtering
        self.filter_threshold = filter_threshold
        self.filter_factor = filter_factor
        self.norm_tol = norm_tol
        self.show_progress_bar = show_progress_bar

        self.cache: Optional[List[List[Tensor]]] = None
        self.random_states: Optional[List[List[RandContext]]] = None

    def _embed_minibatch(
        self,
        feature: Dict[str, Tensor],
        begin: int,
        end: int,
        with_grad: bool,
        copy_random_state: bool,
        random_state: Optional[RandContext] = None,
    ) -> Tuple[Tensor, Optional[RandContext]]:
        mb_feature = _slice_feature(feature, begin, end)
        grad_ctx = nullcontext if with_grad else torch.no_grad
        rand_ctx = nullcontext() if random_state is None else random_state

        with rand_ctx:
            with grad_ctx():
                new_rand_state = (
                    RandContext(*[v for v in mb_feature.values() if isinstance(v, Tensor)])
                    if copy_random_state else None
                )
                embeddings = self.model(**mb_feature)

        return embeddings, new_rand_state

    def _embed_minibatch_iter(
        self,
        sentence_feature: Dict[str, Tensor],
        with_grad: bool,
        copy_random_state: bool,
        random_states: Optional[List[RandContext]] = None,
    ) -> Iterator[Tuple[Tensor, Optional[RandContext]]]:
        bsz = _batch_size_of(sentence_feature)
        for i, b in enumerate(
            tqdm.tqdm(
                range(0, bsz, self.mini_batch_size),
                desc="Embed mini-batches",
                disable=not self.show_progress_bar,
            )
        ):
            e = min(b + self.mini_batch_size, bsz)
            rs = None if random_states is None else random_states[i]
            yield self._embed_minibatch(
                feature=sentence_feature,
                begin=b, end=e,
                with_grad=with_grad,
                copy_random_state=copy_random_state,
                random_state=rs,
            )

    def _calculate_loss(
        self,
        reps: List[List[Tensor]],
        with_backward: bool = False,
    ) -> Tensor:
        query_embs = torch.cat(reps[0])   # (B, seq_q, dim)
        doc_embs = torch.cat(reps[1])     # (B, seq_d, dim)
        batch_size = query_embs.size(0)
        labels = torch.arange(batch_size, device=query_embs.device, dtype=torch.long)

        scores, _ = _compute_scores(
            query_embs, doc_embs,
            normalize=self.normalize_scores,
            norm_tol=self.norm_tol,
            chunk_size=self.score_chunk_size,
        )

        del query_embs, doc_embs
        torch.cuda.empty_cache()

        if self.pos_aware_negative_filtering:
            _filter_high_negatives(
                scores, batch_size,
                filter_threshold=self.filter_threshold,
                filter_factor=self.filter_factor,
            )

        losses: List[Tensor] = []
        chunks_list = list(range(0, batch_size, self.mini_batch_size))
        last_chunk_idx = len(chunks_list) - 1

        for i, begin in enumerate(chunks_list):
            end = min(begin + self.mini_batch_size, batch_size)

            loss_mb = F.cross_entropy(
                input=scores[begin:end] / self.temperature,
                target=labels[begin:end],
                reduction="sum",
            ) / batch_size

            if with_backward:
                retain = (i < last_chunk_idx)
                loss_mb.backward(retain_graph=retain)
                loss_mb = loss_mb.detach()

            losses.append(loss_mb)

        return sum(losses)

    def _calculate_loss_and_cache_gradients(self, reps: List[List[Tensor]]) -> Tensor:
        loss = self._calculate_loss(reps, with_backward=True)
        loss = loss.detach().requires_grad_()
        self.cache = [[chunk.grad for chunk in chunks] for chunks in reps]
        return loss

    def forward(
        self,
        sentence_features: List[Dict[str, Tensor]],
        labels: Optional[Tensor] = None,
    ) -> Tensor:
        assert len(sentence_features) == 2, "Expected exactly [query_dict, doc_dict]"


        reps: List[List[Tensor]] = []
        self.random_states = []

        for feature in sentence_features:
            chunks: List[Tensor] = []
            rs_list: List[RandContext] = []

            for emb_mb, rs in self._embed_minibatch_iter(
                sentence_feature=feature,
                with_grad=False,
                copy_random_state=True,
            ):
                chunks.append(emb_mb.detach().requires_grad_())
                rs_list.append(rs)

            reps.append(chunks)
            self.random_states.append(rs_list)

        if torch.is_grad_enabled():
            loss = self._calculate_loss_and_cache_gradients(reps)
            loss.register_hook(
                partial(
                    _backward_hook,
                    sentence_features=sentence_features,
                    loss_obj=self,
                )
            )
        else:
            loss = self._calculate_loss(reps, with_backward=False)

        return loss


# ---------------------------------------------------------------------------
# SigLIP variant: sigmoid loss on MaxSim (SUM) scores, global in-batch negatives
# ---------------------------------------------------------------------------

def _dist_info() -> Tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size(), torch.distributed.get_rank()
    return 1, 0


def _gather_with_local_grad(x_local: Tensor, mask_local: Tensor) -> Tuple[Tensor, Tensor]:
    """
    All-gather (B_local, seq, dim) embeddings and their (B_local, seq) masks across ranks.
    Sequences are right-padded to the longest one across ranks (masked out, so the
    position of the padding does not matter for MaxSim). The local slice keeps its
    autograd graph; the slices of the other ranks are constants. Returns the global
    tensors ordered by rank.
    """
    world_size, rank = _dist_info()
    if world_size == 1:
        return x_local, mask_local

    seq_len = torch.tensor([x_local.size(1)], device=x_local.device)
    torch.distributed.all_reduce(seq_len, op=torch.distributed.ReduceOp.MAX)
    pad = int(seq_len.item()) - x_local.size(1)
    x_pad = F.pad(x_local, (0, 0, 0, pad))
    m_pad = F.pad(mask_local, (0, pad), value=False)

    xs = [torch.empty_like(x_pad) for _ in range(world_size)]
    ms = [torch.empty_like(m_pad) for _ in range(world_size)]
    torch.distributed.all_gather(xs, x_pad.detach().contiguous())
    torch.distributed.all_gather(ms, m_pad.contiguous())
    xs[rank] = x_pad
    return torch.cat(xs, dim=0), torch.cat(ms, dim=0)


def _all_gather_1d(t: Tensor) -> Tensor:
    world_size, _ = _dist_info()
    if world_size == 1:
        return t
    out = [torch.empty_like(t) for _ in range(world_size)]
    torch.distributed.all_gather(out, t.contiguous())
    return torch.cat(out, dim=0)


def _siglip_backward_hook(
    grad_output: Tensor,
    sentence_features: List[Dict[str, Tensor]],
    loss_obj: "CachedSigLIPMinistral",
) -> None:
    # 1. Unchanged GradCache replay: re-encode each local mini-batch with grad and
    #    backprop dot(emb, cached dL/demb) * grad_output into the encoder parameters.
    _backward_hook(grad_output, sentence_features, loss_obj)

    with torch.no_grad():
        # 2. Scale / bias: their gradient is fully computed in the cached loss
        #    (identical on every rank, as every rank computes the same global loss).
        for p, g in zip(loss_obj.head_params, loss_obj.head_grads):
            g = g * grad_output
            p.grad = g if p.grad is None else p.grad + g

        # 3. Each rank backpropagated the GLOBAL loss through its own samples only:
        #    dL/dθ = Σ_ranks J_r^T dL/demb_r  →  SUM-reduce encoder gradients.
        world_size, _ = _dist_info()
        if world_size > 1:
            head_ids = {id(p) for p in loss_obj.head_params}
            handles = []
            for p in loss_obj.model.parameters():
                if not p.requires_grad or id(p) in head_ids:
                    continue
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                handles.append(torch.distributed.all_reduce(p.grad, async_op=True))
            for h in handles:
                h.wait()

    loss_obj.cache = None
    loss_obj.head_grads = None


class CachedSigLIPMinistral(CachedContrastiveMinistral):
    """
    GradCache + SigLIP sigmoid loss on MaxSim (SUM) scores, with in-batch negatives
    gathered across all GPUs.

        S_ij  = MaxSim_SUM(query_i, doc_j)                       (fp32, padding masked)
        z_ij  = exp(log_scale) * S_ij + bias                     (logit_head)
        y_ij  = +1 if doc_j is the same page as the positive of query i (diagonal included), else -1
        loss  = (1 / B) * Σ_{i,j} softplus(-y_ij * z_ij)         B = global batch size

    query_groups (optional forward argument, one id per sample, same query text => same id): a pair whose two
    queries have the same text is ALSO a positive, y_ij = +1 if same page OR same query text. A generic query
    repeated over several pages ("how many legend labels are there ?") then never says "page A yes, page B no"
    and later "page B yes, page A no" in the same batch. None = page ids only (unchanged).

    false_negative_threshold (optional, e.g. 0.95): a negative pair whose score is above this fraction of the
    query's positive score (S_ij > t * S_ii, positive S_ii only) is treated as a probable false negative (another
    page that also answers the query) and IGNORED: y_ij = 0, no gradient, left out of the loss. None = unchanged.

    Multi-GPU: cached embeddings (detached) are all-gathered, every rank computes the
    same global loss, keeps the gradient of its own embeddings only, replays its own
    mini-batches, then encoder gradients are SUM-reduced. Scale / bias gradients are
    identical on every rank and are not reduced. The GradCache mechanism itself
    (RandContext, mini-batch replay, backward hook) is inherited unchanged.

    The model must NOT be wrapped in DistributedDataParallel for the replay: gradients
    are synchronised explicitly here.
    """

    def __init__(
        self,
        model: nn.Module,
        logit_head: nn.Module,
        mini_batch_size: int = 4,
        score_chunk_size: int = 16,
        autocast_dtype: Optional[torch.dtype] = torch.bfloat16,
        show_progress_bar: bool = False,
        false_negative_threshold: Optional[float] = None,
        neg_query_weight: float = 1.0,
    ) -> None:
        super().__init__(
            model=model,
            mini_batch_size=mini_batch_size,
            score_chunk_size=score_chunk_size,
            normalize_scores=False,
            show_progress_bar=show_progress_bar,
        )
        self.logit_head = logit_head
        self.autocast_dtype = autocast_dtype
        self.false_negative_threshold = false_negative_threshold
        self.neg_query_weight = neg_query_weight
        self.head_params = [p for p in logit_head.parameters() if p.requires_grad]
        self.head_grads: Optional[List[Tensor]] = None
        self.last_stats: Dict[str, float] = {}

    def _embed_minibatch(self, feature, begin, end, with_grad, copy_random_state, random_state=None):
        # Same autocast on the no-grad pass and on the replay, so both produce the same embeddings
        ctx = (
            torch.autocast("cuda", dtype=self.autocast_dtype)
            if self.autocast_dtype is not None else nullcontext()
        )
        with ctx:
            return super()._embed_minibatch(feature, begin, end, with_grad, copy_random_state, random_state)

    def _global_loss(
        self,
        reps: List[List[Tensor]],
        masks: List[Tensor],
        page_ids: Optional[Tensor],
        query_groups: Optional[Tensor] = None,
    ) -> Tensor:
        world_size, rank = _dist_info()
        q_local = torch.cat(reps[0]).float()   # (B_local, seq_q, dim)
        d_local = torch.cat(reps[1]).float()   # (B_local, seq_d, dim)
        b_local = q_local.size(0)
        assert d_local.size(0) == b_local

        if page_ids is None:
            # No page identity: every sample is its own page → positives on the diagonal only
            page_ids = torch.arange(b_local, device=q_local.device) + rank * b_local
        page_ids = page_ids.to(q_local.device)

        sizes = _all_gather_1d(torch.tensor([b_local], device=q_local.device))
        assert bool((sizes == b_local).all()), f"Unequal per-GPU batch sizes: {sizes.tolist()}"

        Q, QM = _gather_with_local_grad(q_local, masks[0].bool())
        D, DM = _gather_with_local_grad(d_local, masks[1].bool())
        ids = _all_gather_1d(page_ids)
        batch_size = Q.size(0)                 # global B

        with torch.autocast("cuda", enabled=False):
            scores, _ = _compute_scores(
                Q, D, normalize=False, chunk_size=self.score_chunk_size,
                query_mask=QM, doc_mask=DM,
            )                                                       # (B, B) fp32
            logits = self.logit_head(scores).float()
            same = ids[:, None] == ids[None, :]
            if query_groups is not None:
                groups = _all_gather_1d(query_groups.to(q_local.device))
                same = same | (groups[:, None] == groups[None, :])
            labels = torch.where(same, 1.0, -1.0).to(logits.dtype)
            if self.false_negative_threshold is not None:
                with torch.no_grad():
                    pos_score = scores.diagonal().unsqueeze(1)
                    false_neg = (labels < 0) & (pos_score > 0) & (scores > self.false_negative_threshold * pos_score)
                labels = labels.masked_fill(false_neg, 0.0)
            loss = (F.softplus(-labels * logits) * (labels != 0)).sum() / batch_size

        with torch.no_grad():  # monitoring only: mean MaxSim of positive / negative pairs of the global batch
            pos, neg = labels > 0, labels < 0
            self.last_stats = {
                "maxsim_pos": scores[pos].mean().item(),
                "maxsim_neg": scores[neg].mean().item() if neg.any() else float("nan"),
            }
            if self.false_negative_threshold is not None:   # share of the negative pairs ignored
                self.last_stats["fn_masked"] = (labels == 0).sum().item() / max(1, (labels <= 0).sum().item())
            if query_groups is not None:   # positives per query row (1 = own page only)
                self.last_stats["pos_per_query"] = pos.float().sum(1).mean().item()
        return loss

    def _relevance_loss(self, reps, masks, page_ids, query_groups, doc_page_ids, doc_valid, negq_valid) -> Tensor:
        """
        Batch with hard-negative pages and negative questions (dynamic_hardneg.HardNegCollator). Per GPU, n examples:
        queries [n positives | n*m negative questions], pages [n positives | n*k hard negatives]. After the gather,
        rows = [all positive questions (B) | all negative questions (B*m)], columns = [all positive pages (B) |
        all hard negatives (B*k)]. Relevance matrix instead of "same page => 1":
          positive question i, page c: +1 if page c is the positive page of an example whose question has the same
                                       text as i (identity without query_groups), else -1; -1 pairs scored above
                                       t x S(i, own page) ignored (probable unannotated positive)
          negative question of example e: -1 everywhere (written NOT to be answered by e's page: -1 on it too); the
                                       other pages scored above t x S(q_e, page_e) ignored (reference = the score
                                       of its positive sister question on the anchor page); padding rows ignored
          padding page slots: ignored.
        loss = (sum of the positive-question rows + neg_query_weight * sum of the negative-question rows) / B.
        """
        world_size, rank = _dist_info()
        q_local = torch.cat(reps[0]).float()
        d_local = torch.cat(reps[1]).float()
        dev = q_local.device
        n = page_ids.numel()
        k = d_local.size(0) // n - 1
        m = q_local.size(0) // n - 1
        assert d_local.size(0) == n * (1 + k) and q_local.size(0) == n * (1 + m)
        Q, QM = _gather_with_local_grad(q_local, masks[0].bool())
        D, DM = _gather_with_local_grad(d_local, masks[1].bool())
        pid_q = _all_gather_1d(page_ids.to(dev))
        pid_d = _all_gather_1d(doc_page_ids.to(dev))
        val_d = _all_gather_1d(doc_valid.to(dev).bool())
        nd, nq = n * (1 + k), n * (1 + m)
        od = torch.cat([torch.arange(r * nd, r * nd + n) for r in range(world_size)]
                       + [torch.arange(r * nd + n, (r + 1) * nd) for r in range(world_size)]).to(dev)
        oq = torch.cat([torch.arange(r * nq, r * nq + n) for r in range(world_size)]
                       + [torch.arange(r * nq + n, (r + 1) * nq) for r in range(world_size)]).to(dev)
        D, DM, pid_d, val_d = D[od], DM[od], pid_d[od], val_d[od]
        Q, QM = Q[oq], QM[oq]
        B = pid_q.numel()
        t = self.false_negative_threshold

        with torch.autocast("cuda", enabled=False):
            scores, _ = _compute_scores(Q, D, normalize=False, chunk_size=self.score_chunk_size,
                                        query_mask=QM, doc_mask=DM)                   # (B(1+m), B(1+k))
            logits = self.logit_head(scores).float()
            with torch.no_grad():
                if query_groups is not None:
                    g = _all_gather_1d(query_groups.to(dev))
                    G = (g[:, None] == g[None, :]).float()
                else:
                    G = torch.eye(B, device=dev)
                E = (pid_q[:, None] == pid_d[None, :]).float()                         # page c = positive of example j
                pos = (G @ E) > 0                                                       # (B, cols)
                lab_p = torch.where(pos, 1.0, -1.0)
                pos_score = scores[:B, :B].diagonal()
                fn_p = torch.zeros_like(pos)
                if t is not None:
                    fn_p = (~pos) & (pos_score[:, None] > 0) & (scores[:B] > t * pos_score[:, None])
                    lab_p = lab_p.masked_fill(fn_p, 0.0)
                lab_p = lab_p.masked_fill(~val_d[None, :], 0.0)
                labels = lab_p
                if m > 0:
                    owner = torch.arange(B, device=dev).repeat_interleave(m)
                    val_q = _all_gather_1d(negq_valid.to(dev).bool())
                    anchor = pid_d[None, :] == pid_q[owner][:, None]
                    lab_n = torch.full((B * m, pid_d.numel()), -1.0, device=dev)
                    if t is not None:
                        ref = pos_score[owner][:, None]
                        lab_n = lab_n.masked_fill((~anchor) & (ref > 0) & (scores[B:] > t * ref), 0.0)
                    lab_n = lab_n.masked_fill(~val_d[None, :], 0.0).masked_fill(~val_q[:, None], 0.0)
                    labels = torch.cat([lab_p, lab_n])
                w = torch.ones(labels.size(0), 1, device=dev)
                w[B:] = self.neg_query_weight
            pair = F.softplus(-labels * logits) * (labels != 0)
            loss = (pair * w).sum() / B

        with torch.no_grad():                    # monitoring
            rows = torch.arange(B, device=dev)
            hard_cols = B + rows[:, None] * k + torch.arange(k, device=dev)[None, :]   # own hard negatives (B, k)
            own_hard = scores[:B].gather(1, hard_cols) if k else scores.new_zeros(B, 0)
            own_valid = (val_d[hard_cols] & (pid_d[hard_cols] != pid_q[:, None])) if k else own_hard.bool()
            inb = (lab_p < 0)
            inb[:, B:] = False
            st = {
                "maxsim_pos": pos_score.mean().item(),
                "maxsim_neg": scores[:B][inb].mean().item() if inb.any() else float("nan"),
                "loss_pos_rows": (pair[:B].sum() / B).item(),
            }
            if k:
                st["maxsim_hard"] = own_hard[own_valid].mean().item() if own_valid.any() else float("nan")
                st["hard_above_pos"] = ((own_hard > pos_score[:, None]) & own_valid).sum().item() / max(1, own_valid.sum().item())
                st["fn_masked_hard"] = (fn_p.gather(1, hard_cols) & own_valid).sum().item() / max(1, own_valid.sum().item())
                st["loss_hard_cols"] = (pair[:B, B:].sum() / B).item()
            if t is not None:
                st["fn_masked"] = fn_p[:, :B].sum().item() / max(1, (lab_p[:, :B] <= 0).sum().item())
            if m > 0:
                vq = val_q.view(B, m)
                anc_sc = scores[B:].view(B, m, -1)[:, :, :B].diagonal(dim1=0, dim2=2).T     # (B, m) on own page
                st["maxsim_negq_anchor"] = anc_sc[vq].mean().item() if vq.any() else float("nan")
                st["negq_above_pos"] = ((anc_sc > pos_score[:, None]) & vq).sum().item() / max(1, vq.sum().item())
                st["loss_negq_rows"] = (pair[B:].sum() / B).item()
            if query_groups is not None:
                st["pos_per_query"] = pos[:, :B].float().sum(1).mean().item()
            self.last_stats = st
        return loss

    def _calculate_loss(self, reps, masks=None, page_ids=None, with_backward: bool = False,
                        query_groups=None, **hardneg) -> Tensor:
        if hardneg.get("doc_page_ids") is not None:
            return self._relevance_loss(reps, masks, page_ids, query_groups, hardneg["doc_page_ids"],
                                        hardneg["doc_valid"], hardneg.get("negq_valid"))
        return self._global_loss(reps, masks, page_ids, query_groups=query_groups)

    def _calculate_loss_and_cache_gradients(self, reps, masks=None, page_ids=None, query_groups=None,
                                            **hardneg) -> Tensor:
        loss = self._calculate_loss(reps, masks, page_ids, query_groups=query_groups, **hardneg)
        leaves = [chunk for chunks in reps for chunk in chunks]
        grads = torch.autograd.grad(loss, leaves + self.head_params)
        # Cached grads go back in the embeddings' original dtype, exactly as autograd would
        # do through the .float() cast (needed by the dot product in _backward_hook)
        it = iter(grads[: len(leaves)])
        self.cache = [[next(it).to(dtype) for _ in chunks] for chunks, dtype in zip(reps, self._emb_dtypes)]
        self.head_grads = list(grads[len(leaves):])
        return loss.detach().requires_grad_()

    def forward(
        self,
        sentence_features: List[Dict[str, Tensor]],
        page_ids: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        query_groups: Optional[Tensor] = None,
        doc_page_ids: Optional[Tensor] = None,
        doc_valid: Optional[Tensor] = None,
        negq_valid: Optional[Tensor] = None,
    ) -> Tensor:
        assert len(sentence_features) == 2, "Expected exactly [query_dict, doc_dict]"
        hardneg = dict(doc_page_ids=doc_page_ids, doc_valid=doc_valid, negq_valid=negq_valid)

        # Step 1 — no-grad encoding of local mini-batches, RNG states saved for the replay
        reps: List[List[Tensor]] = []
        self.random_states = []
        self._emb_dtypes = []
        for feature in sentence_features:
            chunks: List[Tensor] = []
            rs_list: List[RandContext] = []
            for emb_mb, rs in self._embed_minibatch_iter(
                sentence_feature=feature,
                with_grad=False,
                copy_random_state=True,
            ):
                chunks.append(emb_mb.detach().float().requires_grad_())
                rs_list.append(rs)
            reps.append(chunks)
            self.random_states.append(rs_list)
            self._emb_dtypes.append(emb_mb.dtype)

        masks = [f["attention_mask"] for f in sentence_features]

        if torch.is_grad_enabled():
            # Step 2 — global loss on cached embeddings, gradients w.r.t. the local embeddings
            loss = self._calculate_loss_and_cache_gradients(reps, masks, page_ids, query_groups=query_groups, **hardneg)
            # Step 3 — on loss.backward(): replay + gradient sync (see _siglip_backward_hook)
            loss.register_hook(
                partial(_siglip_backward_hook, sentence_features=sentence_features, loss_obj=self)
            )
        else:
            loss = self._calculate_loss(reps, masks, page_ids, query_groups=query_groups, **hardneg)

        return loss
