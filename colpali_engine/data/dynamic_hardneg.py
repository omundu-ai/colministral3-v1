"""
dynamic_hardneg.py: hard negatives mined by the model being trained, refreshed at the start of every epoch, and
negative questions, for the SigLIP training of ColMinistral3.

For each training row (question q, positive page p) of a domain, the batch gets:
  - k negative PAGES drawn at random among the top-M pages of the SAME domain that the CURRENT model scores highest
    for q, the page p itself and every page paired with the same question text in the domain being removed, as well
    as every candidate scored above t x score(q, p) by the miner (probable unannotated positive). The loss applies
    the same t x score(q, p) rule again with the exact scores of the batch.
  - m negative QUESTIONS anchored on p (DocReRank: questions written NOT to be answered by p).

Mining (HardNegMiner.mine, all GPUs, at every epoch start), per domain:
  1. pages encoded once by the current model, sharded over the GPUs; each page keeps its mean vector and its tokens
     average-pooled by 4 (consecutive tokens); both are all-gathered;
  2. one mining question per (original question, page): a translation reuses its original question's list;
  3. candidates: the 200 pages with the highest cosine of the mean vectors;
  4. re-ranking of the candidates with MaxSim on the pooled page tokens, filtering, top-M kept.
"""
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import TrainerCallback

from colpali_engine.collators.visual_retriever_collator import VisualRetrieverCollator


def _dist():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size(), torch.distributed.get_rank()
    return 1, 0


def _log(msg):
    if _dist()[1] == 0:
        print(f"[hardneg] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- dataset
class HardNegDataset(Dataset):
    """Wraps the ColPaliEngineDataset of one domain; adds k negative pages and m negative questions per item."""

    def __init__(self, base, domain: str, k: int, m: int, seed: int = 0,
                 neg_questions: Optional[Dict[int, List[str]]] = None, key_queries: Optional[List[str]] = None):
        self.base, self.domain, self.k, self.m, self.seed = base, domain, k, m, seed
        self.queries = [str(q) for q in base.data["query"]]
        self.pids = np.asarray([int(p) for p in base.data["page_id"]], dtype=np.int64)
        self.page_row: Dict[int, int] = {}
        for i, p in enumerate(self.pids.tolist()):
            self.page_row.setdefault(p, i)
        self.pages = np.array(sorted(self.page_row), dtype=np.int64)
        self.key_queries = key_queries if key_queries is not None else self.queries
        self.neg_questions = neg_questions or {}
        self.table: Optional[np.ndarray] = None               # (rows, M) page ids, -1 = empty slot
        self.epoch = 0
        self.data = base.data                                 # what the trainer / samplers read

    def __len__(self):
        return len(self.base)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def image(self, pid: int):
        return self.base.data[self.page_row[int(pid)]][self.base.pos_target_column_name]

    def __getitem__(self, i):
        item = self.base[i]
        rng = np.random.default_rng([self.seed, self.epoch, int(i)])
        pos = int(self.pids[i])
        cand = [] if self.table is None else [int(x) for x in self.table[i] if x >= 0]
        chosen = [int(x) for x in rng.choice(cand, size=min(self.k, len(cand)), replace=False)] if cand else []
        tries = 0
        while len(chosen) < self.k and tries < 50:          # not enough mined negatives: random pages of the domain
            x = int(self.pages[rng.integers(len(self.pages))])
            tries += 1
            if x != pos and x not in chosen:
                chosen.append(x)
        valid = [True] * len(chosen) + [False] * (self.k - len(chosen))
        chosen += [pos] * (self.k - len(chosen))            # padding slot (ignored by the loss)
        item["neg_page_ids"] = chosen
        item["neg_target"] = [self.image(x) for x in chosen]
        item["neg_valid"] = valid
        nq = self.neg_questions.get(pos, [])
        qs = [str(x) for x in rng.choice(nq, size=min(self.m, len(nq)), replace=False)] if nq and self.m else []
        item["neg_queries"] = qs + [""] * (self.m - len(qs))
        item["neg_query_valid"] = [True] * len(qs) + [False] * (self.m - len(qs))
        return item


class HardNegCollator(VisualRetrieverCollator):
    """Per GPU, n examples -> queries [n positives | n*m negative questions], pages [n positives | n*k negatives]
    (example-major inside each block), + page_ids (n), query_groups (n), hn_doc_page_ids, hn_doc_valid,
    hn_negq_valid (prefix "hn_": never mistaken for model inputs "query_*" / "doc_*")."""

    def __call__(self, examples):
        fmt = lambda q: self.processor.query_prefix + q + self.processor.query_augmentation_token * self.n_augmentation_tokens
        texts = [fmt(ex["query"]) for ex in examples] + [fmt(q) for ex in examples for q in ex["neg_queries"]]
        images = [ex["pos_target"][0] for ex in examples] + [im for ex in examples for im in ex["neg_target"]]
        batch = {**self.auto_collate(texts, key_prefix=self.query_prefix),
                 **self.auto_collate(images, key_prefix=self.pos_doc_prefix)}
        batch["page_ids"] = torch.tensor([ex["page_id"] for ex in examples], dtype=torch.long)
        if all("query_group" in ex for ex in examples):
            batch["query_groups"] = torch.tensor([ex["query_group"] for ex in examples], dtype=torch.long)
        batch["hn_doc_page_ids"] = torch.tensor([ex["page_id"] for ex in examples]
                                             + [p for ex in examples for p in ex["neg_page_ids"]], dtype=torch.long)
        batch["hn_doc_valid"] = torch.tensor([True] * len(examples) + [v for ex in examples for v in ex["neg_valid"]])
        if examples[0]["neg_queries"]:
            batch["hn_negq_valid"] = torch.tensor([v for ex in examples for v in ex["neg_query_valid"]])
        return batch


# ------------------------------------------------------------------------------------------------- miner
class _Pages(Dataset):
    def __init__(self, ds, pids):
        self.ds, self.pids = ds, pids

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, i):
        return self.ds.image(self.pids[i])


def _pool_tokens(emb, mask, f):
    """(n, L, d), (n, L) -> tokens average-pooled by f along the sequence (valid tokens only), new mask."""
    n, L, d = emb.shape
    pad = (-L) % f
    if pad:
        emb = F.pad(emb, (0, 0, 0, pad))
        mask = F.pad(mask, (0, pad), value=False)
    e = (emb * mask[..., None]).view(n, -1, f, d).sum(2)
    c = mask.view(n, -1, f).sum(2)
    out = e / c.clamp(min=1)[..., None]
    return F.normalize(out, dim=-1) * (c > 0)[..., None], c > 0


def _gather_rows(x, n_max):
    """all_gather a (n_local, ...) tensor whose n_local differs per rank: padded to n_max, returned as a list."""
    world, _ = _dist()
    if world == 1:
        return [x]
    pad = torch.zeros((n_max - x.size(0),) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
    xp = torch.cat([x, pad])
    out = [torch.empty_like(xp) for _ in range(world)]
    torch.distributed.all_gather(out, xp.contiguous())
    return out


def _pad_len(x, L, value=0):
    return F.pad(x, (0, 0, 0, L - x.size(1)), value=value) if x.dim() == 3 else F.pad(x, (0, L - x.size(1)), value=value)


class HardNegMiner:
    def __init__(self, processor, datasets: List[HardNegDataset], pool_size=30, n_candidates=200, threshold=0.95,
                 page_batch=16, query_batch=128, token_pool=4, num_workers=16, n_aug=0, out_dir=None,
                 tables_path=None):
        self.processor, self.datasets = processor, datasets
        self.tables_path = tables_path   # tables mined elsewhere (e.g. a published mined_epoch1.npz): used, never re-mined
        self.M, self.C, self.t = pool_size, n_candidates, threshold
        self.page_batch, self.query_batch, self.token_pool, self.num_workers = page_batch, query_batch, token_pool, num_workers
        self.n_aug, self.out_dir = n_aug, out_dir

    @torch.no_grad()
    def _encode_pages(self, model, ds, pids, device):
        loader = DataLoader(_Pages(ds, pids), batch_size=self.page_batch, num_workers=self.num_workers,
                            collate_fn=lambda ims: self.processor.process_images(ims))
        means, toks, masks = [], [], []
        for inputs in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**{k: v.to(device) for k, v in inputs.items()})
            out = out.float()
            m = out.norm(dim=-1) > 0
            means.append(F.normalize((out * m[..., None]).sum(1), dim=-1))
            t, tm = _pool_tokens(out, m, self.token_pool)
            toks.append(t.to(torch.bfloat16))
            masks.append(tm)
        L = max((t.size(1) for t in toks), default=1)
        return (torch.cat(means) if means else torch.zeros(0, self.dim, device=device),
                torch.cat([_pad_len(t, L) for t in toks]) if toks else torch.zeros(0, 1, self.dim, device=device, dtype=torch.bfloat16),
                torch.cat([_pad_len(t, L, False) for t in masks]) if masks else torch.zeros(0, 1, dtype=torch.bool, device=device))

    @torch.no_grad()
    def _encode_queries(self, model, texts, device):
        fmt = lambda q: self.processor.query_prefix + q + self.processor.query_augmentation_token * self.n_aug
        embs, masks = [], []
        for s in range(0, len(texts), self.query_batch):
            inputs = self.processor.process_texts([fmt(q) for q in texts[s:s + self.query_batch]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**{k: v.to(device) for k, v in inputs.items()}).float()
            embs.append(out)
            masks.append(out.norm(dim=-1) > 0)
        L = max((e.size(1) for e in embs), default=1)
        return torch.cat([_pad_len(e, L) for e in embs]), torch.cat([_pad_len(m, L, False) for m in masks])

    @torch.no_grad()
    def mine(self, model, device, epoch):
        world, rank = _dist()
        was_training = model.training
        model.eval()
        t_all = time.time()
        self.dim = self._encode_queries(model, ["dimension probe"], device)[0].size(-1)
        stats = {}
        for ds in self.datasets:
            t0 = time.time()
            # mining units: (key question, page); rows -> unit
            unit_id, units = {}, []
            row_unit = np.empty(len(ds.pids), dtype=np.int64)
            for i, (q, p) in enumerate(zip(ds.key_queries, ds.pids.tolist())):
                u = unit_id.get((q, p))
                if u is None:
                    u = unit_id[(q, p)] = len(units)
                    units.append((q, p))
                row_unit[i] = u
            same_text = defaultdict(set)                      # question text -> pages of the domain paired with it
            for q, p in zip(ds.queries, ds.pids.tolist()):
                same_text[q].add(p)
            pages = ds.pages
            page_idx = {int(p): j for j, p in enumerate(pages.tolist())}
            # 1. pages (sharded), all-gathered mean vectors and pooled tokens
            mine_p = pages[rank::world].tolist()
            mean_l, tok_l, tm_l = self._encode_pages(model, ds, mine_p, device)
            n_max = -(-len(pages) // world)
            Lmax = torch.tensor([tok_l.size(1)], device=device)
            if world > 1:
                torch.distributed.all_reduce(Lmax, op=torch.distributed.ReduceOp.MAX)
            tok_l, tm_l = _pad_len(tok_l, int(Lmax)), _pad_len(tm_l, int(Lmax), False)
            means = torch.zeros(len(pages), mean_l.size(1), device=device)
            toks = torch.zeros(len(pages), int(Lmax), tok_l.size(2), device=device, dtype=torch.bfloat16)
            tmask = torch.zeros(len(pages), int(Lmax), device=device, dtype=torch.bool)
            for r, (a, b, c) in enumerate(zip(_gather_rows(mean_l, n_max), _gather_rows(tok_l, n_max), _gather_rows(tm_l, n_max))):
                idx = torch.arange(r, len(pages), world, device=device)
                means[idx], toks[idx], tmask[idx] = a[:len(idx)], b[:len(idx)], c[:len(idx)]
            del mean_l, tok_l, tm_l
            # 2. questions of this rank's units, candidates, re-ranking, filtering
            my_u = list(range(rank, len(units), world))
            res = np.full((len(my_u), self.M), -1, dtype=np.int64)
            n_fn = n_above = 0
            pos_scores = []
            for s in range(0, len(my_u), 1024):
                chunk = my_u[s:s + 1024]
                Q, QM = self._encode_queries(model, [units[u][0] for u in chunk], device)
                qmean = F.normalize((Q * QM[..., None]).sum(1), dim=-1)
                C = min(self.C, len(pages))
                cand = (qmean @ means.T).topk(C, dim=1).indices                          # (b, C)
                own = torch.tensor([page_idx[units[u][1]] for u in chunk], device=device)
                allc = torch.cat([own[:, None], cand], 1)                                   # positive first
                sc = torch.empty(allc.shape, device=device)
                for j in range(0, len(chunk), 32):
                    D, DM = toks[allc[j:j + 32]], tmask[allc[j:j + 32]]                    # (b, 1+C, L, d)
                    sim = torch.einsum("bqd,bcld->bcql", Q[j:j + 32].to(torch.bfloat16), D).float()
                    sim = sim.masked_fill(~DM[:, :, None, :], float("-inf")).amax(-1).clamp(min=-1e4)
                    sc[j:j + 32] = (sim * QM[j:j + 32, None, :]).sum(-1)
                pos = sc[:, 0]
                pos_scores.append(pos.cpu())
                rest, rest_idx = sc[:, 1:], cand
                order = rest.argsort(dim=1, descending=True)
                rest, rest_idx = rest.gather(1, order).cpu().numpy(), rest_idx.gather(1, order).cpu().numpy()
                posn = pos.cpu().numpy()
                for b, u in enumerate(chunk):
                    q, p = units[u]
                    bad = same_text.get(q, set()) | {p}
                    out = []
                    for v, j in zip(rest[b], rest_idx[b]):
                        pid = int(pages[j])
                        if pid in bad:
                            continue
                        if posn[b] > 0 and v > self.t * posn[b]:
                            n_fn += 1
                            continue
                        if v > posn[b]:
                            n_above += 1
                        out.append(pid)
                        if len(out) == self.M:
                            break
                    res[s + b, :len(out)] = out
            # 3. gather the units' lists -> table of the rows
            n_u = -(-len(units) // world)
            lists = _gather_rows(torch.from_numpy(res).to(device), n_u)
            full = np.full((len(units), self.M), -1, dtype=np.int64)
            for r, x in enumerate(lists):
                idx = np.arange(r, len(units), world)
                full[idx] = x[:len(idx)].cpu().numpy()
            ds.table = full[row_unit]
            cnt = torch.tensor([n_fn, n_above, len(my_u)], device=device, dtype=torch.float64)
            if world > 1:
                torch.distributed.all_reduce(cnt)
            ps = torch.cat(pos_scores) if pos_scores else torch.zeros(1)
            stats[ds.domain] = dict(pages=len(pages), units=len(units), seconds=round(time.time() - t0, 1),
                                    filled=round(float((full >= 0).sum(1).mean()), 1),
                                    fn_filtered_per_unit=round(float(cnt[0] / max(1, cnt[2])), 2),
                                    above_pos_per_unit=round(float(cnt[1] / max(1, cnt[2])), 3),
                                    pos_score_mean=round(float(ps.mean()), 2))
            _log(f"epoch {epoch} {ds.domain}: {stats[ds.domain]}")
            del means, toks, tmask
            torch.cuda.empty_cache()
        if self.out_dir and rank == 0:
            import json
            import os
            os.makedirs(self.out_dir, exist_ok=True)
            json.dump(stats, open(os.path.join(self.out_dir, f"mining_epoch{epoch}.json"), "w"), indent=1)
            np.savez_compressed(os.path.join(self.out_dir, f"mined_epoch{epoch}.npz"),
                                **{ds.domain: ds.table for ds in self.datasets})
        _log(f"epoch {epoch}: mining done in {(time.time() - t_all) / 60:.1f} min")
        if was_training:
            model.train()

    def load(self, epoch) -> bool:
        """Reload the tables saved by mine() for `epoch` (resume in the middle of an epoch): the resumed run draws
        exactly the negatives of the interrupted one, without re-mining. False if absent or not matching."""
        import os
        path = os.path.join(self.out_dir, f"mined_epoch{epoch}.npz") if self.out_dir else None
        if (not path or not os.path.exists(path)) and self.tables_path:
            path = self.tables_path
        if not path or not os.path.exists(path):
            return False
        with np.load(path) as saved:
            tables = {k: saved[k] for k in saved.files}
        bad = [ds.domain for ds in self.datasets
               if ds.domain not in tables or tables[ds.domain].shape != (len(ds.pids), self.M)]
        if bad:
            if path == self.tables_path:   # given explicitly: a silent re-mining would change the experiment
                raise ValueError(f"{path} does not match the datasets ({', '.join(bad[:5])})")
            _log(f"epoch {epoch}: {path} does not match the datasets ({', '.join(bad[:5])}): mining again")
            return False
        for ds in self.datasets:
            ds.table = tables[ds.domain]
        _log(f"epoch {epoch}: hard negatives reloaded from {path} (resume: same negatives, no re-mining)")
        return True


class HardNegMiningCallback(TrainerCallback):
    """Mines the hard negatives with the current model at the start of every epoch (every `every` epochs).

    start_epoch > 0 (run from an untrained backbone, whose scores mean nothing yet): before it, no hard-negative page
    (k = 0, no mining) and no false-negative rule in the loss (`loss.false_negative_threshold` = None); from it on,
    the k mined negatives and the rule. Set at every epoch start (before the dataloader workers fork), so a resume
    lands in the right regime."""

    def __init__(self, miner: HardNegMiner, every: int = 1, start_epoch: int = 0, loss=None):
        self.miner, self.every, self.start_epoch, self.loss = miner, every, start_epoch, loss
        self.k = [ds.k for ds in miner.datasets]
        self.threshold = getattr(loss, "false_negative_threshold", None)

    def on_epoch_begin(self, args, state, control, model=None, **kwargs):
        epoch = int((state.epoch or 0) + 1e-6)
        active = epoch >= self.start_epoch
        for ds, k in zip(self.miner.datasets, self.k):
            ds.set_epoch(epoch)
            ds.k = k if active else 0
        if self.loss is not None:
            self.loss.false_negative_threshold = self.threshold if active else None
        if not active:
            _log(f"epoch {epoch}: before --hardneg-start-epoch {self.start_epoch}: in-batch negatives only, "
                 f"no false-negative rule")
            return
        if (epoch - self.start_epoch) % self.every == 0 or all(ds.table is None for ds in self.miner.datasets):
            # resume: the tables this epoch used before the interruption (mined at its start, or at the last mining
            # epoch with --mine-every > 1) are reloaded as they were; a new run (empty output dir) has none -> mining
            if self.miner.load(epoch - (epoch - self.start_epoch) % self.every):
                return
            self.miner.mine(model, args.device, epoch)
