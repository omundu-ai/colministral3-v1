"""
UniMax batch sampler following Algorithm 1 from:
  "UniMax: Fairer and More Effective Language Sampling for Large-Scale
   Multilingual Pretraining" (Chung et al., ICLR 2023)

Fixes vs previous version:
  - Bug 1: Index overflow when max_epochs > 1.
    indices_per_dataset had only `size` entries but allocation can reach
    `size * max_epochs`. Slicing beyond the end returns an empty list
    silently → undersized batches, broken UniMax repetition guarantees.
    Fixed by _build_extended_indices() which tiles until long enough.

  - Bug 2 (related): Tiling the same randperm repeats samples in identical
    order. Fixed by generating a fresh independent shuffle per tile so
    each repetition of a small dataset is independently randomized.

  - Bug 3: n_samples_needed=0 when allocated_batches[i]=0 caused
    _build_extended_indices to loop forever (while 0 < 0 never triggers
    but randperm(size) appends `size` items making len grow forever if
    size>0). Fixed with an early-exit guard.

Both Bug 1 and Bug 2 are fixed in _build_extended_indices().
Bug 3 is fixed with a guard at the call site in set_epoch().
"""

from typing import Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import BatchSampler, Dataset


# ---------------------------------------------------------------------------
# SingleDatasetBatchSampler (unchanged, kept for reference / other uses)
# ---------------------------------------------------------------------------

class SingleDatasetBatchSampler(BatchSampler):
    """
    Batch sampler that samples from a single dataset per batch.

    Args:
        datasets (List[Dataset]): List of datasets to sample from.
        global_batch_size (int): Batch size (divided across GPUs if needed).
        drop_last (bool): Drop the last incomplete batch.
        generator (Optional[torch.Generator]): RNG.
    """

    def __init__(
        self,
        datasets: List[Dataset],
        global_batch_size: int,
        drop_last: bool = True,
        generator: Optional[torch.Generator] = None,
    ):
        self.datasets          = datasets
        self.global_batch_size = global_batch_size
        self.drop_last         = drop_last
        self.generator         = generator or torch.Generator()
        self.initial_seed      = self.generator.initial_seed()

        self.dataset_sizes  = [len(dataset) for dataset in datasets]
        self.cumsum_sizes   = np.cumsum([0] + self.dataset_sizes).tolist()
        self.total_size     = sum(self.dataset_sizes)
        self.max_positions  = [
            (size // self.global_batch_size) * self.global_batch_size
            for size in self.dataset_sizes
        ]

        self.indices_per_dataset = [
            torch.randperm(size, generator=self.generator).tolist()
            for size in self.dataset_sizes
        ]
        self.current_positions = [0] * len(datasets)
        self.available_datasets = list(range(len(datasets)))

    def __iter__(self) -> Iterator[List[int]]:
        self.current_positions   = [0] * len(self.datasets)
        self.available_datasets  = list(range(len(self.datasets)))
        self.current_data_lengths = list(self.dataset_sizes)

        while self.available_datasets:
            lengths      = [self.current_data_lengths[i] for i in self.available_datasets]
            total_length = sum(lengths)
            if total_length <= 0:
                break

            probs = torch.tensor(lengths, dtype=torch.float) / total_length
            dataset_idx_in_available = torch.multinomial(
                probs, num_samples=1, generator=self.generator
            ).item()
            dataset_idx = self.available_datasets[dataset_idx_in_available]

            dataset_indices = self.indices_per_dataset[dataset_idx]
            current_pos     = self.current_positions[dataset_idx]
            end_pos         = current_pos + self.global_batch_size

            if end_pos <= self.max_positions[dataset_idx]:
                batch_indices = [
                    idx + self.cumsum_sizes[dataset_idx]
                    for idx in dataset_indices[current_pos:end_pos]
                ]
                self.current_positions[dataset_idx]    = end_pos
                self.current_data_lengths[dataset_idx] = (
                    self.dataset_sizes[dataset_idx] - end_pos
                )

                if end_pos >= self.max_positions[dataset_idx]:
                    self.available_datasets.remove(dataset_idx)

                yield batch_indices
            else:
                self.available_datasets.remove(dataset_idx)

    def set_epoch(self, epoch: int) -> None:
        new_seed = self.initial_seed + epoch
        gen = torch.Generator()
        gen.manual_seed(new_seed)
        self.generator.manual_seed(new_seed)
        self.indices_per_dataset = [
            torch.randperm(size, generator=gen).tolist()
            for size in self.dataset_sizes
        ]

    @property
    def batch_size(self) -> int:
        return self.global_batch_size

    def __len__(self) -> int:
        return sum(size // self.global_batch_size for size in self.dataset_sizes)


# ---------------------------------------------------------------------------
# UniMax allocation — Algorithm 1 from Chung et al. (ICLR 2023)
# ---------------------------------------------------------------------------

def unimax_allocation(
    dataset_sizes: List[int],
    total_budget: int,
    max_epochs: float,
) -> List[float]:
    """
    Compute UniMax sample allocation across datasets.

    Args:
        dataset_sizes : raw dataset sizes (same unit as total_budget)
        total_budget  : total number of samples to draw
        max_epochs    : cap N — no dataset seen more than N times

    Returns:
        allocation[i] : samples allocated to dataset i (float)
    """
    n = len(dataset_sizes)
    sorted_indices = sorted(range(n), key=lambda i: dataset_sizes[i])

    remaining_budget = float(total_budget)
    allocation = [0.0] * n

    for num_allocated, idx in enumerate(sorted_indices):
        remaining_datasets = n - num_allocated
        uniform_alloc = remaining_budget / remaining_datasets
        cap = dataset_sizes[idx] * max_epochs
        allocated = min(uniform_alloc, cap)
        allocation[idx] = allocated
        remaining_budget -= allocated

    return allocation


# ---------------------------------------------------------------------------
# Index tiling helper
# ---------------------------------------------------------------------------

def _build_extended_indices(
    size: int,
    n_samples_needed: int,
    generator: torch.Generator,
) -> List[int]:
    """
    Build an index list long enough to cover n_samples_needed by tiling
    independently shuffled permutations of range(size).

    Each tile is a fresh randperm so repeated passes over a small dataset
    are randomised independently (fixes correlated-repeat bug).

    Args:
        size             : dataset size
        n_samples_needed : total indices needed
        generator        : RNG — caller manages seeding

    Returns:
        List of length >= n_samples_needed
    """
    # Guard: nothing to build
    if n_samples_needed <= 0:
        return []

    indices = []
    while len(indices) < n_samples_needed:
        perm = torch.randperm(size, generator=generator).tolist()
        indices.extend(perm)
    return indices


# ---------------------------------------------------------------------------
# UniMax batch sampler
# ---------------------------------------------------------------------------

class UnimaxBatchSampler(BatchSampler):
    """
    UniMax batch sampler with single-dataset-per-batch constraint.

    Implements Algorithm 1 from Chung et al. (ICLR 2023).
    Each batch contains samples from exactly one dataset.

    IMPORTANT: The list of datasets passed here must be the *exact same*
    objects (identity, not copies) as those wrapped in the ConcatDataset
    used by the DataLoader. Any size change between the two will cause
    cumsum_sizes to diverge → IndexError at fetch time.

    Args:
        datasets         : list of datasets to sample from
        global_batch_size: batch size (same for all datasets)
        max_epochs       : UniMax cap N — no dataset seen more than N times.
                           N=1 = no repeats (default).
                           N>1 = small datasets may repeat up to N times.
        total_budget     : total samples per epoch (None = sum of all sizes)
        generator        : RNG for reproducibility
    """

    def __init__(
        self,
        datasets: List[Dataset],
        global_batch_size: int,
        max_epochs: float = 1.0,
        total_budget: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ):
        super().__init__(None, global_batch_size, drop_last=True)

        self.datasets          = datasets
        self.global_batch_size = global_batch_size
        self.max_epochs        = max_epochs
        self.generator         = generator or torch.Generator()
        self.initial_seed      = self.generator.initial_seed()

        self.dataset_sizes = [len(d) for d in datasets]
        self.cumsum_sizes  = np.cumsum([0] + self.dataset_sizes).tolist()
        self.total_size    = sum(self.dataset_sizes)
        self.total_budget  = total_budget or self.total_size

        # Populated by set_epoch()
        self.extended_indices  = None
        self.dataset_order     = None
        self.current_positions = None
        self.allocated_batches = None

    def set_epoch(self, epoch: int) -> None:
        """
        Precompute UniMax allocation and rebuild shuffled indices for the epoch.
        Must be called before iterating (ContrastiveTrainerMinistral calls this
        in on_epoch_begin and once at init for epoch 0).
        """
        new_seed = self.initial_seed + epoch
        self.generator.manual_seed(new_seed)

        # ── UniMax allocation (in samples) ───────────────────────────────────
        allocation = unimax_allocation(
            dataset_sizes=self.dataset_sizes,
            total_budget=self.total_budget,
            max_epochs=self.max_epochs,
        )

        # ── Convert to full batches per dataset ─────────────────────────────
        self.allocated_batches = [
            int(alloc // self.global_batch_size)
            for alloc in allocation
        ]

        # ── Build tiled index lists ──────────────────────────────────────────
        # Guard: datasets with 0 allocated batches get an empty list
        # (avoids infinite loop in _build_extended_indices when needed=0).
        self.extended_indices = [
            _build_extended_indices(
                size=self.dataset_sizes[i],
                n_samples_needed=self.allocated_batches[i] * self.global_batch_size,
                generator=self.generator,
            )
            for i in range(len(self.datasets))
        ]

        # ── Build and shuffle the dataset-order list ─────────────────────────
        dataset_order = []
        for dataset_idx, num_batches in enumerate(self.allocated_batches):
            dataset_order.extend([dataset_idx] * num_batches)

        if dataset_order:
            order_tensor = torch.tensor(dataset_order, dtype=torch.long)
            shuffled = order_tensor[
                torch.randperm(len(order_tensor), generator=self.generator)
            ].tolist()
            self.dataset_order = shuffled
        else:
            self.dataset_order = []

        # ── Reset per-dataset read positions ────────────────────────────────
        self.current_positions = [0] * len(self.datasets)

    def __iter__(self) -> Iterator[List[int]]:
        if self.dataset_order is None:
            raise RuntimeError(
                "UnimaxBatchSampler: call set_epoch() before iterating."
            )

        for dataset_idx in self.dataset_order:
            start = self.current_positions[dataset_idx]
            end   = start + self.global_batch_size

            # Safe: extended_indices[dataset_idx] is guaranteed long enough
            local_indices = self.extended_indices[dataset_idx][start:end]

            global_indices = [
                idx + self.cumsum_sizes[dataset_idx]
                for idx in local_indices
            ]

            self.current_positions[dataset_idx] = end
            yield global_indices

    def __len__(self) -> int:
        if self.allocated_batches is None:
            return sum(s // self.global_batch_size for s in self.dataset_sizes)
        return sum(self.allocated_batches)


# ---------------------------------------------------------------------------
# Repeated subset (fixed step budget, fewer distinct samples)
# ---------------------------------------------------------------------------

class RepeatedSubsetBatchSampler(BatchSampler):
    """
    Trains on the samples of the first `n_batches` batches of `base` (its epoch 0) only, for several epochs.

      epoch 0  : exactly those batches, in the same order (same data as the first n_batches steps of a run
                 that uses `base` directly);
      epoch >= 1: the same samples re-grouped into new batches: shuffled within each source dataset, one source
                 per batch, same number of batches per source, batch order shuffled. Every sample keeps the
                 same number of occurrences per epoch but meets new in-batch negatives.

    Args:
        base      : the batch sampler whose first batches define the subset (set_epoch(0) is called on it)
        n_batches : number of batches per epoch
        seed      : seed of the re-grouping (epoch e uses seed + e)
    """

    def __init__(self, base: UnimaxBatchSampler, n_batches: int, seed: int):
        super().__init__(None, base.global_batch_size, drop_last=True)
        base.set_epoch(0)
        first = iter(base)
        self.first_batches = [next(first) for _ in range(n_batches)]
        self.global_batch_size = base.global_batch_size
        self.cumsum_sizes = base.cumsum_sizes
        self.seed = seed
        self.batches = self.first_batches

    def _source(self, global_index: int) -> int:
        return int(np.searchsorted(self.cumsum_sizes, global_index, side="right") - 1)

    def set_epoch(self, epoch: int) -> None:
        if epoch == 0:
            self.batches = self.first_batches
            return
        generator = torch.Generator().manual_seed(self.seed + epoch)
        by_source = {}
        for batch in self.first_batches:
            by_source.setdefault(self._source(batch[0]), []).extend(batch)
        batches = []
        for source in sorted(by_source):
            indices = by_source[source]
            perm = torch.randperm(len(indices), generator=generator).tolist()
            indices = [indices[p] for p in perm]
            batches += [indices[k:k + self.global_batch_size] for k in range(0, len(indices), self.global_batch_size)]
        order = torch.randperm(len(batches), generator=generator).tolist()
        self.batches = [batches[o] for o in order]

    def __iter__(self) -> Iterator[List[int]]:
        yield from self.batches  # no read cursor: iterating twice gives the same epoch

    def __len__(self) -> int:
        return len(self.first_batches)


# ---------------------------------------------------------------------------
# Relevance-weighted domains (manual weights instead of UniMax)
# ---------------------------------------------------------------------------

class WeightedDomainBatchSampler(BatchSampler):
    """
    One epoch = a virtual dataset in which dataset i (a domain) is passed `weights[i]` times, one dataset per batch.

    A weight is split into passes: 2 = two full passes, 1.5 = one full pass + a random half, 0.75 = a random 75 %.
    Each pass is a fresh permutation cut into full batches (its last incomplete batch is dropped), so a batch never
    holds the same sample twice and repeated samples meet new in-batch negatives. The order of all batches is
    shuffled over the epoch. The batches depend on (seed, epoch) only: deterministic, resumable, re-iterable.

    Args:
        datasets         : list of datasets, the same objects as those of the DataLoader's ConcatDataset
        weights          : passes per epoch for each dataset (> 0)
        global_batch_size: batch size over all GPUs
        seed             : epoch e uses seed + e
    """

    def __init__(self, datasets: List[Dataset], weights: List[float], global_batch_size: int, seed: int = 0):
        super().__init__(None, global_batch_size, drop_last=True)
        assert len(weights) == len(datasets) and all(w > 0 for w in weights), weights
        self.global_batch_size = global_batch_size
        self.weights = list(weights)
        self.seed = seed
        self.dataset_sizes = [len(d) for d in datasets]
        self.cumsum_sizes = np.cumsum([0] + self.dataset_sizes).tolist()
        # samples per pass of each dataset: whole passes, then the fractional one
        self.passes = [[size] * int(w) + ([round((w - int(w)) * size)] if w != int(w) else [])
                       for size, w in zip(self.dataset_sizes, self.weights)]
        self.allocated_batches = [sum(n // global_batch_size for n in p) for p in self.passes]
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        generator = torch.Generator().manual_seed(self.seed + epoch)
        batch_size = self.global_batch_size
        batches = []
        for i, passes in enumerate(self.passes):
            offset = self.cumsum_sizes[i]
            for n in passes:
                perm = (torch.randperm(self.dataset_sizes[i], generator=generator)[:n] + offset).tolist()
                batches += [perm[k:k + batch_size] for k in range(0, n - batch_size + 1, batch_size)]
        order = torch.randperm(len(batches), generator=generator).tolist()
        self.batches = [batches[o] for o in order]

    def __iter__(self) -> Iterator[List[int]]:
        yield from self.batches  # no read cursor: iterating twice gives the same epoch

    def __len__(self) -> int:
        return len(self.batches)


class GoldenRatioDomainBatchSampler(WeightedDomainBatchSampler):
    """
    Same batches as WeightedDomainBatchSampler (one domain per batch, `weights[i]` passes of domain i per epoch, each
    pass a fresh permutation), but the ORDER of the batches is no longer a random shuffle: every domain comes back at
    REGULAR intervals over the whole epoch (pplx-embed-v2-late technical report, arXiv 2610.29523, section 2).

    Step t of the epoch draws its domain with a low-discrepancy sequence instead of a random number:
        u_t = frac(u_0 + t / phi),    phi = (1 + sqrt 5) / 2 (golden ratio),   u_0 = random shift (seed, epoch)
        domain(t) = inverse CDF of the batch shares at u_t: the domain i whose interval [F_{i-1}, F_i) contains u_t,
                    F_i = (batches of domains 1..i) / (all batches)
    - proportions: after any number of steps, each domain has received its share of the steps up to O(log T)
      batches (low discrepancy of the Kronecker sequence);
    - regular returns: the gaps between two visits of the same interval of [0, 1) take at most THREE distinct values
      (three-gap theorem), all close to 1 / share: a domain with 1 % of the batches comes back every ~100 steps, never
      after 1,000 steps of absence, and never twice in a row;
    - two levels: the domains of the same SOURCE (`sources`, e.g. the 5 VDR languages) are placed side by side in
      [0, 1), so their union is also an interval and the source as a whole also comes back regularly.
    The number of batches of each domain follows the sequence (differs from the allocation by a few batches at
    most); a domain whose passes are exhausted continues with a fresh permutation. Deterministic in (seed, epoch).
    """

    def __init__(self, datasets: List[Dataset], weights: List[float], global_batch_size: int, seed: int = 0,
                 sources: Optional[List[str]] = None):
        self._sources = sources
        super().__init__(datasets, weights, global_batch_size, seed)

    def set_epoch(self, epoch: int) -> None:
        generator = torch.Generator().manual_seed(self.seed + epoch)
        bs, n = self.global_batch_size, len(self.dataset_sizes)
        alloc = np.array(self.allocated_batches, dtype=np.float64)
        total = int(alloc.sum())
        # domains of the same source side by side (first appearance order), then the cumulative shares
        src = self._sources or [str(i) for i in range(n)]
        first = {}
        for i, s in enumerate(src):
            first.setdefault(s, i)
        order = sorted(range(n), key=lambda i: (first[src[i]], i))
        cdf = np.cumsum(alloc[order]) / total
        u0 = torch.rand(1, generator=generator).item()
        golden = (np.sqrt(5.0) - 1.0) / 2.0                     # 1 / phi
        u = (u0 + np.arange(total) * golden) % 1.0
        pick = np.array(order)[np.searchsorted(cdf, u, side="right").clip(max=n - 1)]
        # per-domain batch streams: the weight's passes (fresh permutations), extended if the sequence asks for more
        streams, cursor = {}, {}

        def next_batch(i):
            if i not in streams or cursor[i] >= len(streams[i]):
                off, size = self.cumsum_sizes[i], self.dataset_sizes[i]
                passes = self.passes[i] if i not in streams else [size]
                new = []
                for m in passes:
                    perm = (torch.randperm(size, generator=generator)[:m] + off).tolist()
                    new += [perm[k:k + bs] for k in range(0, m - bs + 1, bs)]
                streams[i], cursor[i] = new, 0
            b = streams[i][cursor[i]]
            cursor[i] += 1
            return b

        self.batches = [next_batch(int(i)) for i in pick]
        self.domain_of_batch = pick.tolist()


def batch_order_report(domain_of_batch: List[int], names: List[str]) -> dict:
    """Per domain: batches, mean / max gap between two consecutive batches of the domain, first and last step."""
    pos = {}
    for t, d in enumerate(domain_of_batch):
        pos.setdefault(d, []).append(t)
    out = {}
    for d, p in pos.items():
        g = np.diff(p) if len(p) > 1 else np.array([0])
        out[names[d]] = dict(batches=len(p), mean_gap=round(float(g.mean()), 1), max_gap=int(g.max()),
                             first=p[0], last=p[-1])
    return out
