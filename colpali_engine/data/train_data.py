"""
Training data of ColMinistral3: one dataset per domain, read from parquet files.

Layout (the one of https://huggingface.co/datasets/Omundu/colministral3-train-v1, folder data/):

    <data_dir>/<domain>/*.parquet      columns: query (str), image (page image), page_id (int), ...

`page_id` is shared by all copies of a page (identical or re-encoded): the in-batch pairs sharing a page are
positives of each other.
"""
import glob
import hashlib
import os
from typing import Dict, List, Optional

from datasets import load_dataset

from colpali_engine.data.dataset import ColPaliEngineDataset

PAGE_ID_COLUMN = "page_id"
QUERY_GROUP_COLUMN = "query_group"


def query_group_ids(queries: List[str]) -> List[int]:
    """One id per query, equal for the same text up to case and whitespace ("How many  legend labels?" and
    "how many legend labels?" share it). Stable across processes and runs (blake2b, not Python's salted hash()),
    so every rank labels the gathered batch the same way."""

    def gid(q):
        text = " ".join((q or "").lower().split())
        return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little") >> 1
    return [gid(q) for q in queries]


def load_train_domains(
    data_dir: str,
    domains: List[str],
    max_samples_per_dataset: Optional[int] = None,
    num_proc: int = 16,
    query_groups: bool = False,
    domain_dirs: Optional[Dict[str, str]] = None,
) -> List[ColPaliEngineDataset]:
    """
    One dataset per domain, in the order of `domains`, read from <data_dir>/<domain>/*.parquet (or from
    `domain_dirs[domain]` when given).
    `max_samples_per_dataset` reads only the first files of each domain and keeps their first N rows (smoke tests only).
    Pairs with an empty or blank query are always dropped.
    `query_groups=True` adds a query-text id per pair (query_group_ids): pairs whose queries have the same text are
    then labelled positive with each other too (generic queries repeated over many pages, see CachedSigLIPMinistral).
    """
    import pyarrow.parquet as pq

    train_datasets = []
    for domain in domains:
        folder = (domain_dirs or {}).get(domain) or os.path.join(data_dir, domain)
        files = sorted(glob.glob(os.path.join(folder, "*.parquet")))
        assert files, (f"no parquet file for domain {domain!r} in {folder}: download it, or remove the domain from "
                       f"the domain weights")
        if max_samples_per_dataset is not None:
            n, k = 0, 0
            while k < len(files) and n < max_samples_per_dataset:
                n += pq.ParquetFile(files[k]).metadata.num_rows
                k += 1
            files = files[:k]
        ds = load_dataset("parquet", data_files=files, split="train", num_proc=min(num_proc, len(files)))
        if max_samples_per_dataset is not None:
            ds = ds.select(range(min(max_samples_per_dataset, len(ds))))
        # Pairs with an empty (or blank) query teach nothing: dropped
        queries = ds["query"]                             # reads the query column only
        keep = [i for i, q in enumerate(queries) if q is not None and q.strip()]
        if len(keep) < len(ds):
            print(f"   {domain}: {len(ds) - len(keep)} pairs with an empty query dropped")
            ds = ds.select(keep)                          # index mapping, the table is not rewritten
            queries = [queries[i] for i in keep]
        group_column = None
        if query_groups:
            ids = query_group_ids(queries)
            ds = ds.add_column(QUERY_GROUP_COLUMN, ids)   # in-memory column next to the memory-mapped table
            group_column = QUERY_GROUP_COLUMN
            n_shared = len(ids) - len(set(ids))
            print(f"   ✅ {domain}: {len(ds)} examples, {len(set(ids))} distinct query texts "
                  f"({n_shared} pairs repeat an earlier query text)")
        else:
            print(f"   ✅ {domain}: {len(ds)} examples")
        train_datasets.append(ColPaliEngineDataset(ds, pos_target_column_name="image", page_id_column_name=PAGE_ID_COLUMN,
                                                   query_group_column_name=group_column))

    total = sum(len(d) for d in train_datasets)
    print(f"\n📊 Total train examples across all datasets: {total}")
    return train_datasets
