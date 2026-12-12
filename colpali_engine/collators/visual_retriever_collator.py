import random
from typing import Any, Dict, List, Optional, Union

import torch
from PIL.Image import Image

from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.utils.processing_utils import BaseVisualRetrieverProcessor

N_AUGMENTATION_TOKENS = 10


def prefix_keys(data: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    return {f"{prefix}{k}": v for k, v in data.items()}


class VisualRetrieverCollator:

    query_prefix = "query_"
    pos_doc_prefix = "doc_"
    neg_doc_prefix = "neg_doc_"

    def __init__(
        self,
        processor: BaseVisualRetrieverProcessor,
        max_length: int = 2048,
        n_augmentation_tokens: int = N_AUGMENTATION_TOKENS,
        pixel_values_dtype: Optional[torch.dtype] = None,
    ):
        self.processor = processor
        # e.g. torch.bfloat16: halves the RAM of the batches prepared by the dataloader workers. Same result when the
        # model runs under bf16 autocast: the vision patch conv rounds its input to bf16 anyway.
        self.pixel_values_dtype = pixel_values_dtype
        self.max_length = max_length
        self.n_augmentation_tokens = n_augmentation_tokens
        self.image_token_id = None

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        queries: List[Union[None, str, Image]] = []
        pos_targets: List[Union[str, Image]] = []
        neg_targets: List[Union[str, Image]] = []
        page_ids: List[int] = []
        query_groups: List[int] = []

        for example in examples:
            assert ColPaliEngineDataset.QUERY_KEY in example, f"Missing {ColPaliEngineDataset.QUERY_KEY} in example."
            query = example[ColPaliEngineDataset.QUERY_KEY]
            sampled_query = random.choice(query) if isinstance(query, list) else query
            queries.append(sampled_query)

            assert ColPaliEngineDataset.POS_TARGET_KEY in example, (
                f"Missing {ColPaliEngineDataset.POS_TARGET_KEY} in example."
            )
            pos_tgt = example[ColPaliEngineDataset.POS_TARGET_KEY]
            sample_pos = random.choice(pos_tgt) if isinstance(pos_tgt, list) else pos_tgt
            pos_targets.append(sample_pos)

            neg_tgt = example.get(ColPaliEngineDataset.NEG_TARGET_KEY, None)
            if neg_tgt is not None:
                neg_targets.append(neg_tgt)

            page_id = example.get(ColPaliEngineDataset.PAGE_ID_KEY, None)
            if page_id is not None:
                page_ids.append(page_id)

            query_group = example.get(ColPaliEngineDataset.QUERY_GROUP_KEY, None)
            if query_group is not None:
                query_groups.append(query_group)

        assert all(isinstance(q, str) for q in queries), (
            "All queries must be strings, this collator does not support images in queries."
        )

        # Le prefix et l'augmentation sont assembles ici.
        # process_texts ne doit PAS re-ajouter les augmentation tokens.
        queries = [
            self.processor.query_prefix + q + self.processor.query_augmentation_token * self.n_augmentation_tokens
            for q in queries
        ]
        batch_query = self.auto_collate(queries, key_prefix=self.query_prefix)

        batch_pos_target = self.auto_collate(pos_targets, key_prefix=self.pos_doc_prefix)
        batch_neg_target = self.auto_collate(neg_targets, key_prefix=self.neg_doc_prefix) if neg_targets else {}

        # Page identity of each positive document (same page => same id), used to label
        # in-batch pairs that share a page as positives. Not prefixed: never fed to the model.
        batch_page_ids = {}
        if page_ids:
            assert len(page_ids) == len(examples), "page_id must be set for all examples or none."
            batch_page_ids = {"page_ids": torch.tensor(page_ids, dtype=torch.long)}
        # Query-text identity (same text => same id): pairs whose queries share it are also in-batch positives
        if query_groups:
            assert len(query_groups) == len(examples), "query_group must be set for all examples or none."
            batch_page_ids["query_groups"] = torch.tensor(query_groups, dtype=torch.long)

        return {
            **batch_query,
            **batch_pos_target,
            **batch_neg_target,
            **batch_page_ids,
        }

    def auto_collate(self, batch: List[Union[str, Image]], key_prefix: str = "") -> Dict[str, Any]:
        all_types = set(type(item) for item in batch)
        if str in all_types and Image in all_types:
            raise ValueError(f"Batch contains mixed types: {all_types}. Expected all items to be of the same type.")
        if isinstance(batch[0], str):
            proc_batch = self.processor.process_texts(texts=batch)
        elif isinstance(batch[0], Image):
            proc_batch = self.processor.process_images(images=batch)
        elif isinstance(batch[0], list):
            if isinstance(batch[0][0], str):
                batch_size = len(batch)
                all_texts = [text for texts in batch for text in texts]
                num_negatives = len(all_texts) // batch_size
                proc_batch = self.processor.process_texts(texts=all_texts)
            elif isinstance(batch[0][0], Image):
                batch_size = len(batch)
                all_imgs = [img for imgs in batch for img in imgs]
                num_negatives = len(all_imgs) // batch_size
                proc_batch = self.processor.process_images(images=all_imgs)
            else:
                raise ValueError(f"Unsupported batch type: {type(batch[0][0])}. Expected str or Image.")
            for k, v in proc_batch.items():
                if isinstance(v, torch.Tensor):
                    proc_batch[k] = v.view(batch_size, num_negatives, *v.shape[1:])
        else:
            raise ValueError(f"Unsupported batch type: {type(batch[0])}. Expected str or Image.")
        if self.pixel_values_dtype is not None and "pixel_values" in proc_batch:
            proc_batch["pixel_values"] = proc_batch["pixel_values"].to(self.pixel_values_dtype)
        return prefix_keys(proc_batch, key_prefix)
