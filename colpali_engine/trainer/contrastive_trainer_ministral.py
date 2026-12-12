"""
ContrastiveTrainerMinistral
===========================

Drop-in replacement for ContrastiveTrainer, adapted for ColMinistral + GradCache.

Fixes vs previous version:
  - _concat_datasets no longer rounds/truncates datasets. Rounding caused
    cumsum_sizes mismatch between UnimaxBatchSampler and ConcatDataset → IndexError.
  - train_dataset and UnimaxBatchSampler are always built from the exact same
    dataset objects (no copies, no truncation) so their offset tables stay in sync.
  - set_epoch() is called at the start of each epoch via on_epoch_begin so the
    sampler reshuffles correctly across epochs (not just epoch 0).
"""

from functools import partial
from typing import Dict, List, Optional

import datasets
import torch
from torch.utils.data import ConcatDataset, Dataset, DataLoader, Sampler
from transformers import Trainer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from transformers import is_datasets_available
from transformers.trainer_utils import seed_worker

from colpali_engine.data.sampler import UnimaxBatchSampler


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _concat_datasets(dataset_list: List[Dataset]) -> ConcatDataset:
    """
    Concatenate datasets as-is — no rounding, no truncation.

    The batch sampler (UnimaxBatchSampler, drop_last=True) handles incomplete
    batches at the tail of each dataset. Any size manipulation here would
    desynchronise cumsum_sizes between the sampler and the ConcatDataset,
    causing IndexError when the sampler emits global indices.
    """
    return ConcatDataset(dataset_list)


class _UnimaxEpochCallback(TrainerCallback):
    """Forwards HF's on_epoch_begin event to the trainer so the UniMax sampler reshuffles each epoch."""

    def __init__(self, trainer: "ContrastiveTrainerMinistral"):
        self.trainer = trainer

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.trainer.on_epoch_begin(args, state, control, **kwargs)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class ContrastiveTrainerMinistral(Trainer):
    """
    Trainer for ColMinistral with GradCache-based contrastive loss.

    Parameters
    ----------
    loss_func : CachedContrastiveMinistral
        The cached contrastive loss instance (handles GradCache internally).
    query_prefix : str
        Key prefix for query tensors in the collated batch dict. Default "query_".
    pos_doc_prefix : str
        Key prefix for positive document tensors. Default "doc_".
    """

    def __init__(
        self,
        loss_func,
        query_prefix: str = "query_",
        pos_doc_prefix: str = "doc_",
        **kwargs,
    ):
        # ── eval_dataset: unwrap list → ConcatDataset ───────────────────────
        if isinstance(kwargs.get("eval_dataset"), list):
            kwargs["eval_dataset"] = _concat_datasets(kwargs["eval_dataset"])

        # ── train_dataset: keep original list for UniMax sampler AND build
        #    a ConcatDataset from the SAME objects for HF Trainer internals.
        #    Critical: both must reference identical dataset objects so that
        #    UnimaxBatchSampler.cumsum_sizes == ConcatDataset.cumulative_sizes.
        if isinstance(kwargs.get("train_dataset"), list):
            self._train_dataset_list = kwargs["train_dataset"]   # ← kept for UniMax
            kwargs["train_dataset"] = _concat_datasets(self._train_dataset_list)
        else:
            self._train_dataset_list = None                       # single dataset path

        super().__init__(**kwargs)

        self.loss_func      = loss_func
        self.query_prefix   = query_prefix
        self.pos_doc_prefix = pos_doc_prefix

        # Never silently drop dataset columns
        self.args.remove_unused_columns = False

        # Will hold reference to the active sampler so set_epoch() can reach it
        self._unimax_sampler: Optional[UnimaxBatchSampler] = None
        self.add_callback(_UnimaxEpochCallback(self))

    # ------------------------------------------------------------------
    # Epoch hook — reshuffle UniMax sampler at the start of every epoch
    # (HF Trainer only calls on_epoch_begin on callbacks, never on the
    #  Trainer itself, hence the _UnimaxEpochCallback registered in __init__)
    # ------------------------------------------------------------------

    def on_epoch_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if self._unimax_sampler is not None:
            epoch = int(state.epoch) if state.epoch is not None else 0
            self._unimax_sampler.set_epoch(epoch)

    # ------------------------------------------------------------------
    # UniMax dataloader — only active when a dataset list was provided
    # ------------------------------------------------------------------

    def get_train_dataloader(self) -> DataLoader:
        if self._train_dataset_list is None:
            return super().get_train_dataloader()

        dataset = self.train_dataset  # the ConcatDataset built in __init__

        data_collator = self.data_collator
        if is_datasets_available() and isinstance(dataset, datasets.Dataset):
            dataset = self._remove_unused_columns(dataset, description="Training")
        else:
            data_collator = self._get_collator_with_removed_columns(
                self.data_collator, description="Training"
            )

        sampler = self._get_train_sampler()

        dataloader_params = {
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "batch_sampler": sampler,
            "prefetch_factor": self.args.dataloader_prefetch_factor,
            "worker_init_fn": partial(
                seed_worker,
                num_workers=self.args.dataloader_num_workers,
                rank=self.args.process_index,
            ),
        }

        return self.accelerator.prepare(DataLoader(dataset, **dataloader_params))

    def _get_train_sampler(self, dataset=None) -> Optional[Sampler]:
        if self._train_dataset_list is None:
            return super()._get_train_sampler(dataset)

        generator = torch.Generator()
        generator.manual_seed(self.args.seed)

        sampler = UnimaxBatchSampler(
            datasets=self._train_dataset_list,
            global_batch_size=self.args.train_batch_size,
            max_epochs=2.0,
            generator=generator,
        )
        sampler.set_epoch(0)  # initialise for epoch 0

        # Keep reference so on_epoch_begin can call set_epoch() each epoch
        self._unimax_sampler = sampler

        # Sanity check: sampler and ConcatDataset must agree on cumulative sizes
        concat_ds = self.train_dataset
        if hasattr(concat_ds, "cumulative_sizes"):
            assert list(concat_ds.cumulative_sizes) == sampler.cumsum_sizes[1:], (
                f"cumsum mismatch!\n"
                f"  ConcatDataset : {list(concat_ds.cumulative_sizes)}\n"
                f"  UnimaxSampler : {sampler.cumsum_sizes[1:]}\n"
                "Ensure _train_dataset_list objects are not modified between "
                "ConcatDataset construction and UnimaxBatchSampler construction."
            )

        return sampler

    # ------------------------------------------------------------------
    # Unpack flat batch dict → (query_dict, doc_dict)
    # ------------------------------------------------------------------

    def _unpack_batch(self, inputs: Dict[str, torch.Tensor]):
        query_inputs = {
            k[len(self.query_prefix):]: v
            for k, v in inputs.items()
            if k.startswith(self.query_prefix)
        }
        doc_inputs = {
            k[len(self.pos_doc_prefix):]: v
            for k, v in inputs.items()
            if k.startswith(self.pos_doc_prefix)
        }
        return query_inputs, doc_inputs

    @staticmethod
    def _loss_kwargs(inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Page identity of the positives (same page => in-batch positive), and query-text identity (same query
        # text => in-batch positive), when the dataset provides them
        kw = {k: inputs[k] for k in ("page_ids", "query_groups") if k in inputs}
        # hard negatives / negative questions (colpali_engine.data.dynamic_hardneg.HardNegCollator)
        kw.update({k[3:]: inputs[k] for k in ("hn_doc_page_ids", "hn_doc_valid", "hn_negq_valid") if k in inputs})
        return kw

    # ------------------------------------------------------------------
    # compute_loss — training step
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        model,
        inputs: Dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Optional[int] = None,
    ):
        query_inputs, doc_inputs = self._unpack_batch(inputs)
        loss = self.loss_func(sentence_features=[query_inputs, doc_inputs], **self._loss_kwargs(inputs))

        if return_outputs:
            return loss, None
        return loss

    # ------------------------------------------------------------------
    # prediction_step — eval step (no-grad path of GradCache loss)
    # ------------------------------------------------------------------

    def prediction_step(
        self,
        model,
        inputs: Dict[str, torch.Tensor],
        prediction_loss_only: bool,
        ignore_keys=True,
    ):
        if not prediction_loss_only:
            raise ValueError("Only prediction_loss_only=True is supported.")

        with torch.no_grad():
            query_inputs, doc_inputs = self._unpack_batch(inputs)
            loss = self.loss_func(sentence_features=[query_inputs, doc_inputs], **self._loss_kwargs(inputs))
            

        return loss, None, None

