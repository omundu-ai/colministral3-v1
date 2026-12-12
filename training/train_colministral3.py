"""
train_colministral3.py
======================

Training script of ColMinistral3 (Ministral 3 backbone, late interaction, 320-d vectors) for visual document
retrieval. It trained the released models Omundu/colministral3-3b-v1 and Omundu/colministral3-8b-v1.

Trained components:
  - vision tower (Pixtral ViT)          : all parameters        (lr = --vision-lr)
  - multimodal projector                : all parameters        (lr = --vision-lr)
  - language model                      : frozen + DoRA adapters (lr = --lr)
                                          q/k/v/o/gate/up/down of every LLM layer
  - retrieval head custom_text_proj     : all parameters        (lr = --head-lr, default --lr)
  - SigLIP scale / bias                 : 2 scalars, fp32       (lr = --logit-lr, no weight decay)
  --freeze-vision: vision tower + projector frozen (taken from --init-from-checkpoint when given, then fixed);
                   only the DoRA adapters, the head and the SigLIP scale / bias are trained.

Loss: SigLIP sigmoid loss on MaxSim scores (SUM over query tokens), learnable scale and
bias, labels +1 for pairs sharing a page, -1 otherwise, sum over all B×B pairs / B,
with B the GLOBAL batch (in-batch negatives gathered across GPUs).
      --multi-positive-queries: +1 also for pairs whose queries have the same text (generic queries).
      --fn-mask-threshold t: probable false negatives (S_ij > t * S_ii) get no gradient.
      --hard-negatives k: k hard-negative pages per question, mined by the current model (colpali_engine.data.dynamic_hardneg).
      --neg-questions m: m negative questions per example whose page has some.

Memory: GradCache (CachedSigLIPMinistral) + non-reentrant gradient checkpointing.
Precision: frozen weights bf16, trainable weights fp32, compute under bf16 autocast.
Data:    --data-dir <dir>: one folder of parquet files per domain (the layout of the dataset
         Omundu/colministral3-train-v1, folder data/), see colpali_engine/data/train_data.py.
Batches: one domain per global batch, split in equal parts across GPUs.
         --domain-weights <json>: each domain is passed `weight` times per epoch; without it, UniMax allocation.
         --subset-batches N: train on the samples of the first N UniMax batches only, re-grouped into new
         batches at every later epoch (repetition test at a fixed step budget).
Eval:    --eval-steps N: ViDoRe v1 + v2 lite (colpali_engine/utils/vidore_eval.py) at step 0 and every N steps
         (--eval-full: full benchmarks), in <output-dir>/eval_vidore.jsonl; adapters of the best v1 and of the best
         v2 in <output-dir>/best_vidore_v1 and best_vidore_v2.

Launch (one node, 8 GPUs):

    torchrun --nproc_per_node 8 training/train_colministral3.py \
        --base-model mistralai/Ministral-3-3B-Instruct-2512-BF16 --data-dir <dataset>/data --output-dir <run dir> ...

Resume:  add  --resume-from-checkpoint <output-dir>/checkpoint-XXXX
Warm start (new run from trained weights): add  --init-from-checkpoint <run>/checkpoint-XXXX
"""

import argparse
import bisect
import json
import math
import os
import random

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import TrainerCallback, TrainingArguments

from colpali_engine.collators import VisualRetrieverCollator
from colpali_engine.data.sampler import (GoldenRatioDomainBatchSampler, RepeatedSubsetBatchSampler, UnimaxBatchSampler,
                                         WeightedDomainBatchSampler)
from colpali_engine.data.train_data import load_train_domains
from colpali_engine.loss.cached_contrastive_ministral import _compute_scores
from colpali_engine.loss.cached_siglip_ministral import CachedSigLIPMinistral
from colpali_engine.models.ministral.colministral3.modeling_ministral3 import ColMinistral
from colpali_engine.models.ministral.colministral3.processing_ministral3 import ColMinistral3Processor
from colpali_engine.trainer.contrastive_trainer_ministral import ContrastiveTrainerMinistral
from colpali_engine.utils.vidore_eval import ViDoReEvalCallback, ViDoReEvaluator, load_eval_sets

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")

# DoRA on the language model only (the vision tower uses the same module names, hence the anchor)
DORA_TARGET_MODULES = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
)
# Fully trained modules (saved with the adapter, reloaded on resume)
FULLY_TRAINED_MODULES = ["vision_tower", "multi_modal_projector", "custom_text_proj", "siglip_logit"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--base-model", type=str, required=True,
                   help="Backbone (Hub id or local folder), e.g. mistralai/Ministral-3-3B-Instruct-2512-BF16; the "
                        "retrieval head and the SigLIP scale / bias are created when absent.")
    p.add_argument("--data-dir", type=str, required=True,
                   help="Folder with one sub-folder of parquet files per domain: <dataset>/data of "
                        "Omundu/colministral3-train-v1 (colpali_engine/data/train_data.py).")
    p.add_argument("--max-visual-tokens", type=int, default=1572)
    p.add_argument("--global-batch-size", type=int, default=128,
                   help="Pairs per optimizer step over ALL GPUs (= size of the B×B score matrix).")
    p.add_argument("--mini-batch-size", type=int, default=4, help="GradCache encoder chunk (memory knob only).")
    p.add_argument("--score-chunk-size", type=int, default=16, help="Query rows per MaxSim chunk (memory knob only).")
    p.add_argument("--lr", type=float, default=2e-5, help="DoRA adapters + retrieval head.")
    p.add_argument("--vision-lr", type=float, default=5e-6, help="Vision tower + multimodal projector.")
    p.add_argument("--logit-lr", type=float, default=1e-3, help="SigLIP scale and bias.")
    p.add_argument("--head-lr", type=float, default=None,
                   help="Own learning rate for the retrieval head custom_text_proj (its own optimizer group, logged as "
                        "lr_head). Default: none, the head shares --lr with the DoRA adapters (previous behaviour, "
                        "same optimizer groups, so older checkpoints resume unchanged).")
    p.add_argument("--attn-implementation", choices=["flash_attention_2", "sdpa"], default="flash_attention_2",
                   help="Attention kernels of the vision tower and the LM. sdpa = PyTorch's built-in attention (same "
                        "computation), the fallback if flash-attn does not run on a GPU.")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--lr-scheduler-type", choices=["linear", "constant"], default="linear",
                   help="linear = warmup then linear decay to 0 (default); constant = the given LRs at every step "
                        "(short probes from --init-from-checkpoint).")
    p.add_argument("--num-train-epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1, help="Overrides epochs when > 0 (tests).")
    p.add_argument("--save-steps", type=int, default=250)
    p.add_argument("--save-total-limit", type=int, default=2)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--calibration-batches", type=int, default=4,
                   help="Global batches used to initialise scale/bias before step 0.")
    p.add_argument("--dataloader-num-workers", type=int, default=4)
    p.add_argument("--max-samples-per-dataset", type=int, default=None, help="Smoke tests only.")
    p.add_argument("--resume-from-checkpoint", type=str, default=None)
    p.add_argument("--init-from-checkpoint", type=str, default=None,
                   help="New run starting from the trained weights of a checkpoint (DoRA, vision tower, projector, "
                        "head, SigLIP scale/bias): step 0, fresh optimizer and LR schedule, no calibration.")
    p.add_argument("--rewarmup-steps", type=int, default=0,
                   help="Resume only: linear re-warmup from 0 to the peak LRs over N steps after the resume step, "
                        "then linear decay to 0 at the last step (warm restart). 0 = HF linear schedule.")
    p.add_argument("--rewarmup-start-step", type=int, default=None,
                   help="Step the re-warmup is anchored at (default: the resumed checkpoint's step). Set it to the "
                        "phase-2 start (e.g. 500) when resuming a phase-2 checkpoint, so the schedule is unchanged.")
    p.add_argument("--subset-batches", type=int, default=0,
                   help="Repetition test: one epoch = the first N batches of the UniMax epoch 0 (same data and order "
                        "as the first N steps of a normal run); later epochs re-group the same samples into new "
                        "batches. Combine with --max-steps. 0 = normal UniMax training.")
    p.add_argument("--domain-weights", type=str, default=None,
                   help="JSON {domain: weight}: the domains trained on, each passed `weight` times per epoch instead "
                        "of the UniMax allocation, e.g. training/configs/domain_weights_scratch_v1.json. Default: "
                        "every domain of --data-dir, UniMax allocation.")
    p.add_argument("--eval-steps", type=int, default=0,
                   help="ViDoRe v1 + v2 lite evaluation at step 0 and every N steps (multiple of --save-steps "
                        "advised). 0 = no evaluation.")
    p.add_argument("--eval-full", action="store_true",
                   help="Evaluate on the FULL ViDoRe v1 + v2 (every query, every page) instead of the lite subsets.")
    p.add_argument("--eval-v3", action="store_true",
                   help="With --eval-full: ViDoRe v3 (public tasks, every query and page) is evaluated too.")
    p.add_argument("--no-initial-eval", dest="initial_eval", action="store_false",
                   help="Skip the step-0 evaluation (e.g. --init-from-checkpoint whose scores are already known).")
    p.add_argument("--eval-batch-size", type=int, default=8, help="Pages / queries per forward pass in the eval.")
    p.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false",
                   help="Keep the activations instead of recomputing them in the backward pass: faster, more memory.")
    p.add_argument("--freeze-vision", action="store_true",
                   help="Freeze the vision tower + multimodal projector (after --init-from-checkpoint is loaded): "
                        "only DoRA + head + SigLIP scale/bias are trained.")
    p.add_argument("--train-projector-only", action="store_true",
                   help="Freeze everything except the multimodal projector (vision -> text adapter of the VLM) and "
                        "the SigLIP scale/bias: vision tower, text LM (DoRA) and retrieval head are frozen.")
    p.add_argument("--freeze-text", action="store_true",
                   help="Freeze the DoRA adapters of the text LM as well: with --freeze-vision, only the retrieval "
                        "head (custom_text_proj) + SigLIP scale/bias are trained.")
    p.add_argument("--eval-manifest", type=str,
                   default=os.path.join(CONFIGS, "vidore_lite_ids.json"),
                   help="Ids of the lite subsets (colpali_engine.utils.vidore_eval.build_manifest).")
    p.add_argument("--fn-mask-threshold", type=float, default=None,
                   help="Ignore probable false negatives: a negative scoring above this fraction of the positive's "
                        "score (e.g. 0.95) gets no gradient (see CachedSigLIPMinistral). Default: off.")
    p.add_argument("--multi-positive-queries", action="store_true",
                   help="In-batch pairs whose queries have the same text (case and spaces "
                        "ignored) are positives too, so a generic query repeated over many pages ('how many legend "
                        "labels are there ?') is never a positive and a negative of the same page. Default: off.")
    p.add_argument("--hard-negatives", type=int, default=0,
                   help="k > 0: k hard-negative pages per example, mined by the current model at every epoch start "
                        "(colpali_engine.data.dynamic_hardneg). 0 = in-batch negatives only (unchanged).")
    p.add_argument("--hardneg-pool", type=int, default=30, help="The k negatives are drawn among the top-M mined pages.")
    p.add_argument("--hardneg-candidates", type=int, default=200, help="Mining: candidates re-ranked per question.")
    p.add_argument("--mine-every", type=int, default=1, help="Mine again every N epochs.")
    p.add_argument("--hardneg-start-epoch", type=int, default=0,
                   help="Run from the raw backbone: the epochs before this one train with in-batch negatives only "
                        "(no hard-negative page, no mining) and without the false-negative rule, since an untrained "
                        "model's scores mean nothing; mining, the k hard negatives and the rule start at this epoch.")
    p.add_argument("--mine-page-batch", type=int, default=16)
    p.add_argument("--hardneg-tables", type=str, default=None,
                   help="Hard-negative tables already mined (<output-dir>/hardneg/mined_epochN.npz of a run): used "
                        "at every epoch instead of mining; an error if they do not match the loaded domains.")
    p.add_argument("--neg-questions", type=int, default=0,
                   help="m > 0: m negative questions (DocReRank) per example whose page has some (label 0 everywhere).")
    p.add_argument("--neg-question-weight", type=float, default=1.0)
    p.add_argument("--negatives-dir", type=str, default=None,
                   help="With --hard-negatives or --neg-questions: <dataset>/negatives of Omundu/colministral3-train-v1, "
                        "with negqueries.parquet (negative questions) and rows/negsets.parquet (original question of "
                        "each translation, so that a translation reuses its original question's mined negatives).")
    p.add_argument("--batch-order", choices=["golden", "random"], default="golden",
                   help="Order of the domain batches of --domain-weights over the epoch: golden = every domain comes "
                        "back at regular intervals (golden-ratio Kronecker sequence through the inverse CDF of the "
                        "batch shares, pplx-embed-v2-late); random = shuffled (previous behaviour).")
    p.add_argument("--domain-sources", type=str, default=None,
                   help="JSON {domain: source}: domains of the same source side by side, so that the source also "
                        "comes back regularly (e.g. training/configs/domain_sources_merged_v1.json).")
    p.add_argument("--query-aug-tokens", type=int, default=0,
                   help="Query augmentation tokens (processor.query_augmentation_token, '</s>') appended to every "
                        "query: training batches, hard-negative mining and the in-training ViDoRe eval.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if (args.hard_negatives > 0 or args.neg_questions > 0) and not args.negatives_dir:
        p.error("--hard-negatives / --neg-questions require --negatives-dir")
    if args.domain_weights and args.subset_batches:
        p.error("--domain-weights and --subset-batches cannot be combined")
    if args.init_from_checkpoint and args.resume_from_checkpoint:
        p.error("--init-from-checkpoint starts a new run; use --resume-from-checkpoint alone to continue a run")
    return args


def is_main() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


class SaveNowCallback(TrainerCallback):
    """`touch <output_dir>/SAVE_NOW` during training -> a checkpoint is saved at the end of the next step
    (checkpoint-<step>, rotated with the regular saves by --save-total-limit).
    Rank 0 reads the file and broadcasts the decision so every rank saves together; the file is then removed."""

    def __init__(self, output_dir):
        self.flag = os.path.join(output_dir, "SAVE_NOW")

    def on_step_end(self, args, state, control, **kwargs):
        go = torch.tensor([float(is_main() and os.path.exists(self.flag))], device="cuda")
        if dist.is_initialized():
            dist.broadcast(go, src=0)
        if go.item():
            control.should_save = True
            if is_main():
                os.remove(self.flag)
                print(f"SAVE_NOW: checkpoint at step {state.global_step}", flush=True)
        return control


def log(msg: str) -> None:
    if is_main():
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(args, device):
    model = ColMinistral.from_pretrained(
        args.base_model,
        dtype=getattr(args, "dtype", torch.bfloat16),                       # fp32 only in exactness tests
        attn_implementation=getattr(args, "attn_implementation", "flash_attention_2"),
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
        use_dora=True,
        bias="none",
        task_type="FEATURE_EXTRACTION",
        target_modules=DORA_TARGET_MODULES,
        modules_to_save=FULLY_TRAINED_MODULES,
    )
    model = get_peft_model(model, peft_config)

    # Mixed precision: trainable weights in fp32 (bf16 drops most small Adam updates), frozen ones stay bf16
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.to(device)

    # Non-reentrant checkpointing: with reentrant=True, text-only queries (no trainable input) would get no
    # gradient into the DoRA adapters. --no-gradient-checkpointing: activations kept (more memory, no recompute).
    if getattr(args, "gradient_checkpointing", True):
        model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def load_trained_weights(model, checkpoint):
    """Copies every trained weight of `checkpoint` (DoRA adapters + fully trained modules) into the fresh PEFT
    model. Optimizer, scheduler and step counter are not restored."""
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = load_file(os.path.join(checkpoint, "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, state)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    missing = trainable & set(result.missing_keys)
    assert not result.unexpected_keys and not missing, (result.unexpected_keys[:5], sorted(missing)[:5])
    log(f"Initialised from {checkpoint}: {len(state)} tensors, all {len(trainable)} trainable tensors loaded")


def describe_trainable(model, expect_dora=True):
    groups = {"vision_tower": 0, "multi_modal_projector": 0, "dora": 0, "custom_text_proj": 0, "siglip_logit": 0, "other": 0}
    n_dora_modules = 0
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = next((k for k in ("vision_tower", "multi_modal_projector", "custom_text_proj", "siglip_logit") if k in n), None)
        if key is None:
            key = "dora" if "lora_" in n else "other"
        groups[key] += p.numel()
        if "lora_A" in n:
            n_dora_modules += 1
    log("Trainable parameters:")
    for k, v in groups.items():
        log(f"  {k:24s} {v / 1e6:10.2f} M")
    n_layers = model.get_base_model().config.text_config.num_hidden_layers   # 26 (3B), 34 (8B), 40 (14B)
    log(f"  DoRA-adapted modules     {n_dora_modules} (expected {n_layers} x 7 = {n_layers * 7})")
    assert groups["other"] == 0, "Unexpected trainable parameters"
    assert n_dora_modules == (n_layers * 7 if expect_dora else 0)


def build_optimizer(model, args):
    head_lr = getattr(args, "head_lr", None)
    groups = {"dora_and_head": [], "head": [], "vision_and_projector": [], "siglip_logit": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "siglip_logit" in n:
            groups["siglip_logit"].append(p)
        elif "vision_tower" in n or "multi_modal_projector" in n:
            groups["vision_and_projector"].append(p)
        elif head_lr is not None and "custom_text_proj" in n:
            groups["head"].append(p)
        else:
            groups["dora_and_head"].append(p)
    # first group = DoRA (+ head without --head-lr): its lr is the `learning_rate` the HF Trainer logs
    param_groups = [
        {"params": groups["dora_and_head"], "lr": args.lr, "weight_decay": args.weight_decay,
         "name": "dora_and_head" if head_lr is None else "dora"},
        {"params": groups["head"], "lr": head_lr, "weight_decay": args.weight_decay, "name": "head"},
        {"params": groups["vision_and_projector"], "lr": args.vision_lr, "weight_decay": args.weight_decay,
         "name": "vision_and_projector"},
        {"params": groups["siglip_logit"], "lr": args.logit_lr, "weight_decay": 0.0, "name": "siglip_logit"},
    ]
    assert head_lr is None or groups["head"], "--head-lr: no trainable custom_text_proj parameter"
    param_groups = [g for g in param_groups if g["params"]]   # --freeze-vision: no vision group
    for g in param_groups:
        log(f"  optimizer group {g['name']:22s} {sum(p.numel() for p in g['params']):>12,d} params  lr={g['lr']:.1e}")
    return AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


# ---------------------------------------------------------------------------
# Scale / bias initialisation from the MaxSim (SUM) score distribution
# ---------------------------------------------------------------------------

@torch.no_grad()
def calibrate_logit_head(model, logit_head, train_datasets, collator, args, device, weights=None):
    """
    t0 = 10 / mean(#valid query tokens), b0 = -10 - t0 * mean(S)  over K global batches
    → every initial logit ≈ -10 + 10 * (S - mean S) / mean(N_q): SigLIP's starting point
    (all pairs at logit ≈ -10), expressed on SUM scores without dividing them.
    Computed on rank 0 and broadcast so every rank starts from identical values.
    The batches come from the training sampler type (UniMax, or the domain weights when given), another seed.
    """
    stats = torch.zeros(2, device=device, dtype=torch.float64)  # [log_scale, bias]
    model.eval()  # no DoRA dropout while measuring
    if is_main():
        if weights is None:
            sampler = UnimaxBatchSampler(
                datasets=train_datasets, global_batch_size=args.global_batch_size, max_epochs=2.0,
                generator=torch.Generator().manual_seed(args.seed + 1),
            )
            sampler.set_epoch(0)
        else:
            sampler = WeightedDomainBatchSampler(train_datasets, weights, args.global_batch_size, seed=args.seed + 1)
        offsets = sampler.cumsum_sizes
        q_lens, s_sum, s_cnt = [], 0.0, 0
        for b, indices in enumerate(sampler):
            if b >= args.calibration_batches:
                break
            examples = []
            for gi in indices:
                d = max(k for k in range(len(train_datasets)) if offsets[k] <= gi)
                examples.append(train_datasets[d][gi - offsets[d]])
            batch = collator(examples)
            embs = {}
            for prefix in (collator.query_prefix, collator.pos_doc_prefix):
                feat = {k[len(prefix):]: v.to(device) for k, v in batch.items() if k.startswith(prefix)}
                out = []
                for i in range(0, len(examples), args.mini_batch_size):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out.append(model(**{k: v[i:i + args.mini_batch_size] for k, v in feat.items()}).float())
                embs[prefix] = (torch.cat(out), feat["attention_mask"].bool())
            (q, qm), (d_, dm) = embs[collator.query_prefix], embs[collator.pos_doc_prefix]
            scores, _ = _compute_scores(q, d_, normalize=False, chunk_size=args.score_chunk_size, query_mask=qm, doc_mask=dm)
            q_lens.append(qm.sum(dim=1).float())
            s_sum += scores.double().sum().item()
            s_cnt += scores.numel()
            diag = scores.diag()
            off = scores[~torch.eye(len(examples), dtype=torch.bool, device=device)]
            print(f"[calibration] batch {b}: S diag mean {diag.mean():.2f} | off-diag mean {off.mean():.2f} "
                  f"std {off.std():.2f} | N_q mean {qm.sum(1).float().mean():.1f}", flush=True)
        n_q = torch.cat(q_lens).mean().item()
        t0 = 10.0 / n_q
        b0 = -10.0 - t0 * (s_sum / s_cnt)
        stats[0], stats[1] = math.log(t0), b0
        print(f"[calibration] mean N_q = {n_q:.2f}, mean S = {s_sum / s_cnt:.3f} → scale t0 = {t0:.4f}, bias b0 = {b0:.3f}",
              flush=True)
    model.train()
    if dist.is_initialized():
        dist.broadcast(stats, src=0)
    logit_head.log_scale.fill_(stats[0].item())
    logit_head.bias.fill_(stats[1].item())


# ---------------------------------------------------------------------------
# Trainer with the per-group optimizer
# ---------------------------------------------------------------------------

class ContrastiveTrainerWithCustomOptimizer(ContrastiveTrainerMinistral):
    """
    Uses the per-group optimizer, and adds to each logged line (next to HF's loss / grad_norm / lr):
      grad_norm_<component>  gradient norm per component, before clipping, for the logged step
      siglip_scale / siglip_bias, maxsim_pos / maxsim_neg (mean MaxSim of positive / negative pairs)
    """

    def __init__(self, *args, custom_optimizer=None, rewarmup=None, subset_batches=0, domain_weights=None,
                 batch_order="random", domain_sources=None, domain_names=None, **kwargs):
        self._domain_names = domain_names   # one name per training dataset: logged as 'domain' of each logged step
        self._batch_order = batch_order
        self._domain_sources = domain_sources   # one source name per training dataset, or None
        self._subset_batches = subset_batches
        self._domain_weights = domain_weights   # one weight per training dataset, or None for UniMax
        super().__init__(*args, **kwargs)
        self._custom_optimizer = custom_optimizer
        self._rewarmup = rewarmup   # (resume_step, warmup_steps) or None
        self._extra_logs = {}
        self._grad_groups = {}
        for n, p in self.model.named_parameters():
            if p.requires_grad and "siglip_logit" not in n:
                key = next((k for k in ("vision_tower", "multi_modal_projector", "custom_text_proj") if k in n), "dora")
                self._grad_groups.setdefault({"vision_tower": "vision", "multi_modal_projector": "projector",
                                              "custom_text_proj": "head"}.get(key, key), []).append(p)
        self._logit_head = self.loss_func.logit_head.modules_to_save["default"]

    def _get_train_sampler(self, dataset=None):
        if self._domain_weights is not None and self._train_dataset_list is not None:
            if self._batch_order == "golden":
                sampler = GoldenRatioDomainBatchSampler(self._train_dataset_list, self._domain_weights,
                                                        self.args.train_batch_size, seed=self.args.seed,
                                                        sources=self._domain_sources)
            else:
                sampler = WeightedDomainBatchSampler(self._train_dataset_list, self._domain_weights,
                                                     self.args.train_batch_size, seed=self.args.seed)
            assert list(self.train_dataset.cumulative_sizes) == sampler.cumsum_sizes[1:]
            self._unimax_sampler = sampler  # the epoch callback rebuilds the batches through set_epoch()
            return sampler
        sampler = super()._get_train_sampler(dataset)
        if self._subset_batches > 0 and self._train_dataset_list is not None:
            sampler = RepeatedSubsetBatchSampler(sampler, self._subset_batches, seed=self.args.seed)
            self._unimax_sampler = sampler  # the epoch callback re-groups the batches through set_epoch()
        return sampler

    def create_optimizer(self, *args, **kwargs):
        if self._custom_optimizer is not None:
            self.optimizer = self._custom_optimizer
            return self.optimizer
        return super().create_optimizer(*args, **kwargs)

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self._rewarmup is None:
            return super().create_scheduler(num_training_steps, optimizer)
        if self.lr_scheduler is None:
            start, warmup = self._rewarmup

            def lr_factor(step):
                # factor applied to each group's peak LR (base_lrs restored from the checkpoint)
                s = step - start
                if s < warmup:
                    return max(0.0, s / warmup)
                return max(0.0, (num_training_steps - step) / max(1, num_training_steps - start - warmup))

            self.lr_scheduler = LambdaLR(optimizer or self.optimizer, lr_factor)
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def training_step(self, *args, **kwargs):
        loss = super().training_step(*args, **kwargs)   # backward done, gradients synced, not yet clipped
        if (self.state.global_step + 1) % self.args.logging_steps == 0:
            with torch.no_grad():
                for g, params in self._grad_groups.items():
                    norms = [p.grad.norm() for p in params if p.grad is not None]
                    self._extra_logs[f"grad_norm_{g}"] = torch.stack(norms).norm().item() if norms else 0.0
                groups = {g.get("name"): g["lr"] for g in self.optimizer.param_groups}
                if "vision_and_projector" in groups:
                    self._extra_logs["lr_vision_projector"] = groups["vision_and_projector"]
                if "head" in groups:
                    self._extra_logs["lr_head"] = groups["head"]
                self._extra_logs["lr_siglip"] = groups.get("siglip_logit")
                self._extra_logs["siglip_scale"] = self._logit_head.log_scale.exp().item()
                self._extra_logs["siglip_bias"] = self._logit_head.bias.item()
                self._extra_logs.update(self.loss_func.last_stats)
                dom = self._step_domain()
                if dom is not None:
                    self._extra_logs["domain"] = dom
        return loss

    def _step_domain(self):
        """Domain of the batch of the current step: one domain per global batch, read from the sampler's batches of
        the current epoch (every epoch has len(sampler) steps, gradient accumulation 1)."""
        s = getattr(self, "_unimax_sampler", None)
        if not self._domain_names or s is None or not getattr(s, "batches", None) or not hasattr(s, "cumsum_sizes"):
            return None
        first = s.batches[self.state.global_step % len(s.batches)][0]
        return self._domain_names[bisect.bisect_right(s.cumsum_sizes, first) - 1]

    def log(self, logs, *args, **kwargs):
        if "loss" in logs:
            logs.update(self._extra_logs)
        super().log(logs, *args, **kwargs)


def main():
    args = parse_args()

    if os.path.isdir(args.output_dir) and os.listdir(args.output_dir) and args.resume_from_checkpoint is None:
        raise SystemExit(f"{args.output_dir} is not empty: pass --resume-from-checkpoint or use another directory.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # TrainingArguments first: it initialises torch.distributed under torchrun
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        # With split_batches=True, this is the GLOBAL batch: each batch from the sampler is split
        # in equal contiguous parts across processes (one dataset per global batch)
        per_device_train_batch_size=args.global_batch_size,
        accelerator_config={"split_batches": True},
        gradient_accumulation_steps=1,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="no",
        bf16=True,
        gradient_checkpointing=False,           # enabled manually (non-reentrant) in build_model
        remove_unused_columns=False,
        report_to="none",
        max_grad_norm=1.0,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=True,
        ddp_find_unused_parameters=False,
        ddp_timeout=4 * 3600,                   # rank 0 may build the page-id caches while the others wait
        seed=args.seed,
    )
    device = training_args.device
    world_size = training_args.world_size
    assert args.global_batch_size % world_size == 0
    log(f"world_size={world_size}  global batch={args.global_batch_size}  per GPU={args.global_batch_size // world_size}")

    processor = ColMinistral3Processor.from_pretrained(args.base_model, max_num_visual_tokens=args.max_visual_tokens)
    collator = VisualRetrieverCollator(processor=processor, max_length=256, n_augmentation_tokens=args.query_aug_tokens,
                                       pixel_values_dtype=torch.bfloat16)
    if args.query_aug_tokens:
        log(f"Query augmentation: {args.query_aug_tokens} x {processor.query_augmentation_token!r} appended to every query")

    model = build_model(args, device)
    describe_trainable(model)
    if args.init_from_checkpoint:
        load_trained_weights(model, args.init_from_checkpoint)
    if args.freeze_vision:
        frozen = 0
        for n, p in model.named_parameters():
            if "vision_tower" in n or "multi_modal_projector" in n:
                p.requires_grad_(False)
                frozen += p.numel()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"--freeze-vision: vision tower + projector frozen ({frozen / 1e6:.1f} M params); "
            f"trainable (DoRA + head + SigLIP): {trainable / 1e6:.1f} M")
    if args.freeze_text:
        frozen = 0
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(False)
                frozen += p.numel()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"--freeze-text: DoRA adapters frozen ({frozen / 1e6:.1f} M params); "
            f"trainable: {trainable / 1e6:.3f} M")
    if args.train_projector_only:
        assert not (args.freeze_vision or args.freeze_text)
        for n, p in model.named_parameters():
            if p.requires_grad and not ("multi_modal_projector" in n or "siglip_logit" in n):
                p.requires_grad_(False)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"--train-projector-only: only multi_modal_projector + SigLIP scale/bias trained: {trainable / 1e6:.2f} M")
    if args.freeze_vision or args.freeze_text or args.train_projector_only:
        describe_trainable(model, expect_dora=not (args.freeze_text or args.train_projector_only))
    logit_head = model.base_model.model.siglip_logit   # ModulesToSaveWrapper → routes to the trainable copy

    # Datasets (rank 0 builds the page-id caches first, the others then read them)
    if dist.is_initialized() and not is_main():
        dist.barrier()
    weights = None
    if args.domain_weights:
        with open(args.domain_weights) as f:
            domain_weights = json.load(f)
        domains, weights = list(domain_weights), list(domain_weights.values())
        log("Domain weights (passes per epoch): " + ", ".join(f"{d} x{w:g}" for d, w in domain_weights.items()))
    else:
        domains = sorted(d for d in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, d)))
    log(f"All {len(domains)} domains read from {args.data_dir}")
    train_datasets = load_train_domains(args.data_dir, domains, max_samples_per_dataset=args.max_samples_per_dataset,
                                        query_groups=args.multi_positive_queries)
    if args.multi_positive_queries:
        log("Labels: same page OR same query text => positive (--multi-positive-queries)")
    if dist.is_initialized() and is_main():
        dist.barrier()

    base_collator = collator
    miner = None
    assert args.hardneg_start_epoch == 0 or args.hard_negatives > 0, "--hardneg-start-epoch needs --hard-negatives"
    if args.hard_negatives > 0 or args.neg_questions > 0:
        import pandas as pd
        from colpali_engine.data.dynamic_hardneg import HardNegCollator, HardNegDataset, HardNegMiner
        negq = {}
        if args.neg_questions > 0:
            t = pd.read_parquet(os.path.join(args.negatives_dir, "negqueries.parquet"))
            for d, p, qs in zip(t.domain, t.page_id, t.negative_queries):
                negq.setdefault(d, {}).setdefault(int(p), []).extend(list(qs))
            log(f"Negative questions: {sum(len(v) for v in negq.values())} pages "
                f"({', '.join(f'{d} {len(v)}' for d, v in negq.items())}), {args.neg_questions} per example")
        rows = pd.read_parquet(os.path.join(args.negatives_dir, "rows.parquet"))
        sets = pd.read_parquet(os.path.join(args.negatives_dir, "negsets.parquet"), columns=["set_id", "query"])
        tr = rows[(rows.variant == "translation") & (rows.set_id >= 0)].merge(sets, on="set_id", suffixes=("", "_orig"))
        orig_q = {(d, q, int(p)): o for d, q, p, o in zip(tr.domain, tr["query"], tr.page_id, tr.query_orig)}
        log(f"Translations mapped to their original question: {len(orig_q)}")
        wrapped = []
        for d, ds in zip(domains, train_datasets):
            keys = [orig_q.get((d, q, int(p)), q) for q, p in zip(ds.data["query"], ds.data["page_id"])]
            wrapped.append(HardNegDataset(ds, d, args.hard_negatives, args.neg_questions, seed=args.seed,
                                          neg_questions=negq.get(d), key_queries=keys))
        train_datasets = wrapped
        collator = HardNegCollator(processor=processor, max_length=256, n_augmentation_tokens=args.query_aug_tokens,
                                   pixel_values_dtype=torch.bfloat16)
        if args.fn_mask_threshold is None:
            args.fn_mask_threshold = 0.95
            log("Hard negatives: false-negative rule t = 0.95 (a negative scored above 0.95 x its question's "
                "positive score is ignored)")
        if args.hard_negatives > 0:
            miner = HardNegMiner(processor, train_datasets, pool_size=args.hardneg_pool,
                                 n_candidates=args.hardneg_candidates, threshold=args.fn_mask_threshold,
                                 page_batch=args.mine_page_batch, n_aug=args.query_aug_tokens,
                                 out_dir=os.path.join(args.output_dir, "hardneg"), tables_path=args.hardneg_tables)
            log(f"Hard negatives: {args.hard_negatives} per example among the top {args.hardneg_pool} mined by the "
                f"current model every {args.mine_every} epoch(s) ({args.hardneg_candidates} candidates re-ranked)"
                + (f", from epoch {args.hardneg_start_epoch} on (before: in-batch negatives only, no false-negative "
                   f"rule)" if args.hardneg_start_epoch else ""))

    if args.init_from_checkpoint:
        log(f"SigLIP head: from {args.init_from_checkpoint}: "
            f"scale={logit_head.modules_to_save['default'].log_scale.exp().item():.4f} "
            f"bias={logit_head.modules_to_save['default'].bias.item():.3f}")
    elif args.resume_from_checkpoint is None:
        calibrate_logit_head(model, logit_head.modules_to_save["default"],
                             [getattr(d, "base", d) for d in train_datasets], base_collator, args, device, weights=weights)
        log(f"SigLIP head: scale={logit_head.modules_to_save['default'].log_scale.exp().item():.4f} "
            f"bias={logit_head.modules_to_save['default'].bias.item():.3f}")
    else:
        log(f"SigLIP head: restored from {args.resume_from_checkpoint} (with all trained weights)")

    loss_func = CachedSigLIPMinistral(
        model=model,
        logit_head=logit_head,
        mini_batch_size=args.mini_batch_size,
        score_chunk_size=args.score_chunk_size,
        false_negative_threshold=args.fn_mask_threshold,
        neg_query_weight=args.neg_question_weight,
    )
    optimizer = build_optimizer(model, args)

    rewarmup = None
    if args.rewarmup_steps > 0:
        if args.resume_from_checkpoint is None:
            raise SystemExit("--rewarmup-steps requires --resume-from-checkpoint")
        with open(os.path.join(args.resume_from_checkpoint, "trainer_state.json")) as f:
            resume_step = json.load(f)["global_step"]
        start = resume_step if args.rewarmup_start_step is None else args.rewarmup_start_step
        rewarmup = (start, args.rewarmup_steps)
        log(f"LR schedule: resume at step {resume_step}; re-warmup anchored at step {start}: linear from 0 to the "
            f"peak LRs over steps {start}-{start + args.rewarmup_steps}, then linear decay to 0 at the last step")

    sources = None
    if args.domain_sources and weights is not None:
        src_map = json.load(open(args.domain_sources))
        sources = [src_map.get(d, d) for d in domains]
    if weights is not None:
        log(f"Batch order: {args.batch_order}" + (f" (sources: {', '.join(sorted(set(sources)))})" if sources else ""))
    trainer = ContrastiveTrainerWithCustomOptimizer(
        batch_order=args.batch_order,
        domain_names=list(domains) if weights is not None else None,
        domain_sources=sources,
        custom_optimizer=optimizer,
        rewarmup=rewarmup,
        subset_batches=args.subset_batches,
        domain_weights=weights,
        loss_func=loss_func,
        query_prefix=collator.query_prefix,
        pos_doc_prefix=collator.pos_doc_prefix,
        model=model,
        args=training_args,
        train_dataset=train_datasets,
        data_collator=collator,
    )
    if args.eval_steps > 0:
        label = "full" if args.eval_full else "lite"
        evaluator = ViDoReEvaluator(processor, load_eval_sets(None if args.eval_full else args.eval_manifest,
                                                              with_v3=args.eval_v3),
                                    batch_size=args.eval_batch_size,
                                    query_suffix=processor.query_augmentation_token * args.query_aug_tokens)
        trainer.add_callback(ViDoReEvalCallback(evaluator, args.eval_steps, args.output_dir, processor, label=label,
                                                eval_at_start=args.initial_eval))
        log(f"ViDoRe v1 + v2{' + v3' if args.eval_v3 else ''} {label} eval at step 0 and every {args.eval_steps} steps "
            f"({sum(len(s['corpus']) for s in evaluator.sets)} pages)")

    if miner is not None:
        from colpali_engine.data.dynamic_hardneg import HardNegMiningCallback
        trainer.add_callback(HardNegMiningCallback(miner, every=args.mine_every, start_epoch=args.hardneg_start_epoch,
                                                   loss=loss_func))
    trainer.add_callback(SaveNowCallback(args.output_dir))
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    trainer.save_model(args.output_dir)
    if is_main():
        processor.save_pretrained(args.output_dir)
    log("Done.")


if __name__ == "__main__":
    main()
