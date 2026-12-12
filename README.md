# ColMinistral3 v1: inference and training code

ColMinistral3 is a visual document retrieval model. It reads a page as an image (no OCR, no layout parsing) and
turns it into about 1,150 vectors of 320 dimensions; a text query becomes one vector per token, and pages are ranked
by late interaction (MaxSim, as in ColBERT and ColPali).

This repository holds the code needed to run the model, and the code that trained it (see [Training](#training)).
The weights, the results and the model cards are on Hugging Face:

| Model | Weights | GPU memory | Free Colab / Kaggle GPU (T4, 16 GB) |
|---|---|---:|---|
| ColMinistral3 3B v1 | [Omundu/colministral3-3b-v1](https://huggingface.co/Omundu/colministral3-3b-v1) | 8.0 GiB | yes |
| ColMinistral3 8B v1 | [Omundu/colministral3-8b-v1](https://huggingface.co/Omundu/colministral3-8b-v1) | 16.4 GiB | no: 24 GB or more (L4, A10G, A100, H100) |

## Installation

To use the models, `transformers` is enough: the model and processor code is in each Hugging Face repository and is
loaded with `trust_remote_code=True`.

```bash
pip install "transformers>=5.5"
```

flash-attention is optional: on an Ampere or newer GPU with `flash-attn` installed, pass
`attn_implementation="flash_attention_2"` to `from_pretrained` (faster, pages can be batched); otherwise PyTorch sdpa
is used, which works on CPU and on T4 GPUs (encode pages one at a time).

This repository (`pip install "git+https://github.com/omundu-ai/colministral3-v1.git"`, package `colpali_engine`) is
needed only to train (see [Training](#training)).

## Quick start (Jupyter notebook, Colab, Kaggle)

Cell 1, install (once per session):

```python
%pip install -q "transformers>=5.5" datasets
```

Cell 2, encode 4 pages and 4 questions, then score them:

```python
import torch
from datasets import load_dataset
from transformers import AutoModel, AutoProcessor

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained("Omundu/colministral3-3b-v1", dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
processor = AutoProcessor.from_pretrained("Omundu/colministral3-3b-v1", trust_remote_code=True)

# 4 pages of ViDoRe (DocVQA) and the question asked about each of them
rows = list(load_dataset("vidore/docvqa_test_subsampled", split="test", streaming=True).take(4))
pages = [r["image"].convert("RGB") for r in rows]
queries = [r["query"] for r in rows]

page_embs = [model.encode(processor.process_images([p]))[0] for p in pages]   # one page at a time (sdpa)
query_embs = model.encode(processor.process_queries(queries))                  # (4, n_tokens, 320)
scores = processor.score_multi_vector(query_embs, page_embs)  # (n_queries, n_pages), MaxSim, higher = more relevant
print(scores.argmax(dim=1))                                    # tensor([0, 1, 2, 3]): each question finds its own page
```

Outside a notebook, run the same `pip install` in a shell and the code of cell 2 as a script. `pages` can be any list
of PIL images (one page each, RGB) and `queries` any list of strings. For the 8B model, replace `3b` by `8b`.

The Hugging Face repositories hold the weights in the standard `transformers` layout: language model in bf16 with the
DoRA adapters merged, vision tower, projector and retrieval head in fp32, forward under bf16 autocast (set by
`modeling_colministral3.py`). The first layout (unmerged adapters + `base/`, loaded by `colministral3.py`) remains
available at revisions `415daa86` (3B) and `d0752676` (8B).

## Contents

| Path | Purpose |
|---|---|
| `colpali_engine/models/ministral/colministral3/modeling_ministral3.py` | `ColMinistral`: Ministral 3 backbone + 320-d retrieval head |
| `colpali_engine/models/ministral/colministral3/processing_ministral3.py` | `ColMinistral3Processor`: page images and queries to model inputs |
| `colpali_engine/loss/cached_contrastive_ministral.py` | MaxSim scoring (`_compute_scores`) |
| `colpali_engine/utils/` | Helpers used by the processor; `vidore_eval.py`: ViDoRe evaluation during training |
| `training/train_colministral3.py` | Training script of the released models |
| `training/configs/` | Domain weights and evaluation subsets used for training |
| `colpali_engine/data/`, `collators/`, `trainer/`, `loss/cached_siglip_ministral.py` | Data loading, batching, hard-negative mining, trainer and SigLIP loss used by the training script |

## Training

The training code (SigLIP loss on MaxSim scores, DoRA adapters, hard negatives mined during training) is in
`training/`: the script `training/train_colministral3.py` and its configuration files in `training/configs/`.

```bash
git clone https://github.com/omundu-ai/colministral3-v1.git && cd colministral3-v1
pip install -e ".[train]"
```

## Credits

Derived from [ColPali](https://github.com/illuin-tech/colpali) (MIT license, Illuin Technology, see
`LICENSE-colpali`).
