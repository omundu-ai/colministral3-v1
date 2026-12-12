from typing import ClassVar, List, Optional, Tuple, Union
import os
import json
import math

import torch
from PIL import Image

from transformers import BatchEncoding, BatchFeature
from transformers.models.pixtral import PixtralProcessor

from colpali_engine.utils.processing_utils import BaseVisualRetrieverProcessor


def pixtral_smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 28 * 28,
    max_pixels: int = 28 * 28 * 1572,
) -> Tuple[int, int]:
    if max(height, width) / max(min(height, width), 1) > 200:
        raise ValueError(f"Aspect ratio too extreme (>200): {height}x{width}")

    h_bar = round(height / factor) * factor
    w_bar = round(width  / factor) * factor
    h_bar = max(h_bar, factor)
    w_bar = max(w_bar, factor)

    if h_bar * w_bar > max_pixels:
        beta  = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width  / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta  = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width  * beta / factor) * factor

    return h_bar, w_bar


class ColMinistral3Processor(BaseVisualRetrieverProcessor):
    """
    ColMinistral3 Processor.

    Utilise apply_chat_template pour le wrapping — aucun token hard-coded.
    Le chat template officiel du modele gere automatiquement :
      - bos_token (<s>)
      - [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
      - [INST]...[/INST]
      - [IMG] + [IMG_BREAK] + [IMG_END]
    """

    # query_prefix et query_augmentation_token restent des ClassVar
    # mais ne contiennent plus de tokens hard-codes structurels.
    # Le collator les utilise pour assembler la string brute,
    # qui est ensuite passee a apply_chat_template via process_texts.
    query_prefix: ClassVar[str] = ""
    query_augmentation_token: ClassVar[str] = "</s>"

    def __init__(
        self,
        processor: PixtralProcessor,
        max_num_visual_tokens: Optional[int] = None,
    ):
        self.processor       = processor
        self.tokenizer       = processor.tokenizer
        self.image_processor = processor.image_processor

        self.tokenizer.padding_side = "left"
        self.max_num_visual_tokens  = max_num_visual_tokens

        raw_patch_size = self.image_processor.patch_size
        if isinstance(raw_patch_size, dict):
            self._patch_size = raw_patch_size.get("height", raw_patch_size.get("width", 14))
        else:
            self._patch_size = int(raw_patch_size)

        self.virtual_patch_size = self._patch_size * self.processor.spatial_merge_size  # 28

        if max_num_visual_tokens is not None:
            self._configure_token_budget(max_num_visual_tokens)

        img_token_id = self.tokenizer.convert_tokens_to_ids("[IMG]")
        self.image_token_id = (
            img_token_id
            if img_token_id != self.tokenizer.unk_token_id
            else 10
        )

    def _configure_token_budget(self, max_num_visual_tokens: int) -> None:
        factor       = self.virtual_patch_size
        max_pixels   = max_num_visual_tokens * (factor ** 2)
        longest_edge = math.floor(math.sqrt(max_pixels) / factor) * factor

        self.image_processor.size["longest_edge"] = longest_edge
        self._max_pixels   = max_pixels
        self._min_pixels   = factor * factor
        self._longest_edge = longest_edge

        print(f"[configure] patch_size={self._patch_size}, spatial_merge_size={self.processor.spatial_merge_size}, effective_patch={factor}px")
        print(f"[configure] max_num_visual_tokens={max_num_visual_tokens}")
        print(f"[configure] max_pixels={max_pixels}  ({max_num_visual_tokens} x {factor}^2)")
        print(f"[configure] longest_edge={longest_edge}px")
        print(f"[configure] square image gives exactly {(longest_edge // factor) ** 2} tokens")

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        max_num_visual_tokens: Optional[int] = None,
        **kwargs,
    ):
        processor = PixtralProcessor.from_pretrained(model_name, **kwargs)

        config_path = os.path.join(model_name, "colministral3_processor_config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    config = json.load(f)
                if max_num_visual_tokens is None:
                    max_num_visual_tokens = config.get("max_num_visual_tokens")
                print(f"Custom config loaded from {config_path}")
            except Exception as e:
                print(f"Could not load custom config: {e}")

        instance = cls(processor, max_num_visual_tokens=max_num_visual_tokens)
        print(
            f"Processor ready: patch_size={instance._patch_size}px, "
            f"effective_patch={instance.virtual_patch_size}px, "
            f"spatial_merge_size={instance.processor.spatial_merge_size}, "
            f"max_visual_tokens={max_num_visual_tokens}"
        )
        return instance

    def save_pretrained(self, save_directory: str, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        self.processor.save_pretrained(save_directory, **kwargs)

        config = {
            "max_num_visual_tokens":    self.max_num_visual_tokens,
            "image_token_id":           self.image_token_id,
            "virtual_patch_size":       self.virtual_patch_size,
            "query_prefix":             self.query_prefix,
            "query_augmentation_token": self.query_augmentation_token,
        }
        config_path = os.path.join(save_directory, "colministral3_processor_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        print(f"ColMinistral3Processor saved to {save_directory}")

    def __call__(self, *args, **kwargs):
        return self.processor(*args, **kwargs)

    def process_images(self, images):
        images = [img.convert("RGB") for img in images]

        messages_batch = [
            [
                {
                    "role": "system",
                    "content": "",          # system vide = supprime le default
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Describe the image."},
                    ],
                },
            ]
            for _ in images
        ]

        prompts = [
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            for messages in messages_batch
        ]

        batch = self.processor(
            text=prompts,
            images=images,
            padding="longest",
            return_tensors="pt",
        )

        if "pixel_attention_mask" not in batch and "image_sizes" in batch:
            effective_patch = self.virtual_patch_size
            masks = []
            for img_size in batch["image_sizes"]:
                H, W = img_size.tolist()
                masks.append(
                    torch.ones(
                        (H // effective_patch, W // effective_patch),
                        dtype=torch.int64
                    )
                )
            if len(masks) > 1:
                max_h = max(m.shape[0] for m in masks)
                max_w = max(m.shape[1] for m in masks)
                padded = []
                for mask in masks:
                    h, w = mask.shape
                    p = torch.zeros((max_h, max_w), dtype=torch.int64)
                    p[:h, :w] = mask
                    padded.append(p)
                batch["pixel_attention_mask"] = torch.stack(padded)
            else:
                batch["pixel_attention_mask"] = masks[0].unsqueeze(0)

        return batch

    def process_texts(self, texts, max_length=None):
        messages_batch = [
            [
                {
                    "role": "system",
                    "content": "",          # system vide = supprime le default
                },
                {
                    "role": "user",
                    "content": text,
                },
            ]
            for text in texts
        ]

        prompts = [
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            for messages in messages_batch
        ]

        return self.processor(
            text=prompts,
            padding="longest",
            return_tensors="pt",
            max_length=max_length or 256,
            truncation=True,
        )

    def score(
        self,
        qs: List[torch.Tensor],
        ps: List[torch.Tensor],
        device: Optional[Union[str, torch.device]] = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.score_multi_vector(qs, ps, device=device, **kwargs)

    def get_n_patches(
        self,
        image_size: Tuple[int, int],
        spatial_merge_size: Optional[int] = None,
        *args,
        **kwargs,
    ) -> Tuple[int, int]:
        if spatial_merge_size is None:
            spatial_merge_size = self.processor.spatial_merge_size

        patch_size = self._patch_size
        factor     = patch_size * spatial_merge_size

        max_pixels = getattr(self, "_max_pixels",
                             self.max_num_visual_tokens * (factor ** 2)
                             if self.max_num_visual_tokens
                             else factor * factor * 1572)
        min_pixels = getattr(self, "_min_pixels", factor * factor)

        width, height = image_size

        new_h, new_w = pixtral_smart_resize(
            height=height,
            width=width,
            factor=factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

        n_patches_w = new_w // patch_size // spatial_merge_size
        n_patches_h = new_h // patch_size // spatial_merge_size

        return n_patches_w, n_patches_h

    def get_image_mask(self, batch: BatchFeature) -> torch.Tensor:
        return batch["input_ids"] == self.image_token_id
