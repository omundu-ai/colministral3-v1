#!/usr/bin/env python
# coding: utf-8
from typing import ClassVar, Optional
import torch
from torch import nn
from transformers import Mistral3ForConditionalGeneration, Mistral3Config


class SigLIPLogitHead(nn.Module):
    """
    Learnable affine map from MaxSim scores to SigLIP logits:
        logit = exp(log_scale) * score + bias

    Only used by the training loss. Retrieval ranking is invariant to it.
    Values are set by a calibration pass before training (see the training script).
    """

    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        return scores * self.log_scale.exp() + self.bias


class ColMinistral(Mistral3ForConditionalGeneration):
    """
    ColMinistral implementation inspired by ColPali.
    
    Inherits from Mistral3ForConditionalGeneration (not Mistral3Model)
    so the full pipeline runs: vision_tower → multi_modal_projector → language_model.
    
    The forward() extracts last_hidden_state from the language model after
    visual tokens have been injected by the projector.
    """

    main_input_name: ClassVar[str] = "input_ids"

    def __init__(
        self,
        config: Mistral3Config,
        mask_non_image_embeddings: bool = False,
    ):
        super().__init__(config=config)
        self.dim = 320
        # hidden_size lives in text_config
        hidden_size = config.text_config.hidden_size  # 3072
        self.custom_text_proj = nn.Linear(hidden_size, self.dim)
        self.siglip_logit = SigLIPLogitHead()
        self.padding_side = "left"
        self.mask_non_image_embeddings = mask_non_image_embeddings
        self.post_init()

    def _init_weights(self, module):
        # Missing from the base checkpoint: give it a defined value (the calibration overwrites it)
        if isinstance(module, SigLIPLogitHead):
            nn.init.zeros_(module.log_scale)
            nn.init.zeros_(module.bias)
            return
        super()._init_weights(module)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return super().from_pretrained(*args, **kwargs)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        # Remove keys that conflict with the VLM forward signature
        kwargs.pop("return_dict", None)
        kwargs.pop("output_hidden_states", None)
        kwargs.pop("use_cache", None)

        # Call the backbone (vision_tower → multi_modal_projector → language_model) directly:
        # skips the LM head (131k-vocab logits) and the per-layer hidden states.
        # last_hidden_state == hidden_states[-1] of the full model (checked under transformers 5.5.1).
        outputs = self.model(*args, **kwargs, use_cache=False, return_dict=True)
        last_hidden_states = outputs.last_hidden_state
        # (batch_size, sequence_length, hidden_size=3072)

        proj = self.custom_text_proj(last_hidden_states)
        # (batch_size, sequence_length, dim=320)

        # L2 normalization
        proj = proj / proj.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        # Zero out padding tokens
        attention_mask = kwargs["attention_mask"]
        proj = proj * attention_mask.unsqueeze(-1)

        # Optional: keep only image token embeddings at inference
        if "pixel_values" in kwargs and self.mask_non_image_embeddings:
            image_token_id = self.config.image_token_index
            image_mask = (kwargs["input_ids"] == image_token_id).unsqueeze(-1)
            proj = proj * image_mask

        return proj

    @property
    def patch_size(self) -> int:
        return self.config.vision_config.patch_size

    @property
    def spatial_merge_size(self) -> int:
        return self.config.spatial_merge_size
