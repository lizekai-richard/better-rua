from __future__ import annotations

from typing import Any

import torch
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel

from pear.models.qwen4.sft.config import Qwen4TransformerConfig
from pear.models.qwen4.sft.language_model import Qwen4LanguageModel


class Qwen4Model(Qwen3VLModel):
    """A Qwen4 vision-language model: Megatron-LM's Qwen vision encoder, and its placing of the images' embeddings
    and positions among the tokens', before the Qwen4 language model. ``forward`` is Megatron-LM's: ``input_ids``
    [1, tokens], the images' ``pixel_values`` and ``image_grid_thw`` as the Qwen image processor returns them, and
    ``labels`` [1, tokens] for the loss of every token."""

    language_model_class = Qwen4LanguageModel

    def __init__(self, config: Qwen4TransformerConfig, vision_config: Any, pg_collection: Any) -> None:
        """``vision_config`` is the Hugging Face model config's ``vision_config`` (an object with its fields)."""
        super().__init__(
            language_transformer_config=config,
            language_transformer_layer_spec=None,  # the Qwen4 language model's layers are its own
            vision_transformer_config=vision_config,
            pg_collection=pg_collection,
        )
        # Megatron-LM builds the vision encoder in float32 whatever the config's precision
        self.vision_model.to(dtype=config.params_dtype)
        # a checkpoint's merger was trained with the exact GELU; Megatron-LM gives it the tanh approximation of
        # the encoder's blocks, which moves an image's embeddings by 1.5e-4
        self.vision_model.merger.activation_func = torch.nn.functional.gelu
