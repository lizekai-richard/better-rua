"""YaRN for a Qwen3.5 model in pear.sft: sequences longer than the model was trained on, with the rotary embedding
its Hugging Face config gives it under rope_type "yarn". The model keeps its own rotary embedding; its attention
layers turn the angles of that into YaRN's and scale what they rotate. The factor and the positions the model was
trained on are the model config's (yarn_rotary_scaling_factor, yarn_original_max_position_embeddings of its
transformer config), so a checkpoint saved with them is built the same way when a run resumes it.
"""

from __future__ import annotations

from typing import Any

import torch
from megatron.bridge.models.qwen_vl.modeling_qwen35.hybrid_model import qwen35_vl_hybrid_stack_spec
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
from megatron.core.transformer.spec_utils import ModuleSpec

from pear.models.qwen3_5.sft import context_parallel
from pear.sft.yarn import Yarn


class Qwen3_5YarnSelfAttention(Qwen3VLSelfAttention):
    """Qwen's attention with YaRN's rotary embedding. An angle the layer is given is a position times one of the
    model's frequencies, whichever of the position's axes the frequency reads: times YaRN's scale of that frequency
    it is the angle of YaRN's. The reference multiplies the cosines and sines of a query's and of a key's rotation
    by the amplitude; a score is the product of the two, so the keys' rotated channels take its square here and the
    queries, of which there are several heads to a key's one, are left as they are."""

    def __init__(self, *args: Any, yarn: Yarn, rotary_dim: int, rotary_base: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        scales = yarn.frequency_scales(rotary_dim, rotary_base)
        # the angles come as the frequencies' twice over: for the first halves of the pairs, then for the second
        self.angle_scales = scales + scales
        channels = self.hidden_size_per_attention_head
        self.key_scales = [yarn.amplitude**2] * rotary_dim + [1.0] * (channels - rotary_dim)

    def forward(self, *args: Any, rotary_pos_emb: Any = None, **kwargs: Any) -> Any:
        if len(args) > 4:  # the hidden states, the mask, the key and value states, the inference context
            raise TypeError("the layer gives its attention the rotary embedding by name")
        if isinstance(rotary_pos_emb, tuple):
            rotary_pos_emb = tuple(self.yarn_angles(angles) for angles in rotary_pos_emb)
        else:
            rotary_pos_emb = self.yarn_angles(rotary_pos_emb)

        return super().forward(*args, rotary_pos_emb=rotary_pos_emb, **kwargs)

    def yarn_angles(self, angles: torch.Tensor | None) -> torch.Tensor | None:
        if angles is None:
            return None
        return angles * angles.new_tensor(self.angle_scales)

    def get_query_key_value_tensors(self, *args: Any, **kwargs: Any) -> tuple:
        query, key, *others = super().get_query_key_value_tensors(*args, **kwargs)
        # in float32: the amplitude is not one of the model's precision, the scaled keys are rounded to it
        key = (key.float() * key.new_tensor(self.key_scales, dtype=torch.float32)).to(key.dtype)

        return query, key, *others


def stack_spec(model_config: Any) -> ModuleSpec:
    """The Qwen3.5 vision-language stack whose attention has the YaRN of the model config, with this family's
    context-parallel layers when the run is context parallel."""
    transformer = model_config.transformer
    if transformer.yarn_rotary_scaling_factor is None or transformer.yarn_original_max_position_embeddings is None:
        raise ValueError("the model config names no YaRN factor or no positions the model was trained on")
    if transformer.mtp_num_layers:
        raise NotImplementedError("the multi-token-prediction layers' attention has no YaRN: build without them")

    spec = context_parallel.stack_spec() if transformer.context_parallel_size > 1 else qwen35_vl_hybrid_stack_spec()
    attention = spec.submodules.attention_layer.submodules.self_attention
    attention.module = Qwen3_5YarnSelfAttention
    attention.params = {
        **(attention.params or {}),
        "yarn": Yarn(transformer.yarn_rotary_scaling_factor, transformer.yarn_original_max_position_embeddings),
        "rotary_dim": int(transformer.kv_channels * model_config.rotary_percent),
        "rotary_base": model_config.rotary_base,
    }

    return spec
