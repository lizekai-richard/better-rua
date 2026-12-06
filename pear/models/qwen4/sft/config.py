from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_config import Qwen3VLTransformerConfig


@dataclass
class Qwen4TransformerConfig(Qwen3VLTransformerConfig):
    """The config of Megatron-LM's Qwen vision-language model (the language model's fields, the vocabulary, the
    tokens that stand for an image) with what a Qwen4 language model has beside it: the residual stream of several
    branches its layers read and write through gates, the n-gram embedding of some layers, and the indexer that
    selects the blocks of tokens an attention layer attends to."""

    # the residual stream: its branches, each of the hidden size, and the rank of the gate a layer reads them through
    residual_branch_n: int = 4
    residual_gate_rank: int = 256
    # of each layer, in order: whether it mixes the sequence by attention (else by a gated delta net)
    layer_attends: tuple[bool, ...] = ()
    # the n-gram embedding: the layers that add one (from 0), the tokens of its longest n-gram, the table heads per
    # n-gram length, the rows of its table and the width its heads' rows make together, its convolution's width
    ngram_layers: tuple[int, ...] = ()
    ngram_size: int = 3
    ngram_heads_per_size: int = 8
    ngram_rows: int = 0
    ngram_dim: int = 0
    ngram_conv_kernel: int = 4
    # the token an n-gram never reaches across, and that stands in for what comes before a sequence
    end_of_text_id: int = 0
    # the attention indexer: its query heads and their width, the tokens of a block, the tokens a query attends to
    indexer_head_n: int = 4
    indexer_head_dim: int = 128
    indexer_block_tokens: int = 4
    indexer_budget_tokens: int = 2048

    DELTA_NET_LAYER = "linear_attention"  # a checkpoint's name of a gated delta net layer

    @classmethod
    def from_hugging_face(cls, model_config: Any, ngram_rows: int, **overrides: Any) -> Qwen4TransformerConfig:
        """The config of a Hugging Face Qwen4 model config (an object with the config's fields, ``text_config``
        one of them); ``ngram_rows`` are the rows of the checkpoint's n-gram table, and the overrides are fields
        such as the run's parallelism."""
        text_config = model_config.text_config
        rope = text_config.rope_parameters
        end_of_text = text_config.eos_token_id
        fields = dict(
            num_layers=text_config.num_hidden_layers,
            hidden_size=text_config.hidden_size,
            num_attention_heads=text_config.num_attention_heads,
            num_query_groups=text_config.num_key_value_heads,
            kv_channels=text_config.head_dim,
            ffn_hidden_size=text_config.moe_intermediate_size,
            layernorm_epsilon=text_config.rms_norm_eps,
            activation_func=torch.nn.functional.silu,
            attention_dropout=0.0,
            vocab_size=text_config.vocab_size,
            language_max_sequence_length=text_config.max_position_embeddings,
            image_token_id=model_config.image_token_id,
            video_token_id=model_config.video_token_id,
            vision_start_token_id=model_config.vision_start_token_id,
            rotary_base=rope["rope_theta"],
            rotary_percent=rope["partial_rotary_factor"],
            mrope_section=list(rope["mrope_section"]),
            bf16=True,
            params_dtype=torch.bfloat16,
            perform_initialization=False,  # the weights are a checkpoint's
            # what every Qwen language model of this line has
            normalization="RMSNorm",
            layernorm_zero_centered_gamma=True,
            gated_linear_unit=True,
            add_bias_linear=False,
            add_qkv_bias=text_config.attention_bias,
            qk_layernorm=True,
            hidden_dropout=0.0,
            attention_output_gate=True,
            # the gated delta net layers
            linear_conv_kernel_dim=text_config.linear_conv_kernel_dim,
            linear_key_head_dim=text_config.linear_key_head_dim,
            linear_value_head_dim=text_config.linear_value_head_dim,
            linear_num_key_heads=text_config.linear_num_key_heads,
            linear_num_value_heads=text_config.linear_num_value_heads,
            # the mixture of experts: a softmax over the experts a token is routed to, and one gated shared expert
            num_moe_experts=text_config.num_experts,
            moe_router_topk=text_config.num_experts_per_tok,
            moe_ffn_hidden_size=text_config.moe_intermediate_size,
            moe_shared_expert_intermediate_size=text_config.shared_expert_intermediate_size,
            moe_shared_expert_gate=True,
            moe_router_pre_softmax=False,
            # a router's scores in float32 whatever the model's precision (transformers computes them in the model's)
            moe_router_dtype="fp32",
            # no load-balancing loss on the routers, as transformers trains them; a checkpoint's own coefficient is
            # text_config.router_aux_loss_coef, for an override with a balancing type such as global_aux_loss
            moe_router_load_balancing_type="none",
            moe_aux_loss_coeff=0.0,
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=True,
            residual_branch_n=text_config.hc_count,
            residual_gate_rank=text_config.hc_lowrank,
            # a checkpoint names its attention layers full_attention or indexed_attention
            layer_attends=tuple(layer_type != cls.DELTA_NET_LAYER for layer_type in text_config.layer_types),
            ngram_layers=tuple(layer - 1 for layer in text_config.ple_layer_ids),
            ngram_size=text_config.ngram_size,
            ngram_heads_per_size=text_config.heads_per_ngram,
            ngram_rows=ngram_rows,
            ngram_dim=text_config.ple_embed_dim,
            ngram_conv_kernel=text_config.ple_conv_kernel_size,
            end_of_text_id=end_of_text[0] if isinstance(end_of_text, list) else end_of_text,
            indexer_head_n=text_config.indexer_n_heads,
            indexer_head_dim=text_config.indexer_head_dim,
            indexer_block_tokens=text_config.indexer_compress_ratio,
            indexer_budget_tokens=text_config.indexer_budget,
        )
        fields.update(overrides)

        return cls(**fields)
