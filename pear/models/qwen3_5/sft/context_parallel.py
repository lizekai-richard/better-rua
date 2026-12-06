"""Context parallelism of a Qwen3.5 model in pear.sft, as PEAR's trainer splits a sequence: every rank of a
context-parallel group holds an equal slice of the pack, in rank order, at every layer. A gated delta net layer runs
on its slice and takes what comes before it from the earlier ranks (the convolution's last tokens, the recurrent
state); an attention layer exchanges its slice of every head for the whole pack of its share of the heads, attends,
and exchanges back. Megatron-LM's tensor parallelism stays as it is: a rank's heads are its tensor-parallel share.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from megatron.bridge.models.qwen_vl.modeling_qwen35.hybrid_model import qwen35_vl_hybrid_stack_spec
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.ssm.gated_delta_net.common import build_cp_context, causal_conv1d
from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.utils import get_pg_size


class Exchange(torch.autograd.Function):
    """Every rank of a group splits a tensor into one part per rank along a dimension, sends each rank its part, and
    joins the parts it receives, in rank order, along another dimension. With the same shape on every rank, the
    gradient goes back by the reverse exchange."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, split_dim: int, join_dim: int, group: Any) -> torch.Tensor:
        ctx.split_dim, ctx.join_dim, ctx.group = split_dim, join_dim, group

        return Exchange.between_ranks(tensor, split_dim, join_dim, group)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple:
        return Exchange.between_ranks(gradient, ctx.join_dim, ctx.split_dim, ctx.group), None, None, None

    @staticmethod
    def between_ranks(tensor: torch.Tensor, split_dim: int, join_dim: int, group: Any) -> torch.Tensor:
        sent = [part.contiguous() for part in tensor.chunk(group.size(), dim=split_dim)]
        received = [torch.empty_like(part) for part in sent]
        torch.distributed.all_to_all(received, sent, group=group)

        return torch.cat(received, dim=join_dim)


class Qwen3_5SliceGatedDeltaNet(GatedDeltaNet):
    """Megatron-LM's gated delta net on a context-parallel rank's slice of a pack. The convolution reads the last
    tokens of the slice before, and the recurrence starts from the state the earlier ranks leave a conversation in:
    flash-linear-attention's context parallelism, which sends both forward and their gradients back."""

    # the context of the forward that is running, for the convolution: None outside one
    slice_context: Any = None

    def forward_pre_attn_and_core_attn(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        inference_context: Any = None,
        packed_seq_params: PackedSeqParams | None = None,
        sequence_len_offset: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        group = self.pg_collection.cp
        if get_pg_size(group) == 1:
            return super().forward_pre_attn_and_core_attn(
                hidden_states, attention_mask, inference_context, packed_seq_params, sequence_len_offset, **kwargs
            )
        if packed_seq_params is None or packed_seq_params.qkv_format != "thd":
            raise NotImplementedError("a context-parallel rank's slice is a slice of a pack: packed sequences")
        if self.gdn_backend != "fla":
            raise NotImplementedError("the state between slices is flash-linear-attention's: gdn_kernel_backend fla")

        # the hidden states are this rank's slice, and under sequence parallelism this tensor-parallel rank's share
        slice_tokens, batch, _ = hidden_states.shape
        slice_tokens *= self.sp_size
        # the conversations' ends in the whole pack, their padding included: the tokens the layers run on
        pack_ends = packed_seq_params.cu_seqlens_q_padded
        if pack_ends is None:
            pack_ends = packed_seq_params.cu_seqlens_q
        if int(pack_ends[-1]) != slice_tokens * group.size():
            raise ValueError(
                f"a slice of {slice_tokens} tokens on {group.size()} ranks is not a pack of {int(pack_ends[-1])}"
            )
        # this rank's conversations, and for the one its slice starts in the ranks that hold what comes before
        context = build_cp_context(cu_seqlens=pack_ends, group=group, conv1d_kernel_size=self.conv_kernel_dim)

        projected, _ = self.in_proj(hidden_states)
        self.slice_context = context
        try:
            query, key, value, gate, beta, g = self.pre_gated_delta_rule(
                projected, batch, slice_tokens, 1, None, context.cu_seqlens
            )
        finally:
            self.slice_context = None
        core_output, _ = self.gated_delta_rule(
            q=query,
            k=key,
            v=value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            cp_context=context,
        )

        # every head stays on this rank: the norm's output is the slice's own
        return self._gated_norm_and_a2a(core_output, gate, None, batch, slice_tokens, 1, None, packed_seq_params)

    def pre_gated_delta_rule(self, qkvzba, batch, seq_len, cp_size, cp_group, cu_seqlens_q=None):
        """The layer's own preparation of the recurrence's inputs, the convolution with the slice before's tokens."""
        context = self.slice_context
        if context is None:
            return super().pre_gated_delta_rule(qkvzba, batch, seq_len, cp_size, cp_group, cu_seqlens_q)

        qkv, gate, beta, alpha = self._split_projection(qkvzba.transpose(0, 1), batch, seq_len, 1)
        if self.activation not in ("silu", "swish"):
            raise ValueError(f"the convolution between slices is flash-linear-attention's: SiLU, not {self.activation}")
        qkv, _ = causal_conv1d(
            x=qkv.contiguous(),
            weight=self.conv1d.weight.squeeze(1),
            bias=self.conv1d.bias if self.conv_bias else None,
            activation=self.activation,
            initial_state=None,
            output_final_state=False,
            cp_context=context,
        )
        inputs = self._prepare_input_for_gated_delta_rule(
            qkv, gate, self.A_log, self.dt_bias, batch, qkv.shape[1], beta, alpha, cp_size_headwise=1
        )

        return inputs["q"], inputs["k"], inputs["v"], inputs["gate"], inputs["beta"], inputs["g"]


class Qwen3_5HeadExchangeAttention(TEDotProductAttention):
    """Transformer Engine's attention on the whole pack for a context-parallel rank's share of the heads. The rank
    comes with its slice of every head's queries, keys and values, rotated to their positions already, and exchanges
    them for every slice of its own heads; what attention returns goes back the same way. The heads are the
    tensor-parallel rank's: a key and value head that fewer ranks than the group share goes to each of them."""

    def __init__(self, config: Any, *args: Any, pg_collection: Any = None, **kwargs: Any) -> None:
        self.exchange_group = pg_collection.cp
        ranks = get_pg_size(self.exchange_group)
        tensor_parallel_ranks = config.tensor_model_parallel_size
        self.query_heads = config.num_attention_heads // tensor_parallel_ranks
        self.key_heads = config.num_query_groups // tensor_parallel_ranks
        # how many ranks each of this tensor-parallel rank's key and value heads goes to
        self.key_copies = 1
        if self.key_heads % ranks != 0:
            if ranks % self.key_heads != 0:
                raise ValueError(
                    f"{self.key_heads} key heads cannot be shared out to {ranks} context-parallel ranks: one must be "
                    "a multiple of the other"
                )
            self.key_copies = ranks // self.key_heads
        if self.query_heads % ranks != 0:
            raise ValueError(f"{self.query_heads} query heads cannot be shared out to {ranks} context-parallel ranks")

        # the attention a rank computes is on its share of the heads, with no context parallelism of its own
        own = copy.copy(config)
        own.context_parallel_size = 1
        own.attention_cp_layout = "zigzag"
        own.num_attention_heads = config.num_attention_heads // ranks
        own.num_query_groups = config.num_query_groups * self.key_copies // ranks
        super().__init__(own, *args, pg_collection=pg_collection, **kwargs)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args: Any, **kwargs: Any):
        ranks = get_pg_size(self.exchange_group)
        if ranks == 1:
            return super().forward(query, key, value, *args, **kwargs)
        if query.dim() != 3:
            raise NotImplementedError("a context-parallel rank's slice is a slice of a pack: packed sequences")

        if self.key_copies > 1:
            key = key.repeat_interleave(self.key_copies, dim=1)
            value = value.repeat_interleave(self.key_copies, dim=1)
        # one exchange: each rank's part holds its query heads, then its key heads, then its value heads
        parts = zip(query.chunk(ranks, dim=1), key.chunk(ranks, dim=1), value.chunk(ranks, dim=1))
        packed = torch.cat([tensor for part in parts for tensor in part], dim=1)
        packed = Exchange.apply(packed, 1, 0, self.exchange_group)
        own_query_heads, own_key_heads = query.shape[1] // ranks, key.shape[1] // ranks
        query, key, value = packed.split([own_query_heads, own_key_heads, own_key_heads], dim=1)

        output = super().forward(query.contiguous(), key.contiguous(), value.contiguous(), *args, **kwargs)

        # [pack tokens, own heads, channels] back to [slice tokens, heads, channels]
        return Exchange.apply(output.reshape(output.shape[0], own_query_heads, -1), 0, 1, self.exchange_group)


def stack_spec() -> ModuleSpec:
    """The Qwen3.5 vision-language stack with the layers of this context parallelism."""
    spec = qwen35_vl_hybrid_stack_spec()
    spec.submodules.gdn_layer.submodules.self_attention.module = Qwen3_5SliceGatedDeltaNet
    spec.submodules.attention_layer.submodules.self_attention.submodules.core_attention = Qwen3_5HeadExchangeAttention

    return spec
