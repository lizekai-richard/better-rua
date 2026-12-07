from __future__ import annotations

from typing import Any

import torch
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TENorm, TERowParallelLinear
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
from megatron.core.ssm.gated_delta_net.common import GatedDeltaNetSubmodules
from megatron.core.transformer.attention import SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.utils import sharded_state_dict_default
from torch.utils.checkpoint import checkpoint

from pear.models.qwen4.sft.config import Qwen4TransformerConfig
from pear.models.qwen4.sft.gated_delta_net import SigmoidGatedDeltaNet
from pear.models.qwen4.sft.gated_residual import GatedResidual
from pear.models.qwen4.sft.ngram_embedding import NgramEmbedding
from pear.models.qwen4.sft.packed_sequences import PackedSequences
from pear.models.qwen4.sft.sparse_attention import SparseSelfAttention
from pear.models.qwen4.sft.tensor_parallel import TokenShards


class Qwen4Layer(MegatronModule):
    """One layer of a Qwen4 language model on its residual stream: the n-gram embedding where the layer has one,
    then a mixer of the sequence (a gated delta net or sparse attention) and a mixture of experts, each reading the
    stream and writing to it through a gated residual. On several tensor parallel ranks the mixer and the experts
    are split as Megatron-LM splits them, and the stream a rank holds is that of its own tokens (TokenShards)."""

    def __init__(self, config: Qwen4TransformerConfig, layer_index: int, pg_collection: Any) -> None:
        super().__init__(config)
        self.tp_group = pg_collection.tp  # the ranks a Megatron-LM checkpoint has the layer's state shared among
        self.layer_number = layer_index + 1  # Megatron-LM's layers count from 1
        shards = TokenShards(config, pg_collection)
        gate = (config.hidden_size, config.residual_branch_n, config.residual_gate_rank, config.layernorm_epsilon)
        self.ngram = NgramEmbedding(config, shards) if layer_index in config.ngram_layers else None

        self.mixer_gate = GatedResidual(*gate)
        shards.replicated(self.mixer_gate)
        self.attends = config.layer_attends[layer_index]
        if self.attends:
            qk_norm = TESpecProvider().layer_norm(for_qk=True)
            self.mixer = SparseSelfAttention(
                config,
                shards,
                SelfAttentionSubmodules(
                    linear_qkv=TEColumnParallelLinear,
                    core_attention=IdentityOp,  # the attention itself is the layer's own
                    linear_proj=TERowParallelLinear,
                    q_layernorm=qk_norm,
                    k_layernorm=qk_norm,
                ),
                layer_number=self.layer_number,
                attn_mask_type=AttnMaskType.causal,
                pg_collection=pg_collection,
            )
        else:
            self.mixer = SigmoidGatedDeltaNet(
                config,
                submodules=GatedDeltaNetSubmodules(
                    in_proj=TEColumnParallelLinear, out_norm=TENorm, out_proj=TERowParallelLinear
                ),
                layer_number=self.layer_number,
                pg_collection=pg_collection,
            )

        self.mlp_gate = GatedResidual(*gate)
        shards.replicated(self.mlp_gate)
        experts = get_moe_module_spec(
            use_te=True, num_experts=config.num_moe_experts, moe_grouped_gemm=config.moe_grouped_gemm
        )
        arguments = dict(config=config, layer_number=self.layer_number, pg_collection=pg_collection)
        self.mlp = build_module(experts, **arguments) if isinstance(experts, ModuleSpec) else experts(**arguments)

    def forward(
        self,
        stream: torch.Tensor,
        rotary_pos_emb: torch.Tensor,
        input_ids: torch.Tensor,
        sequences: PackedSequences | None = None,
    ) -> torch.Tensor:
        """Returns the stream [own tokens, 1, branches * hidden] after the layer, of this rank's tokens;
        ``input_ids`` is [1, tokens], every rank's: one sequence or the ``sequences`` of a pack."""
        if self.ngram is not None:
            stream = stream + self.ngram(stream, input_ids, sequences)

        mixer_input, write_gates = self.mixer_gate(stream)
        if self.attends:
            mixed, _ = self.mixer(mixer_input, rotary_pos_emb, sequences)
        else:
            # Megatron-LM's gated delta net starts its convolution and its state anew at every sequence of a pack
            mixed, _ = self.mixer(mixer_input, None, packed_seq_params=None if sequences is None else sequences.params)
        stream = GatedResidual.written(stream, mixed, write_gates)

        mlp_input, write_gates = self.mlp_gate(stream)
        output, _ = self.mlp(mlp_input)

        return GatedResidual.written(stream, output, write_gates)


class Qwen4Stack(MegatronModule):
    """The layers of a Qwen4 language model: the token embeddings repeated into the branches of the residual stream,
    the layers, and a last gated read of the stream back to the hidden size. With the config's
    ``recompute_granularity`` "full", training keeps the stream between the layers alone and computes a layer's
    activations again for its gradients (a layer at a time, whatever the config's other recompute fields say)."""

    def __init__(self, config: Qwen4TransformerConfig, pg_collection: Any) -> None:
        super().__init__(config)
        self.tp_group = pg_collection.tp
        self.branch_n = config.residual_branch_n
        self.layers = torch.nn.ModuleList(
            Qwen4Layer(config, index, pg_collection) for index in range(config.num_layers)
        )
        self.readout = GatedResidual(
            config.hidden_size, config.residual_branch_n, config.residual_gate_rank, config.layernorm_epsilon, False
        )
        TokenShards(config, pg_collection).replicated(self.readout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: torch.Tensor,
        input_ids: torch.Tensor,
        sequences: PackedSequences | None = None,
    ) -> torch.Tensor:
        """Returns the hidden states [own tokens, 1, hidden] the output layer reads, for the token embeddings
        ``hidden_states`` [own tokens, 1, hidden] of this rank's tokens; ``input_ids`` [1, tokens] are every rank's,
        one sequence or the ``sequences`` of a pack."""
        stream = hidden_states.repeat(1, 1, self.branch_n)
        recomputed = self.training and torch.is_grad_enabled() and self.config.recompute_granularity == "full"
        for layer in self.layers:
            if recomputed:
                stream = checkpoint(layer, stream, rotary_pos_emb, input_ids, sequences, use_reentrant=False)
            else:
                stream = layer(stream, rotary_pos_emb, input_ids, sequences)

        return self.readout(stream)[0]

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None) -> dict:
        """The stack's state for a Megatron-LM checkpoint, which any number of tensor parallel ranks reads its
        parts from: each layer's as the layer's modules split it over the ranks. Megatron-LM would take the list
        of layers, no module of its own, for state that every rank holds whole."""
        state = sharded_state_dict_default(
            self.readout, f"{prefix}readout.", sharded_offsets, metadata, tp_group=self.tp_group
        )
        for index, layer in enumerate(self.layers):
            state.update(layer.sharded_state_dict(f"{prefix}layers.{index}.", sharded_offsets, metadata))

        return state
