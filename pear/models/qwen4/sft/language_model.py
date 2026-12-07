from __future__ import annotations

from typing import Any

import torch
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import Qwen3VLMultimodalRotaryEmbedding
from megatron.core import tensor_parallel
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.tensor_parallel import scatter_to_sequence_parallel_region

from pear.models.qwen4.sft.config import Qwen4TransformerConfig
from pear.models.qwen4.sft.packed_sequences import PackedSequences
from pear.models.qwen4.sft.stack import Qwen4Stack
from pear.models.qwen4.sft.tensor_parallel import TokenShards


class Qwen4LanguageModel(LanguageModule):
    """A Qwen4 language model of Megatron-LM's modules: token embeddings, the Qwen4 stack, the output layer, and the
    loss of every token. It is built and called as Megatron-LM's Qwen vision-language model builds and calls its
    language model. On several tensor parallel ranks (with sequence parallelism: see TokenShards) the embeddings
    and the output layer are split by the vocabulary, and the loss is computed from each rank's share of the logits.
    The ranks of a context parallel group are each called with their slice of a pack, as Megatron-LM's
    vision-language model slices it, and return the losses of their slice."""

    def __init__(
        self,
        config: Qwen4TransformerConfig,
        vocab_size: int,
        max_sequence_length: int,
        pg_collection: Any,
        pre_process: bool = True,
        post_process: bool = True,
        mtp_block_spec: Any = None,
        share_embeddings_and_output_weights: bool = False,
        **megatron_arguments: Any,
    ) -> None:
        """The arguments after ``pg_collection`` are a Megatron-LM language model's: this one is a pipeline's only
        stage, without multi-token prediction layers, its output weights its own; the others (a layer spec, the
        rotary embedding's settings) are the config's here."""
        super().__init__(config=config, pg_collection=pg_collection)
        if not (pre_process and post_process):
            raise NotImplementedError("a Qwen4 language model is one pipeline stage")
        if mtp_block_spec is not None or share_embeddings_and_output_weights:
            raise NotImplementedError("a Qwen4 language model has no multi-token prediction and no tied weights")
        # what Megatron-LM asks any language model: this one is a whole pipeline, with its own output weights
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.pre_process = True
        self.post_process = True
        self.share_embeddings_and_output_weights = False
        self.shards = TokenShards(config, pg_collection)
        self.embedding = LanguageModelEmbedding(
            config=config,
            vocab_size=vocab_size,
            max_sequence_length=max_sequence_length,
            position_embedding_type="none",
            # whole, as Megatron-LM's vision-language model takes them to place its images' among them
            scatter_to_sequence_parallel=False,
            tp_group=pg_collection.tp,
        )
        self.rotary_pos_emb = Qwen3VLMultimodalRotaryEmbedding(
            kv_channels=config.kv_channels,
            rotary_percent=config.rotary_percent,
            rotary_interleaved=config.rotary_interleaved,
            rotary_base=config.rotary_base,
            cp_group=pg_collection.cp,
        )
        self.decoder = Qwen4Stack(config, pg_collection)
        self.output_layer = tensor_parallel.ColumnParallelLinear(
            config.hidden_size,
            vocab_size,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            gather_output=False,
            tp_group=pg_collection.tp,
        )
        # marks the embedding and output weights as an optimizer may treat them
        self.setup_embeddings_and_output_layer()

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        decoder_input: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        packed_seq_params: Any = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
        **megatron_arguments: Any,
    ) -> torch.Tensor:
        """Returns the loss of every token [1, tokens] against ``labels``, or without them the logits
        [1, tokens, vocabulary], the same on every rank of a tensor parallel group. The tokens are those the group
        holds: all of them, or in a context parallel group its slice of a pack. ``input_ids`` is [1, tokens];
        ``position_ids`` is [3, 1, tokens], a token's place in time, height and width, all three its place in the
        sequence for text. ``decoder_input`` is the embeddings [own tokens, 1, hidden] of this rank's tokens where
        they are not the embedding table's: those of an image's tokens in the place of its placeholders'. The
        n-gram embedding reads ``input_ids`` either way. With ``packed_seq_params`` (Megatron-LM's, of the format
        thd, of the whole pack) the tokens are a pack: sequences one after another, each with its padding after it
        and its positions its own, none depending on another. The other arguments are a Megatron-LM language
        model's: the sequences are whole and causal, so there is no mask, and a Qwen4 model has no image features
        for its deeper layers."""
        if attention_mask is not None:
            raise NotImplementedError("a Qwen4 language model's sequences are whole and causal: no mask")
        if deepstack_visual_embeds:
            raise ValueError("a Qwen4 model has no image features for its deeper layers")
        sequences = None
        if packed_seq_params is not None:
            if packed_seq_params.qkv_format != "thd" or input_ids.shape[0] != 1:
                raise NotImplementedError("a pack is one row of sequences one after another: the format thd")
            sequences = PackedSequences.of(packed_seq_params, input_ids.shape[1] * self.shards.slice_n)
        elif self.shards.slice_n > 1:
            raise NotImplementedError("a context parallel rank holds a slice of a pack: packed_seq_params")
        hidden_states = decoder_input
        if hidden_states is None:
            hidden_states = self.embedding(input_ids=input_ids, position_ids=None)
            if self.config.sequence_parallel:
                hidden_states = scatter_to_sequence_parallel_region(hidden_states, group=self.pg_collection.tp)
        # the layers place this rank's tokens among every rank's: their ids for the n-grams that end at this
        # rank's, their positions for what this rank's attend to
        rotary_pos_emb = self.rotary_pos_emb(self.shards.pack(position_ids, 2), self.config.mrope_section)
        hidden_states = self.decoder(hidden_states, rotary_pos_emb, self.shards.pack(input_ids, 1), sequences)
        # each rank's share of the vocabulary is all the loss needs
        logits, _ = self.output_layer(hidden_states, runtime_gather_output=labels is None)
        if labels is None:
            return logits.transpose(0, 1).contiguous()

        return self.compute_language_model_loss(labels, logits)
