from __future__ import annotations

import math
from typing import Any

import torch
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import apply_rotary_pos_emb_absolute

from pear.models.qwen4.sft.config import Qwen4TransformerConfig
from pear.models.qwen4.sft.gated_residual import BranchNorm
from pear.models.qwen4.sft.packed_sequences import PackedSequences


class BlockIndexer(torch.nn.Module):
    """Chooses what each token of a sequence attends to. The keys of every ``block_tokens`` consecutive tokens are
    averaged into one block key; a query scores the blocks that are complete before it, and attends to the tokens
    of its ``budget_tokens // block_tokens`` best blocks and to those of the block it is in. A sequence with no more
    complete blocks than that attends causally to everything."""

    def __init__(self, config: Qwen4TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.head_n = config.indexer_head_n
        self.head_dim = config.indexer_head_dim
        self.block_tokens = config.indexer_block_tokens
        self.budget_blocks = config.indexer_budget_tokens // config.indexer_block_tokens
        # the queries of every head and, after them, one key
        self.index_qk_proj = torch.nn.Linear(config.hidden_size, (self.head_n + 1) * self.head_dim, bias=False)
        self.q_layernorm = BranchNorm(self.head_dim, self.head_dim, config.layernorm_epsilon)
        self.k_layernorm = BranchNorm(self.head_dim, self.head_dim, config.layernorm_epsilon)

    def forward(self, hidden_states: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor | None:
        """Returns which tokens [tokens, tokens] each token of ``hidden_states`` [tokens, 1, hidden] attends to, or
        None when that is every token up to itself."""
        token_n = hidden_states.shape[0]
        block_n = token_n // self.block_tokens
        if block_n <= self.budget_blocks:
            return None

        queries, keys = self.index_qk_proj(hidden_states).split([self.head_n * self.head_dim, self.head_dim], dim=-1)
        queries = self.q_layernorm(queries.unflatten(-1, (self.head_n, self.head_dim)))
        queries = apply_rotary_pos_emb_absolute(queries, rotary_pos_emb, config=self.config)
        # a block's key is the mean of its tokens' keys, at the position of its first token
        blocked = keys[: block_n * self.block_tokens].float().unflatten(0, (block_n, self.block_tokens)).mean(dim=1)
        block_keys = self.k_layernorm(blocked.to(keys.dtype)).unsqueeze(-2)
        block_keys = apply_rotary_pos_emb_absolute(
            block_keys, rotary_pos_emb[: block_n * self.block_tokens : self.block_tokens], config=self.config
        )
        # [tokens, blocks]: over the heads, what of each query agrees with the block's key
        scores = torch.einsum("thd,bd->thb", queries[:, 0].float(), block_keys[:, 0, 0].float())
        scores = scores.relu().sum(dim=1) / math.sqrt(self.head_dim)

        positions = torch.arange(token_n, device=scores.device)
        complete_blocks = (positions + 1) // self.block_tokens  # of each query: the blocks that ended at or before it
        blocks = torch.arange(block_n, device=scores.device)
        scores = scores.masked_fill(blocks.unsqueeze(0) >= complete_blocks.unsqueeze(1), float("-inf"))
        best_scores, best = scores.topk(self.budget_blocks, dim=-1)

        # the tokens of the chosen blocks; a choice that was no candidate goes to a column that is dropped
        chosen_blocks = torch.zeros(token_n, block_n + 1, dtype=torch.bool, device=scores.device)
        chosen_blocks.scatter_(1, best.masked_fill(best_scores == float("-inf"), block_n), True)
        attended = chosen_blocks[:, :block_n].repeat_interleave(self.block_tokens, dim=1)
        attended = torch.nn.functional.pad(attended, (0, token_n - attended.shape[1]))
        # and the tokens of the query's own, unfinished block
        own_block = (positions.unsqueeze(0) >= (complete_blocks * self.block_tokens).unsqueeze(1)) & (
            positions.unsqueeze(0) <= positions.unsqueeze(1)
        )

        return attended | own_block


class SparseSelfAttention(Qwen3VLSelfAttention):
    """Megatron-LM's gated grouped-query self attention of Qwen, attending to what a BlockIndexer chooses."""

    def __init__(self, config: Qwen4TransformerConfig, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, *args, **kwargs)
        self.indexer = BlockIndexer(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: torch.Tensor,
        sequences: PackedSequences | None = None,
        **kwargs: Any,
    ) -> tuple:
        """Returns the layer's output for ``hidden_states`` [tokens, 1, hidden], and its bias (None). The tokens are
        one sequence, or the ``sequences`` of a pack: each attends to itself alone, and its padding to nothing."""
        query, key, value, gate = self.get_query_key_value_tensors(hidden_states, None, output_gate=True)
        query = apply_rotary_pos_emb_absolute(query, rotary_pos_emb, config=self.config)
        key = apply_rotary_pos_emb_absolute(key, rotary_pos_emb, config=self.config)
        if sequences is None:
            output = self.attention(query, key, value, self.indexer(hidden_states, rotary_pos_emb))
        else:
            # the pack's tokens in order: every sequence's attention, zeros for the padding between and after them
            pieces, done = [], 0
            for start, end in sequences.spans():
                attended = self.indexer(hidden_states[start:end], rotary_pos_emb[start:end])
                pieces += [
                    query.new_zeros(start - done, 1, query.shape[2] * query.shape[3]),
                    self.attention(query[start:end], key[start:end], value[start:end], attended),
                ]
                done = end
            pieces.append(query.new_zeros(len(query) - done, 1, query.shape[2] * query.shape[3]))
            output = torch.cat(pieces)

        return self.linear_proj(self._apply_output_gate(output, gate))

    @staticmethod
    def attention(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attended: torch.Tensor | None
    ) -> torch.Tensor:
        """Returns what the queries [tokens, 1, heads, channels] of one sequence take from its values at the tokens
        each one attends to ``attended`` [tokens, tokens], every token up to itself where that is None:
        [tokens, 1, heads * channels]."""
        # [tokens, 1, heads, channels] as [1, heads, tokens, channels], every key and value head for its query heads
        queries_per_key = query.shape[2] // key.shape[2]
        key = key.repeat_interleave(queries_per_key, dim=2)
        value = value.repeat_interleave(queries_per_key, dim=2)
        output = torch.nn.functional.scaled_dot_product_attention(
            query.permute(1, 2, 0, 3),
            key.permute(1, 2, 0, 3),
            value.permute(1, 2, 0, 3),
            attn_mask=attended,
            is_causal=attended is None,
        )

        return output.permute(2, 0, 1, 3).flatten(-2)
