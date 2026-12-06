from __future__ import annotations

import math
from typing import Any

import torch
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.rope import apply_rotary_pos_emb_absolute

from pear.models.qwen3_5.sft.context_parallel import Exchange
from pear.models.qwen4.sft.config import Qwen4TransformerConfig
from pear.models.qwen4.sft.gated_residual import BranchNorm
from pear.models.qwen4.sft.packed_sequences import PackedSequences
from pear.models.qwen4.sft.tensor_parallel import TokenShards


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

    def chooses(self, token_n: int) -> bool:
        """Whether a sequence of ``token_n`` tokens has more complete blocks than a query attends to."""
        return token_n // self.block_tokens > self.budget_blocks

    def forward(self, queries_and_keys: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
        """Returns which tokens [tokens, tokens] each token of a sequence attends to, for the sequence's
        ``queries_and_keys`` [tokens, 1, (heads + 1) * head dim]: ``index_qk_proj`` of the layer's input."""
        token_n = queries_and_keys.shape[0]
        block_n = token_n // self.block_tokens
        queries, keys = queries_and_keys.split([self.head_n * self.head_dim, self.head_dim], dim=-1)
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
    """Megatron-LM's gated grouped-query self attention of Qwen, attending to what a BlockIndexer chooses. On
    several tensor parallel ranks its heads are split as Megatron-LM splits them; the indexer is every rank's
    whole, and chooses the same on each. The ranks of a context parallel group exchange their slices of every head
    for the whole pack of a share of the heads, attend, and exchange back, as PEAR's context parallelism does."""

    def __init__(self, config: Qwen4TransformerConfig, shards: TokenShards, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, *args, **kwargs)
        self.shards = shards
        self.indexer = BlockIndexer(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: torch.Tensor,
        sequences: PackedSequences | None = None,
        **kwargs: Any,
    ) -> tuple:
        """Returns the layer's output for ``hidden_states`` [own tokens, 1, hidden], this rank's tokens, and its
        bias (None). All the ranks' tokens are one sequence, or the ``sequences`` of a pack: each attends to itself
        alone, and its padding to nothing. ``rotary_pos_emb`` is every rank's tokens'."""
        # of the slice's tokens, for this rank's heads
        query, key, value, gate = self.get_query_key_value_tensors(hidden_states, None, output_gate=True)
        slice_first, slice_end = self.shards.sliced(len(rotary_pos_emb))
        query = apply_rotary_pos_emb_absolute(query, rotary_pos_emb[slice_first:slice_end], config=self.config)
        key = apply_rotary_pos_emb_absolute(key, rotary_pos_emb[slice_first:slice_end], config=self.config)
        # of every token, for this rank's share of those heads
        head_n = query.shape[2]
        query, key, value = self.every_slice_of_a_share_of_the_heads(query, key, value)
        spans = [(0, len(query))] if sequences is None else sequences.spans()
        queries_and_keys = None
        if any(self.indexer.chooses(end - start) for start, end in spans):
            queries_and_keys = self.shards.whole(self.indexer.index_qk_proj(hidden_states))

        def attended(start: int, end: int) -> torch.Tensor | None:
            """What the tokens of a sequence attend to, None where that is every token up to itself."""
            if not self.indexer.chooses(end - start):
                return None

            return self.indexer(queries_and_keys[start:end], rotary_pos_emb[start:end])

        if sequences is None:
            output = self.attention(query, key, value, attended(0, len(query)))
        else:
            # the pack's tokens in order: every sequence's attention, zeros for the padding between and after them
            pieces, done = [], 0
            for start, end in spans:
                pieces += [
                    query.new_zeros(start - done, 1, query.shape[2] * query.shape[3]),
                    self.attention(query[start:end], key[start:end], value[start:end], attended(start, end)),
                ]
                done = end
            pieces.append(query.new_zeros(len(query) - done, 1, query.shape[2] * query.shape[3]))
            output = torch.cat(pieces)

        if self.shards.slice_n > 1:
            # [tokens, 1, own heads * channels] back to [slice tokens, 1, heads * channels]
            output = output.unflatten(-1, (head_n // self.shards.slice_n, -1))
            output = Exchange.apply(output, 0, 2, self.shards.slice_group).flatten(-2)

        return self.linear_proj(self._apply_output_gate(output, gate))

    def every_slice_of_a_share_of_the_heads(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> tuple:
        """The queries, keys and values [tokens, 1, heads / slices, channels] of every token for this rank's share
        of the heads, for those [slice tokens, 1, heads, channels] of its slice for the heads it came with. A key
        and value head that fewer ranks than the context parallel group share goes to each of them."""
        slice_n = self.shards.slice_n
        if slice_n == 1:
            return query, key, value
        if query.shape[2] % slice_n:
            raise ValueError(f"{query.shape[2]} query heads cannot be shared out to {slice_n} context parallel ranks")
        if key.shape[2] % slice_n:
            if slice_n % key.shape[2]:
                raise ValueError(
                    f"{key.shape[2]} key heads cannot be shared out to {slice_n} context parallel ranks: one must be "
                    "a multiple of the other"
                )
            copies = slice_n // key.shape[2]
            key, value = key.repeat_interleave(copies, dim=2), value.repeat_interleave(copies, dim=2)
        # one exchange: each rank's part holds its query heads, then its key heads, then its value heads
        parts = zip(query.chunk(slice_n, dim=2), key.chunk(slice_n, dim=2), value.chunk(slice_n, dim=2))
        exchanged = torch.cat([tensor for part in parts for tensor in part], dim=2)
        exchanged = Exchange.apply(exchanged, 2, 0, self.shards.slice_group)
        own_keys = key.shape[2] // slice_n

        return exchanged.split([query.shape[2] // slice_n, own_keys, own_keys], dim=2)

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
