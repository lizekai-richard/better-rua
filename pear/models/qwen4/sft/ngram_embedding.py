from __future__ import annotations

import math

import torch
from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group, make_sharded_tensors_for_checkpoint

from pear.models.qwen4.sft.config import Qwen4TransformerConfig
from pear.models.qwen4.sft.gated_residual import BranchNorm
from pear.models.qwen4.sft.packed_sequences import PackedSequences
from pear.models.qwen4.sft.tensor_parallel import FeatureSplitEmbedding, TokenShards


class NgramEmbedding(torch.nn.Module):
    """What a layer adds to the residual stream for the n-grams that end at each token. Every n-gram of two tokens up
    to ``ngram_size`` is hashed by several heads into one table; the rows a token's n-grams hit, side by side, are
    projected to a value and to one key per branch of the stream. Each branch takes the value at the gate its
    normalized state and its key agree on, and a dilated causal convolution over the gated values adds their recent
    past. On several tensor parallel ranks the table is split by its features, the other parameters are every
    rank's whole, and a rank computes what is added for its own tokens: with the last tokens of the slice before
    where the ranks of a context parallel group hold a pack in slices."""

    def __init__(self, config: Qwen4TransformerConfig, shards: TokenShards) -> None:
        super().__init__()
        self.shards = shards
        hidden_size, branch_n = config.hidden_size, config.residual_branch_n
        stream_size = hidden_size * branch_n
        self.hidden_size = hidden_size
        self.branch_n = branch_n
        self.ngram_size = config.ngram_size
        self.heads_per_size = config.ngram_heads_per_size
        self.end_of_text_id = config.end_of_text_id
        head_n = (config.ngram_size - 1) * config.ngram_heads_per_size

        # the hash of an n-gram: its tokens times these, combined; then per head its remainder by the head's own
        # number of rows, from the head's first row on. The checkpoint holds all three.
        self.register_buffer("multipliers", torch.ones(config.ngram_size, dtype=torch.long))
        self.register_buffer("head_rows", torch.ones(head_n, dtype=torch.long))
        self.register_buffer("head_first_rows", torch.zeros(head_n, dtype=torch.long))
        self.table = FeatureSplitEmbedding(config.ngram_rows, config.ngram_dim // head_n, config.params_dtype, shards)

        self.key_proj = torch.nn.Linear(config.ngram_dim, stream_size, bias=False)
        self.value_proj = torch.nn.Linear(config.ngram_dim, hidden_size, bias=False)
        self.norm_key = BranchNorm(stream_size, hidden_size, config.layernorm_epsilon)
        self.norm_query = BranchNorm(stream_size, hidden_size, config.layernorm_epsilon)
        self.norm_conv = BranchNorm(stream_size, hidden_size, config.layernorm_epsilon)
        # one filter per feature of the stream, over the tokens ngram_size apart
        self.conv_dilation = config.ngram_size
        self.conv_weight = torch.nn.Parameter(torch.zeros(stream_size, 1, config.ngram_conv_kernel))
        for module in (self.key_proj, self.value_proj, self.norm_key, self.norm_query, self.norm_conv):
            shards.replicated(module)
        self.conv_weight.sequence_parallel = shards.summed

    def forward(
        self, stream: torch.Tensor, input_ids: torch.Tensor, sequences: PackedSequences | None = None
    ) -> torch.Tensor:
        """Returns what is added to ``stream`` [own tokens, 1, branches * hidden], this rank's tokens of
        ``input_ids`` [1, tokens], every rank's: one sequence or the ``sequences`` of a pack, where an n-gram and
        the recent past end at a sequence's start."""
        sequence_starts = None if sequences is None else sequences.first_tokens(input_ids.device)
        token_n = input_ids.shape[1]
        slice_first, slice_end = self.shards.sliced(token_n)
        first, end = self.shards.own(token_n)
        # [own tokens, 1, ngram dim]: the table's rows of the slice's tokens, this rank's with all their features
        rows = self.rows(input_ids, sequence_starts)[0, slice_first:slice_end]
        rows = self.table(rows).flatten(-2).unsqueeze(1)
        keys = self.norm_key(self.key_proj(rows)).unflatten(-1, (self.branch_n, self.hidden_size))
        queries = self.norm_query(stream).unflatten(-1, (self.branch_n, self.hidden_size))
        agreement = (keys * queries).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        # the square root of its size, with its sign
        gates = torch.sigmoid(agreement.abs().clamp_min(1e-6).sqrt() * agreement.sign())
        gated = (gates * self.value_proj(rows).unsqueeze(-2)).flatten(-2)

        # the recent past of this rank's tokens reaches into the tokens of the ranks before it, of its slice and of
        # the slice before
        reach = (self.conv_weight.shape[-1] - 1) * self.conv_dilation
        normed = self.shards.whole_slice(self.norm_conv(gated))
        before = self.shards.before(normed, reach)
        normed, normed_first = torch.cat([before, normed]), slice_first - len(before)
        # a sequence's padding follows it, so it can be convolved with it
        spans = [(0, token_n)] if sequences is None else sequences.padded_spans()
        pasts = []
        for start, stop in spans:
            own_start, own_stop = max(start, first), min(stop, end)
            if own_start < own_stop:
                context_start = max(start, own_start - reach)
                context = normed[context_start - normed_first : own_stop - normed_first]
                pasts.append(self.recent_past(context)[own_start - context_start :])

        return gated + torch.cat(pasts)

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None) -> dict:
        """The module's state for a Megatron-LM checkpoint, which any number of tensor parallel ranks reads its
        parts from: the table as this rank's share of its features, the rest as every rank's whole."""
        return make_sharded_tensors_for_checkpoint(
            self.state_dict(keep_vars=True),
            prefix,
            {"table.weight": FeatureSplitEmbedding.SPLIT_DIM},
            sharded_offsets,
            tp_group=self.shards.group,
            dp_cp_group=ensure_metadata_has_dp_cp_group(metadata)["dp_cp_group"],
        )

    def rows(self, input_ids: torch.Tensor, sequence_starts: torch.Tensor | None = None) -> torch.Tensor:
        """The table rows of each token's n-grams [1, tokens, heads]: the heads of the n-grams of two tokens, then
        those of three, and so on. A token an n-gram would take from before its sequence's start or from before an
        end-of-text token is the end-of-text token."""
        input_ids = input_ids.long()
        earlier = [input_ids] + [self.shifted(input_ids, shift, sequence_starts) for shift in range(1, self.ngram_size)]
        rows = []
        for size in range(2, self.ngram_size + 1):
            mixed = earlier[0] * self.multipliers[0]
            for shift in range(1, size):
                mixed = torch.bitwise_xor(mixed, earlier[shift] * self.multipliers[shift])
            heads = slice((size - 2) * self.heads_per_size, (size - 1) * self.heads_per_size)
            rows.append(torch.remainder(mixed.unsqueeze(-1), self.head_rows[heads]) + self.head_first_rows[heads])

        return torch.cat(rows, dim=-1)

    def shifted(self, input_ids: torch.Tensor, shift: int, sequence_starts: torch.Tensor | None) -> torch.Tensor:
        """Each token's predecessor ``shift`` tokens back, the end-of-text token where that is out of its reach."""
        token_n = input_ids.shape[1]
        positions = torch.arange(token_n, device=input_ids.device)
        # a token's reach starts after the last end-of-text token before it, and at its sequence's start
        ends = torch.where(input_ids == self.end_of_text_id, positions, -1)
        last_end_before = torch.cat([ends.new_full((1, 1), -1), torch.cummax(ends, dim=1).values[:, :-1]], dim=1)
        reach_start = last_end_before + 1
        if sequence_starts is not None:
            starts = torch.cummax(torch.where(sequence_starts.bool(), positions, 0), dim=1).values
            reach_start = torch.maximum(reach_start, starts)
        sources = positions - shift
        taken = input_ids.gather(1, sources.clamp_min(0).unsqueeze(0))
        in_reach = sources.unsqueeze(0) >= reach_start

        return torch.where(in_reach, taken, taken.new_full((), self.end_of_text_id))

    def recent_past(self, features: torch.Tensor) -> torch.Tensor:
        """The SiLU of the causal convolution of ``features`` [tokens, 1, stream] along the tokens."""
        token_n = features.shape[0]
        padding = (self.conv_weight.shape[-1] - 1) * self.conv_dilation
        convolved = torch.nn.functional.conv1d(
            features.permute(1, 2, 0),
            self.conv_weight,
            padding=padding,
            dilation=self.conv_dilation,
            groups=self.conv_weight.shape[0],
        )[..., :token_n]

        return torch.nn.functional.silu(convolved).permute(2, 0, 1)
