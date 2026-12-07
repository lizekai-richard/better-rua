from __future__ import annotations

from typing import Any

import torch
from megatron.core.tensor_parallel import gather_from_sequence_parallel_region, set_tensor_model_parallel_attributes
from megatron.core.utils import get_pg_rank, get_pg_size

from pear.models.qwen4.sft.config import Qwen4TransformerConfig


class TokenShards:
    """How the ranks that hold a Qwen4 model's tokens together share them. The ranks of a context parallel group
    hold equal slices of a pack, of consecutive tokens in the ranks' order, at every layer (PEAR's context
    parallelism, as pear/models/qwen3_5/sft/context_parallel.py has it). The ranks of a tensor parallel group hold
    one slice together, and with more than one of them the model runs with Megatron-LM's sequence parallelism:
    between its layers each holds the residual stream of its own tokens, an equal share of the slice's consecutive
    ones in the ranks' order. A layer that mixes the sequence takes what it needs of the others'. A parameter that
    every rank holds whole then has, on each rank, the gradient of that rank's tokens alone."""

    def __init__(self, config: Qwen4TransformerConfig, pg_collection: Any) -> None:
        self.group = pg_collection.tp
        self.rank_n = get_pg_size(self.group)
        self.rank = get_pg_rank(self.group)
        self.slice_group = pg_collection.cp
        self.slice_n = get_pg_size(self.slice_group)
        self.slice = get_pg_rank(self.slice_group)
        if self.rank_n > 1 and not config.sequence_parallel:
            raise NotImplementedError("a Qwen4 model on several tensor parallel ranks needs sequence_parallel")
        self.summed = config.sequence_parallel

    def sliced(self, token_n: int) -> tuple[int, int]:
        """The tokens of a pack of ``token_n`` that this rank's tensor parallel group holds: its slice
        [first, one past the last]."""
        if token_n % (self.slice_n * self.rank_n):
            raise ValueError(f"{token_n} tokens are not equal shares for {self.slice_n} slices of {self.rank_n} ranks")
        slice_tokens = token_n // self.slice_n

        return self.slice * slice_tokens, (self.slice + 1) * slice_tokens

    def own(self, token_n: int) -> tuple[int, int]:
        """This rank's tokens of a sequence or pack of ``token_n`` [first, one past the last]."""
        first, end = self.sliced(token_n)
        share = (end - first) // self.rank_n

        return first + self.rank * share, first + (self.rank + 1) * share

    def whole_slice(self, own: torch.Tensor) -> torch.Tensor:
        """The slice's tokens [slice tokens, ...] of what this rank has for its own [own tokens, ...]. Each rank
        may use the others' tokens differently: the gradient a rank's tokens get is all the ranks' added up."""
        if self.rank_n == 1:
            return own

        return gather_from_sequence_parallel_region(own, tensor_parallel_output_grad=True, group=self.group)

    def whole(self, own: torch.Tensor) -> torch.Tensor:
        """Every rank's tokens [tokens, ...] of what this rank has for its own [own tokens, ...], with the
        gradients of ``whole_slice``."""
        slice_states = self.whole_slice(own)
        if self.slice_n == 1:
            return slice_states

        return gather_from_sequence_parallel_region(
            slice_states, tensor_parallel_output_grad=True, group=self.slice_group
        )

    def before(self, slice_states: torch.Tensor, token_n: int) -> torch.Tensor:
        """The ``token_n`` tokens before this rank's slice [token_n, ...] of what the ranks have for their slices
        [slice tokens, ...], with the gradients of ``whole_slice``; of the first slice, tokens that precede
        nothing (the last slice's, so that every rank's gradient takes part in what the ranks send back). None
        [0, ...] without context parallelism."""
        if self.slice_n == 1:
            return slice_states[:0]
        if len(slice_states) < token_n:
            raise ValueError(f"a slice of {len(slice_states)} tokens has no {token_n} for the slice after it")
        last = gather_from_sequence_parallel_region(
            slice_states[-token_n:], tensor_parallel_output_grad=True, group=self.slice_group
        )

        return last.unflatten(0, (self.slice_n, token_n))[self.slice - 1]

    def pack(self, slice_values: torch.Tensor, dim: int) -> torch.Tensor:
        """Every slice's values along ``dim``, in the pack's order, of what this rank has for its slice: what has
        no gradient (the tokens' ids, their positions)."""
        if self.slice_n == 1:
            return slice_values
        moved = slice_values.movedim(dim, 0).contiguous()
        every = moved.new_empty(self.slice_n * moved.shape[0], *moved.shape[1:])
        torch.distributed.all_gather_into_tensor(every, moved, group=self.slice_group)

        return every.movedim(0, dim)

    def replicated(self, module: torch.nn.Module) -> None:
        """Marks the parameters of a module that every rank holds whole and applies to its own tokens: Megatron-LM
        adds the gradients of the parameters marked so up over the ranks of a tensor parallel group."""
        for parameter in module.parameters():
            parameter.sequence_parallel = self.summed


class OwnTokensWholeFeatures(torch.autograd.Function):
    """What every rank of a tensor parallel group has of the features of the tokens they hold together
    [tokens, ..., features / ranks] as this rank's own tokens with all their features [tokens / ranks, ...,
    features]."""

    @staticmethod
    def forward(ctx: Any, shares: torch.Tensor, shards: TokenShards) -> torch.Tensor:
        ctx.shards = shards
        share = shares.shape[0] // shards.rank_n
        first, end = shards.rank * share, (shards.rank + 1) * share
        every = shares.new_empty(shards.rank_n * shares.shape[0], *shares.shape[1:])
        torch.distributed.all_gather_into_tensor(every, shares.contiguous(), group=shards.group)

        return torch.cat(every.unflatten(0, (shards.rank_n, -1))[:, first:end].unbind(0), dim=-1)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        shards = ctx.shards
        # the ranks' gradients, each of its own tokens, are those of the sequence in order: this rank's features
        every = gradient.new_empty(shards.rank_n * gradient.shape[0], *gradient.shape[1:])
        torch.distributed.all_gather_into_tensor(every, gradient.contiguous(), group=shards.group)

        return every.chunk(shards.rank_n, dim=-1)[shards.rank].contiguous(), None


class FeatureSplitEmbedding(torch.nn.Module):
    """An embedding table split over the ranks of a tensor parallel group by its features: every rank holds all the
    rows and an equal share of each row's features, in the ranks' order (as transformers splits a Qwen4 n-gram
    table). A rank looks up the rows of all the tokens the ranks hold together and gets its own tokens' whole."""

    SPLIT_DIM = 1  # the dimension of the weight the ranks split

    def __init__(self, row_n: int, feature_n: int, dtype: torch.dtype, shards: TokenShards) -> None:
        super().__init__()
        if feature_n % shards.rank_n:
            raise ValueError(f"{feature_n} features are not equal shares for {shards.rank_n} ranks")
        self.shards = shards
        # a checkpoint's: zeros until one is loaded, in the model's precision, not numbers drawn at random in float32
        self.weight = torch.nn.Parameter(torch.zeros(row_n, feature_n // shards.rank_n, dtype=dtype))
        # a rank's part of a parameter, not its copy of one: Megatron-LM counts every rank's in a gradient's norm
        set_tensor_model_parallel_attributes(self.weight, is_parallel=True, dim=self.SPLIT_DIM, stride=1)

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        """Returns the features [own tokens, ..., features] of the ``rows`` [tokens, ...] of the tokens the ranks
        hold together."""
        shares = torch.nn.functional.embedding(rows, self.weight)
        if self.shards.rank_n == 1:
            return shares

        return OwnTokensWholeFeatures.apply(shares, self.shards)
