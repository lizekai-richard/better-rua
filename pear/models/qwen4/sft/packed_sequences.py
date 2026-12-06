from __future__ import annotations

from dataclasses import dataclass

import torch
from megatron.bridge.utils.packed_seq import get_packed_seq_q_cu_seqlens
from megatron.core.packed_seq_params import PackedSeqParams


@dataclass
class PackedSequences:
    """Where the sequences of a pack are among its tokens: one after another, each followed by its padding, the
    first at the pack's first token. A sequence's tokens depend on nothing outside it."""

    # of every sequence: its first token, and the tokens it has without its padding
    starts: list[int]
    lengths: list[int]
    token_n: int
    # Megatron-LM's own description of the pack, for its layers
    params: PackedSeqParams

    @classmethod
    def of(cls, params: PackedSeqParams, token_n: int) -> PackedSequences:
        """The sequences of a pack of ``token_n`` tokens that Megatron-LM describes by cumulative lengths: without
        padding, and with it (where each sequence starts)."""
        ends, padded_ends = get_packed_seq_q_cu_seqlens(params)
        starts, lengths = padded_ends[:-1].tolist(), (ends[1:] - ends[:-1]).tolist()
        if starts[0] != 0 or any(start + length > token_n for start, length in zip(starts, lengths)):
            raise ValueError(f"sequences from {starts} of {lengths} tokens are not a pack of {token_n} tokens")

        return cls(starts, lengths, token_n, params)

    def spans(self) -> list[tuple[int, int]]:
        """Every sequence's tokens [first, one past the last], its padding left out."""
        return [(start, start + length) for start, length in zip(self.starts, self.lengths)]

    def padded_spans(self) -> list[tuple[int, int]]:
        """Every sequence's tokens with the padding after them: together, every token of the pack."""
        return list(zip(self.starts, [*self.starts[1:], self.token_n]))

    def first_tokens(self, device: torch.device) -> torch.Tensor:
        """Which tokens of the pack start a sequence [1, tokens]."""
        marks = torch.zeros(1, self.token_n, dtype=torch.bool, device=device)
        marks[0, self.starts] = True

        return marks
