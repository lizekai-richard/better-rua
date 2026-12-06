from __future__ import annotations

import torch

from pear.models.qwen3_5.sft.context_parallel import Qwen3_5SliceGatedDeltaNet


class SigmoidGatedDeltaNet(Qwen3_5SliceGatedDeltaNet):
    """Megatron-LM's gated delta net with the output gate of Qwen4: the normalized recurrence output times the
    sigmoid of the gate, where Qwen3.5 has the layer's activation. On the slice of a pack that a context parallel
    rank holds it takes what comes before the slice from the earlier ranks, as Qwen3.5's does."""

    def _apply_gated_norm(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return self._apply_gated_norm_unfused(x, gate)

    def _apply_gated_norm_unfused(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        normed = self.out_norm(x.reshape(-1, x.shape[-1])).reshape(x.shape)

        return (normed * torch.sigmoid(gate.float())).to(x.dtype)
