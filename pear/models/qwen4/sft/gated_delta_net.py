from __future__ import annotations

import torch
from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet


class SigmoidGatedDeltaNet(GatedDeltaNet):
    """Megatron-LM's gated delta net with the output gate of Qwen4: the normalized recurrence output times the
    sigmoid of the gate, where Qwen3.5 has the layer's activation."""

    def _apply_gated_norm(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return self._apply_gated_norm_unfused(x, gate)

    def _apply_gated_norm_unfused(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        normed = self.out_norm(x.reshape(-1, x.shape[-1])).reshape(x.shape)

        return (normed * torch.sigmoid(gate.float())).to(x.dtype)
