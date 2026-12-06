from __future__ import annotations

import torch


class BranchNorm(torch.nn.Module):
    """An RMS norm of each group of ``group_size`` features on its own, computed in float32, with the gain stored as
    its distance from one."""

    def __init__(self, feature_n: int, group_size: int, eps: float) -> None:
        super().__init__()
        self.group_size = group_size
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.zeros(feature_n))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        groups = features.float().unflatten(-1, (-1, self.group_size))
        normed = groups * torch.rsqrt(groups.pow(2).mean(-1, keepdim=True) + self.eps)

        return (normed.flatten(-2) * (1.0 + self.weight.float())).type_as(features)


class GatedResidual(torch.nn.Module):
    """How a layer reads its input from a residual stream of several branches and writes its output back. The read
    normalizes each branch, gates every feature of every branch by a low-rank function of the whole normalized
    stream, and averages the branches; the write adds the layer's output to each branch, scaled by one gate per
    branch. No other norm precedes the layer, and the stream itself is never normalized in place."""

    def __init__(self, hidden_size: int, branch_n: int, gate_rank: int, eps: float, writes: bool = True) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.branch_n = branch_n
        stream_size = branch_n * hidden_size
        self.norm = BranchNorm(stream_size, hidden_size, eps)
        self.gate_down = torch.nn.Linear(stream_size, gate_rank, bias=False)
        self.gate_up = torch.nn.Linear(gate_rank, stream_size, bias=False)
        # the last read of a stack only reads
        self.write = torch.nn.Linear(stream_size, branch_n, bias=False) if writes else None

    def forward(self, stream: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns the layer's input [..., hidden] and the gates its output is written with [..., branches]."""
        normed = self.norm(stream)
        gates = torch.sigmoid(self.gate_up(torch.nn.functional.silu(self.gate_down(normed) / self.branch_n)))
        branches = (gates * normed).unflatten(-1, (self.branch_n, self.hidden_size))
        write_gates = None if self.write is None else 2 * torch.sigmoid(self.write(normed) / self.branch_n)

        return branches.mean(dim=-2), write_gates

    @staticmethod
    def written(stream: torch.Tensor, output: torch.Tensor, write_gates: torch.Tensor) -> torch.Tensor:
        """Returns the stream with the layer's output added to every branch at the branch's gate."""
        return stream + (output.unsqueeze(-2) * write_gates.unsqueeze(-1)).flatten(-2)
