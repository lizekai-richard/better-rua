"""The logits of the trained tokens alone. Megatron-LM's language model computes the logits of every token of a
micro-batch and each one's cross entropy, and the run multiplies the losses of the tokens it does not train by zero.
Where few tokens are trained, the tool results and the history of an agent's conversation among them, those logits
are most of what a long pack takes of a rank's memory: its tokens times the rank's share of the vocabulary.
"""

from __future__ import annotations

from typing import Any

import torch


class TrainedLogits:
    """A language model whose output layer is given the hidden states of the trained tokens alone, and whose cross
    entropy their labels: the same losses for them, and zero for the other tokens, which the run's loss mask makes
    of theirs anyway. The trained tokens of the micro-batch at hand are named by ``train`` before the model runs."""

    def __init__(self, language_model: torch.nn.Module) -> None:
        self.rows: torch.Tensor | None = None
        self.token_n = 0
        self.tensor_parallel_group = language_model.tp_group
        # the ranks that hold a pack together, an equal slice of its tokens each in rank order
        self.slice_group = language_model.pg_collection.cp

        output_layer = language_model.output_layer
        # the layer gathers the tokens of the sequence-parallel ranks itself: they are gathered here instead,
        # before the trained ones are taken, and the layer is given them as one that is not sequence parallel
        self.gathers = output_layer.sequence_parallel
        output_layer.sequence_parallel = False
        output_layer.register_forward_pre_hook(self._trained_hidden_states, with_kwargs=True)
        self.cross_entropy = language_model.vocab_parallel_cross_entropy
        language_model.vocab_parallel_cross_entropy = self._trained_losses

    @classmethod
    def of(cls, model: torch.nn.Module) -> TrainedLogits:
        """For the language model within a model as the training loop wraps it."""
        language_models = [
            module
            for module in model.modules()
            if hasattr(module, "output_layer") and hasattr(module, "vocab_parallel_cross_entropy")
        ]
        if len(language_models) != 1:
            raise ValueError(f"one language model with an output layer, not {len(language_models)}")

        return cls(language_models[0])

    def train(self, loss_mask: torch.Tensor) -> None:
        """The trained tokens of the micro-batch the model runs next, by its loss mask: this rank's slice of them."""
        slice_n = 1 if self.slice_group is None else self.slice_group.size()
        slice_index = 0 if self.slice_group is None else self.slice_group.rank()
        loss_mask = loss_mask.reshape(-1)
        self.token_n = len(loss_mask) // slice_n
        rows = loss_mask[slice_index * self.token_n : (slice_index + 1) * self.token_n].nonzero().reshape(-1)
        # a slice without a trained token keeps one that carries no loss: the ranks' operations stay the same
        self.rows = rows if len(rows) else rows.new_zeros(1)

    def _trained_hidden_states(self, layer: torch.nn.Module, args: tuple, kwargs: dict) -> tuple:
        hidden_states = args[0]
        if self.gathers:
            from megatron.core.tensor_parallel import gather_from_sequence_parallel_region

            # the layer, no longer sequence parallel, reduces the gradient of its input over the ranks: a rank
            # takes its own tokens' part of it back
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, tensor_parallel_output_grad=False, group=self.tensor_parallel_group
            )
        if self.rows is None or hidden_states.shape[0] != self.token_n:
            raise ValueError(
                f"the output layer is given {hidden_states.shape[0]} tokens, the micro-batch's loss mask named "
                f"{self.token_n}"
            )

        return (hidden_states[self.rows], *args[1:]), kwargs

    def _trained_losses(self, logits: torch.Tensor, labels: torch.Tensor, group: Any) -> torch.Tensor:
        losses = self.cross_entropy(logits, labels[self.rows], group)
        every_token = losses.new_zeros(labels.shape)
        every_token[self.rows] = losses

        return every_token
