import types

import pytest
import torch

from pear.sft.trained_logits import TrainedLogits


class OutputLayer(torch.nn.Linear):
    """Megatron-LM's output layer as the model calls it: the logits and a bias that is none."""

    sequence_parallel = False

    def forward(self, hidden_states: torch.Tensor, weight: torch.Tensor | None = None) -> tuple:
        return super().forward(hidden_states), None


class LanguageModel(torch.nn.Module):
    """The end of Megatron-LM's language model: the output layer on [tokens, 1, hidden] and each token's loss."""

    def __init__(self, hidden_n: int = 8, vocabulary_n: int = 32) -> None:
        super().__init__()
        self.tp_group = None
        self.pg_collection = types.SimpleNamespace(cp=None)
        self.output_layer = OutputLayer(hidden_n, vocabulary_n, bias=False)
        self.vocab_parallel_cross_entropy = self.cross_entropy
        self.logit_rows = []

    def cross_entropy(self, logits: torch.Tensor, labels: torch.Tensor, group: object) -> torch.Tensor:
        self.logit_rows.append(logits.shape[0])
        losses = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none")

        return losses.view_as(labels)

    def forward(self, hidden_states: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits, _ = self.output_layer(hidden_states, weight=None)

        return self.vocab_parallel_cross_entropy(logits, labels, self.tp_group)


class Slices:
    """The group of the ranks that hold a pack together, as this rank sees it."""

    def __init__(self, size: int, rank: int) -> None:
        self._size, self._rank = size, rank

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


def a_micro_batch(token_n: int = 12) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    hidden_states = torch.randn(token_n, 1, 8, generator=generator, requires_grad=True)
    labels = torch.randint(0, 32, (token_n, 1), generator=generator)
    loss_mask = torch.zeros(1, token_n)
    loss_mask[0, [3, 4, 9]] = 1.0

    return hidden_states, labels, loss_mask


def test_the_trained_tokens_have_their_losses_and_gradients_from_their_logits_alone():
    hidden_states, labels, loss_mask = a_micro_batch()
    model = LanguageModel()
    every_loss = model(hidden_states, labels)
    (loss,) = torch.autograd.grad((every_loss * loss_mask.view(-1, 1)).sum(), hidden_states)
    weight_gradient = torch.autograd.grad(
        (model(hidden_states, labels) * loss_mask.view(-1, 1)).sum(), model.output_layer.weight
    )[0]

    trained = TrainedLogits.of(torch.nn.Sequential(model))
    trained.train(loss_mask)
    model.logit_rows.clear()
    trained_loss = model(hidden_states, labels)

    assert model.logit_rows == [3]
    assert trained_loss.shape == every_loss.shape
    torch.testing.assert_close(trained_loss * loss_mask.view(-1, 1), every_loss * loss_mask.view(-1, 1))
    assert trained_loss[loss_mask.view(-1) == 0].abs().sum() == 0
    masked = (trained_loss * loss_mask.view(-1, 1)).sum()
    torch.testing.assert_close(torch.autograd.grad(masked, hidden_states, retain_graph=True)[0], loss)
    torch.testing.assert_close(torch.autograd.grad(masked, model.output_layer.weight)[0], weight_gradient)


def test_a_rank_takes_the_trained_tokens_of_its_slice_of_the_pack():
    hidden_states, labels, loss_mask = a_micro_batch()
    model = LanguageModel()
    model.pg_collection.cp = Slices(size=2, rank=1)
    trained = TrainedLogits.of(model)

    trained.train(loss_mask)

    # the second half of the twelve tokens, of which the pack's token 9 is trained
    assert trained.token_n == 6
    assert trained.rows.tolist() == [3]
    losses = model(hidden_states[6:], labels[6:])
    assert losses.shape == (6, 1)
    assert losses[3] > 0
    assert losses[[0, 1, 2, 4, 5]].abs().sum() == 0


def test_a_slice_without_a_trained_token_computes_one_that_carries_no_loss():
    hidden_states, labels, _ = a_micro_batch()
    model = LanguageModel()
    trained = TrainedLogits.of(model)

    trained.train(torch.zeros(1, 12))
    losses = model(hidden_states, labels)

    assert model.logit_rows == [1]
    assert losses.shape == (12, 1)
    assert losses[1:].abs().sum() == 0


def test_another_number_of_tokens_than_the_loss_mask_named_is_refused():
    hidden_states, labels, loss_mask = a_micro_batch()
    model = LanguageModel()
    TrainedLogits.of(model).train(loss_mask)

    with pytest.raises(ValueError, match="given 6 tokens"):
        model(hidden_states[:6], labels[:6])
