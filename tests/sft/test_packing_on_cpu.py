import numpy as np
import pytest
import torch

from pear.sft.packing import PackedConversationDataset, Packer


class Conversations:
    """Samples of given lengths, as a dataset of tokenized conversations hands them out: sample i's tokens are all
    i + 1, its labels their negatives, and its loss is on its second half."""

    def __init__(self, lengths: list[int]) -> None:
        self.lengths = lengths

    def sample_lengths(self) -> np.ndarray:
        return np.asarray(self.lengths, dtype=np.int64)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        length = self.lengths[index]
        loss_mask = torch.zeros(length)
        loss_mask[length // 2 :] = 1.0

        return {
            "tokens": torch.full((length,), index + 1),
            "labels": torch.full((length,), -(index + 1)),
            "loss_mask": loss_mask,
        }

    def conversation(self, index: int) -> tuple[dict[str, torch.Tensor], list[bytes]]:
        """The sample, and as many one-byte images that name it as its number (the first conversation has none)."""
        return self[index], [bytes([index])] * index

    def image_inputs(self, images: list[bytes]) -> dict[str, torch.Tensor]:
        return {"image_names": torch.tensor([image[0] for image in images])} if images else {}


def test_every_conversation_is_in_one_pack_within_the_budget():
    lengths = np.random.default_rng(0).integers(1, 400, size=3000)

    packs = Packer.pack(lengths, budget=1000, seed=1)

    assert sorted(index for pack in packs for index in pack) == list(range(3000))
    assert max(lengths[pack].sum() for pack in packs) <= 1000
    # nearly full: a pack per budget of tokens would be the fewest
    assert len(packs) <= 1.05 * lengths.sum() / 1000
    assert packs == Packer.pack(lengths, budget=1000, seed=1)
    assert packs != Packer.pack(lengths, budget=1000, seed=2)


def test_a_conversation_longer_than_the_budget_fits_no_pack():
    with pytest.raises(ValueError, match="a conversation of 11 tokens fits no pack of 10"):
        Packer.pack(np.asarray([3, 11]), budget=10, seed=0)


def test_a_pack_is_its_conversations_one_after_another_with_their_ends():
    dataset = PackedConversationDataset(Conversations([5, 3, 6]), pack_tokens=16, seed=0)
    assert len(dataset) == 1 and dataset.filled_fraction == 14 / 16

    pack = dataset[0]
    order = dataset.packs[0]

    ends = pack["cu_seqlens"].tolist()
    lengths = [dataset.conversations.lengths[conversation] for conversation in order]
    assert ends == np.cumsum([0, *lengths]).tolist()
    # no padding between the conversations; what fills the pack is the last one's
    assert pack["cu_seqlens_padded"].tolist() == [*ends[:-1], 16]
    assert len(pack["tokens"]) == len(pack["labels"]) == len(pack["loss_mask"]) == 16
    for conversation, start, end in zip(order, ends, ends[1:]):
        assert pack["tokens"][start:end].tolist() == [conversation + 1] * (end - start)
        assert pack["labels"][start:end].tolist() == [-(conversation + 1)] * (end - start)
        assert pack["loss_mask"][start:end].sum() == (end - start) - (end - start) // 2
    assert pack["loss_mask"][ends[-1] :].sum() == 0


def test_padding_follows_each_conversation_and_fills_the_pack_without_loss():
    dataset = PackedConversationDataset(Conversations([5, 3]), pack_tokens=16, seed=0, sequence_multiple=4)

    pack = dataset[0]
    first, second = dataset.packs[0]
    lengths = dataset.conversations.lengths

    # each conversation starts at a multiple of 4, and the last one's padding fills the pack of 16
    assert len(pack["tokens"]) == 16
    assert pack["cu_seqlens"].tolist() == [0, lengths[first], lengths[first] + lengths[second]]
    assert pack["cu_seqlens_padded"].tolist() == [0, 4 if lengths[first] == 3 else 8, 16]
    second_start = pack["cu_seqlens_padded"][1]
    assert pack["tokens"][second_start : second_start + lengths[second]].tolist() == [second + 1] * lengths[second]
    assert pack["loss_mask"].sum() == sum(length - length // 2 for length in lengths)
    assert pack["tokens"][lengths[first] : second_start].eq(0).all()


def test_a_packs_tokens_are_a_multiple_of_a_conversations():
    with pytest.raises(ValueError, match="a pack's tokens must be a multiple of a conversation's multiple"):
        PackedConversationDataset(Conversations([3]), pack_tokens=18, seed=0, sequence_multiple=4)


def test_a_pack_holds_what_the_model_takes_for_its_conversations_images_in_their_order():
    dataset = PackedConversationDataset(Conversations([5, 3, 6]), pack_tokens=16, seed=0)

    pack = dataset[0]

    assert pack["image_names"].tolist() == [
        name for conversation in dataset.packs[0] for name in [conversation] * conversation
    ]
    assert "image_names" not in PackedConversationDataset(Conversations([5]), pack_tokens=16, seed=0)[0]


def test_packs_are_split_to_a_multiple_with_every_conversation_still_in_one():
    packs = [[0, 1, 2, 3, 4], [5, 6], [7]]

    split = Packer.to_multiple(packs, 4)

    assert len(split) == 4
    assert sorted(index for pack in split for index in pack) == list(range(8))
    # the pack of the most conversations is the one split, in halves, and the others are as they were
    assert split == [[0, 1], [5, 6], [7], [2, 3, 4]]
    assert Packer.to_multiple(packs, 3) == packs
    assert packs == [[0, 1, 2, 3, 4], [5, 6], [7]]


def test_packs_of_one_conversation_each_cannot_be_split_to_a_multiple():
    with pytest.raises(ValueError, match="3 packs of one conversation each are not a multiple of 4 packs"):
        Packer.to_multiple([[0], [1], [2]], 4)


def test_a_dataset_of_a_multiple_of_packs_holds_every_conversation_once():
    lengths = [int(length) for length in np.random.default_rng(3).integers(1, 40, size=200)]

    dataset = PackedConversationDataset(Conversations(lengths), pack_tokens=128, seed=0, pack_multiple=5)
    packed_as_is = PackedConversationDataset(Conversations(lengths), pack_tokens=128, seed=0)

    assert len(packed_as_is) == 32 and len(dataset) == 35
    assert sorted(index for pack in dataset.packs for index in pack) == list(range(200))
    assert dataset.filled_fraction == sum(lengths) / (len(dataset) * 128)
    # a pack that was split is two packs of the same tokens in all, each still whole
    trained = sum(float(dataset[pack]["loss_mask"].sum()) for pack in range(len(dataset)))
    assert trained == sum(float(packed_as_is[pack]["loss_mask"].sum()) for pack in range(len(packed_as_is)))
