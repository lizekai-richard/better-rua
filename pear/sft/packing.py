from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from pear.sft.dataset import TokenizedConversationDataset


class Packer:
    """Conversations as packs of at most a budget of tokens, each pack one micro-batch."""

    OPEN_PACKS = 64  # packs a conversation may still join: the more, the fuller the packs

    @classmethod
    def pack(cls, lengths: np.ndarray, budget: int, seed: int) -> list[list[int]]:
        """Returns the indices of ``lengths`` in packs whose lengths sum to at most ``budget``, the same for the same
        seed: the conversations in a shuffled order, each into the first open pack with room for it."""
        if len(lengths) and int(lengths.max()) > budget:
            raise ValueError(f"a conversation of {int(lengths.max())} tokens fits no pack of {budget}")

        order = np.random.default_rng(seed).permutation(len(lengths))
        packs: list[list[int]] = []
        open_packs: list[int] = []  # of packs, the ones a conversation may still join
        room = np.zeros(cls.OPEN_PACKS, dtype=np.int64)  # of each open pack

        for index in order.tolist():
            length = int(lengths[index])
            fitting = np.flatnonzero(room[: len(open_packs)] >= length)
            if len(fitting):
                slot = int(fitting[0])
            elif len(open_packs) < cls.OPEN_PACKS:
                slot = len(open_packs)
                open_packs.append(len(packs))
                packs.append([])
                room[slot] = budget
            else:
                # no open pack has room: the fullest one is closed, and a new pack takes its place
                slot = int(np.argmin(room))
                open_packs[slot] = len(packs)
                packs.append([])
                room[slot] = budget
            packs[open_packs[slot]].append(index)
            room[slot] -= length

        return packs

    @staticmethod
    def to_multiple(packs: list[list[int]], multiple: int) -> list[list[int]]:
        """Returns the packs as a multiple of ``multiple`` of them, every conversation still in one: the pack of the
        most conversations is split in two until their number is one."""
        packs = [list(pack) for pack in packs]
        while len(packs) % multiple:
            largest = max(range(len(packs)), key=lambda pack: len(packs[pack]))
            pack = packs[largest]
            if len(pack) < 2:
                raise ValueError(f"{len(packs)} packs of one conversation each are not a multiple of {multiple} packs")
            packs[largest] = pack[: len(pack) // 2]
            packs.append(pack[len(pack) // 2 :])

        return packs


class PackedConversationDataset(Dataset):
    """Tokenized conversations in packs of ``pack_tokens`` tokens, one sample each: the conversations' tokens, labels
    and loss masks one after another, where each conversation ends, and what the model takes for the pack's images.
    Each conversation is padded, without loss, to a multiple of ``sequence_multiple`` tokens, and the last one to the
    end of the pack: every pack has the same number of tokens, whatever it holds. The packs are a multiple of
    ``pack_multiple`` of them: what a pass over all of them once needs when so many are taken at a time."""

    def __init__(
        self,
        conversations: TokenizedConversationDataset,
        pack_tokens: int,
        seed: int,
        sequence_multiple: int = 1,
        pack_multiple: int = 1,
    ) -> None:
        if pack_tokens % sequence_multiple:
            raise ValueError("a pack's tokens must be a multiple of a conversation's multiple of tokens")
        self.conversations = conversations
        self.pack_tokens = pack_tokens
        self.sequence_multiple = sequence_multiple
        # a conversation's sample is one token shorter than it: the tokens and the labels are shifted by one
        padded_lengths = self._padded(conversations.sample_lengths(), sequence_multiple)
        self.packs = Packer.to_multiple(Packer.pack(padded_lengths, pack_tokens, seed), pack_multiple)
        self.filled_fraction = float(padded_lengths.sum()) / (len(self.packs) * pack_tokens)

    @staticmethod
    def _padded(length, multiple: int):
        return length + (-length) % multiple

    def __len__(self) -> int:
        return len(self.packs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        samples, images = [], []
        for conversation in self.packs[index]:
            sample, its_images = self.conversations.conversation(conversation)
            samples.append(sample)
            images += its_images
        lengths = [len(sample["tokens"]) for sample in samples]
        padded_lengths = [self._padded(length, self.sequence_multiple) for length in lengths]
        total = self.pack_tokens

        tokens = torch.zeros(total, dtype=torch.long)
        labels = torch.zeros(total, dtype=torch.long)
        loss_mask = torch.zeros(total, dtype=torch.float32)
        ends, padded_ends, start = [0], [0], 0
        for sample, length, padded_length in zip(samples, lengths, padded_lengths):
            tokens[start : start + length] = sample["tokens"]
            labels[start : start + length] = sample["labels"]
            loss_mask[start : start + length] = sample["loss_mask"]
            ends.append(ends[-1] + length)
            start += padded_length
            padded_ends.append(start)
        # what fills the pack follows the last conversation as its own padding
        padded_ends[-1] = total

        return {
            "tokens": tokens,
            "labels": labels,
            "loss_mask": loss_mask,
            # the conversations' ends in the tokens without their padding, and where each one's tokens end with it
            "cu_seqlens": torch.tensor(ends, dtype=torch.int32),
            "cu_seqlens_padded": torch.tensor(padded_ends, dtype=torch.int32),
            **self.conversations.image_inputs(images),
        }
