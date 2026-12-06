from __future__ import annotations

import pkgutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute
import torch
from torch.utils.data import Dataset

from pear.sft.images import ImageProcessor
from pear.sft.shards import Shards


class TokenizedConversationDataset(Dataset):
    """The conversations of directories of tokenized shards (pear/sft/preprocess.py), one sample each: the tokens, the
    next-token labels and the loss mask, all of the conversation's own length, and for its images what the model
    takes for them. A conversation longer than ``max_tokens`` ends with its last trained assistant turn within them,
    and is left out without one; one shorter than ``min_tokens`` is left out."""

    def __init__(
        self, shard_dirs: str | Path | list[str | Path], max_tokens: int | None = None, min_tokens: int | None = None
    ) -> None:
        shard_dirs = [shard_dirs] if isinstance(shard_dirs, str | Path) else list(shard_dirs)
        self.shard_dirs = shard_dirs
        self.table = Shards.read(*shard_dirs)
        self.max_tokens = max_tokens
        self.image_processor: ImageProcessor | None = None  # each process's own, once it meets an image
        # the rows of the table this dataset holds: all, or those of at least min_tokens with a trained turn
        # within max_tokens
        self.rows = None
        if max_tokens is not None or min_tokens is not None:
            kept = np.ones(self.table.num_rows, dtype=bool)
            if max_tokens is not None:
                kept &= pa.compute.list_element(self.table["loss_ends"], 0).to_numpy() <= max_tokens
            if min_tokens is not None:
                kept &= self.table["length"].to_numpy() >= min_tokens
            self.rows = np.flatnonzero(kept)
            if len(self.rows) == 0:
                raise ValueError(
                    f"no conversation of {shard_dirs[0]} is left with min_tokens={min_tokens} and "
                    f"max_tokens={max_tokens}"
                )

    def __len__(self) -> int:
        return self.table.num_rows if self.rows is None else len(self.rows)

    def sample_lengths(self) -> np.ndarray:
        """The tokens of each sample: its conversation's, cut to max_tokens, less the one the labels are shifted by."""
        rows = np.arange(self.table.num_rows) if self.rows is None else self.rows
        lengths = self.table["length"].to_numpy()[rows].astype(np.int64)
        if self.max_tokens is not None:
            loss_ends = self.table["loss_ends"]
            for position in np.flatnonzero(lengths > self.max_tokens):
                ends = loss_ends[int(rows[position])].values.to_numpy()
                lengths[position] = ends[np.searchsorted(ends, self.max_tokens, side="right") - 1]

        return lengths - 1

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample, images = self.conversation(index)
        sample.update(self.image_inputs(images))

        return sample

    def conversation(self, index: int) -> tuple[dict[str, torch.Tensor], list[bytes]]:
        """A conversation's sample without what the model takes for its images, and those images, encoded."""
        row = self.table.slice(int(index if self.rows is None else self.rows[index]), 1).combine_chunks()
        input_ids, loss_starts, loss_ends, image_starts = (
            row[name].chunk(0).flatten().to_numpy()
            for name in ("input_ids", "loss_starts", "loss_ends", "image_starts")
        )
        if self.max_tokens is not None and len(input_ids) > self.max_tokens:
            # up to the end of an assistant turn a conversation is one of its own
            turn_n = int(np.searchsorted(loss_ends, self.max_tokens, side="right"))
            loss_starts, loss_ends = loss_starts[:turn_n], loss_ends[:turn_n]
            input_ids = input_ids[: loss_ends[-1]]

        input_ids = torch.from_numpy(input_ids.astype("int64"))
        # the loss of a token is taken where it is predicted: at the position before it
        trained = torch.zeros(len(input_ids), dtype=torch.float32)
        for start, end in zip(loss_starts, loss_ends):
            trained[start:end] = 1.0

        # an image is in what a turn is given: the cut leaves it whole or out
        image_n = int(np.searchsorted(image_starts, len(input_ids)))
        images = row["images"].chunk(0).flatten().slice(0, image_n).to_pylist()

        return {"tokens": input_ids[:-1], "labels": input_ids[1:], "loss_mask": trained[1:]}, images

    def image_inputs(self, images: list[bytes]) -> dict[str, torch.Tensor]:
        """What the model takes for the images of a micro-batch, in their tokens' order; nothing without images."""
        if not images:
            return {}
        if self.image_processor is None:
            self.image_processor = self._image_processor()

        return self.image_processor.model_inputs(images)

    def _image_processor(self) -> ImageProcessor:
        """The image processor of the model the shards were tokenized for: the one their image tokens were counted
        with."""
        made_with = {(options["chat_format"], options["tokenizer"]) for options in map(Shards.options, self.shard_dirs)}
        made_with = {
            (chat_format, model_dir)
            for chat_format, model_dir in made_with
            if pkgutil.resolve_name(chat_format).IMAGE_PROCESSOR is not None
        }
        if len(made_with) != 1:
            raise ValueError(f"the shards' images need one model's image processor; they were made with {made_with}")
        chat_format, model_dir = made_with.pop()

        return pkgutil.resolve_name(pkgutil.resolve_name(chat_format).IMAGE_PROCESSOR)(model_dir)
