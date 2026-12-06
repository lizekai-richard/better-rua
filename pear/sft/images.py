from __future__ import annotations

import torch


class ImageProcessor:
    """A model family's images as its SFT trains on them: the tokens an image stands for in a conversation, and what
    the model takes for the images of a micro-batch. A family's own subclass is named by its ChatFormat."""

    def __init__(self, model_dir: str) -> None:
        """The images of the model in ``model_dir``: its own preprocessing."""
        raise NotImplementedError

    def token_n(self, width: int, height: int) -> int:
        """Returns the tokens the model reads an image of this size as."""
        raise NotImplementedError

    def model_inputs(self, images: list[bytes]) -> dict[str, torch.Tensor]:
        """Returns the model's keyword arguments for the encoded images (PNG, JPEG) of a micro-batch, in the order
        their tokens come in it."""
        raise NotImplementedError
