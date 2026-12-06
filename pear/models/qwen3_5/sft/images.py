from __future__ import annotations

import io

import torch
from PIL import Image
from transformers import AutoImageProcessor

from pear.sft.images import ImageProcessor


class Qwen3_5ImageProcessor(ImageProcessor):
    """A Qwen3.5 model's images as its Hugging Face image processor makes them, which is what the model is served
    with: resized to whole merged patches within the processor's pixel bounds, one token a merged patch."""

    def __init__(self, model_dir: str) -> None:
        self.processor = AutoImageProcessor.from_pretrained(model_dir)
        self.merged_patch_n = self.processor.merge_size**2  # the patches of one token

    def token_n(self, width: int, height: int) -> int:
        return self.processor.get_number_of_image_patches(height, width, {}) // self.merged_patch_n

    def model_inputs(self, images: list[bytes]) -> dict[str, torch.Tensor]:
        pictures = [Image.open(io.BytesIO(image)).convert("RGB") for image in images]
        processed = self.processor(images=pictures, return_tensors="pt")

        return {
            # every image's patches one after another, in half the bytes: the model runs in bfloat16 or casts them
            "pixel_values": processed["pixel_values"].to(torch.bfloat16),
            "image_grid_thw": processed["image_grid_thw"],  # of each image: its frames, and its patches high and wide
        }
