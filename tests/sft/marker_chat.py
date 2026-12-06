import io
import json

import torch
from PIL import Image

from pear.sft.conversation import ChatFormat
from pear.sft.images import ImageProcessor


class MarkerTokenizer:
    """A tokenizer with a chat template of its own: a turn is <s>role, a newline, its text and <e>; an assistant turn
    thinks first, and an image part of a turn is <image>. Its ids are the code points of the text, but for its markers
    and for a blank line, one id each: as in a real vocabulary, a newline merges with the one that follows it."""

    MARKERS = ("<s>", "<e>", "<think>", "</think>", "\n\n", "<image>")
    FIRST_MARKER_ID = 0x110000  # past every code point

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        assert not tokenize and not add_generation_prompt
        text = f"<s>system\neffort {kwargs['effort']}"
        text += "".join(f"\ntool {json.dumps(tool, sort_keys=True)}" for tool in tools or [])
        text += "<e>\n"
        for message in messages:
            if message["role"] == "refused":
                raise ValueError("the template knows no such role")
            text += f"<s>{message['role']}\n"
            if message["role"] == "assistant":
                text += f"<think>\n{message.get('reasoning_content', '')}\n</think>\n\n"
            content = message["content"]
            if isinstance(content, list):
                content = "".join("<image>" if part["type"] == "image" else part["text"] for part in content)
            text += content
            for call in message.get("tool_calls", []):
                text += f"call {call['function']['name']} {sorted(call['function']['arguments'].items())}"
            text += "<e>\n"

        return text

    def encode(self, text, add_special_tokens=False):
        ids, position = [], 0
        while position < len(text):
            for index, marker in enumerate(self.MARKERS):
                if text.startswith(marker, position):
                    ids.append(self.FIRST_MARKER_ID + index)
                    position += len(marker)
                    break
            else:
                ids.append(ord(text[position]))
                position += 1

        return ids

    def decode(self, ids):
        return "".join(self.MARKERS[i - self.FIRST_MARKER_ID] if i >= self.FIRST_MARKER_ID else chr(i) for i in ids)

    def convert_tokens_to_ids(self, token):
        return self.FIRST_MARKER_ID + self.MARKERS.index(token)


class MarkerChatFormat(ChatFormat):
    """The conversations of MarkerTokenizer's template."""

    TEMPLATE_KWARGS = {"effort": "high"}
    ASSISTANT_START = "<s>assistant\n<think>\n"
    TURN_END = "<e>"
    IMAGE_TOKEN = "<image>"
    IMAGE_PROCESSOR = "marker_chat.MarkerImageProcessor"


class MarkerImageProcessor(ImageProcessor):
    """Images as a model that reads a pixel as a token would take them: the sizes of a micro-batch's images."""

    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir

    def token_n(self, width: int, height: int) -> int:
        return width * height

    def model_inputs(self, images: list[bytes]) -> dict[str, torch.Tensor]:
        return {"image_sizes": torch.tensor([Image.open(io.BytesIO(image)).size for image in images])}


def png(width: int, height: int) -> bytes:
    """An image file of the size."""
    file = io.BytesIO()
    Image.new("RGB", (width, height)).save(file, format="PNG")

    return file.getvalue()
