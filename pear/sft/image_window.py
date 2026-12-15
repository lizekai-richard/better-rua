from __future__ import annotations

from typing import Any

from pear.sft.conversation import ConversationRenderer


class ImageWindow:
    """A conversation as a model that keeps its latest images reads it, turn by turn: once more than ``kept_image_n``
    images came, the earliest ones are folded, ``fold_image_n`` at a time, each into a text in its place. The turns
    between two folds read the same conversation up to themselves, so they train as one sample: the conversation up
    to the last of them, the folded images as their text, the turns before them as history without loss.

    An image part marked ``ephemeral`` (a result a tool rendered, as against an observation) is not one of the images
    the window counts: it is folded once the counted images before it are, so with the last of them."""

    EPHEMERAL_KEY = "ephemeral"  # of an image part: true for an image the window does not count

    def __init__(self, kept_image_n: int, fold_image_n: int, folded_text: str) -> None:
        if kept_image_n < 1 or fold_image_n < 1:
            raise ValueError("an image window keeps and folds at least one image")
        self.kept_image_n = kept_image_n
        self.fold_image_n = fold_image_n
        self.folded_text = folded_text

    def folded_image_n(self, image_n: int) -> int:
        """Returns how many of the first counted images are folded for a turn that follows ``image_n`` of them: none
        up to the kept number, then the fewest whole folds that leave at most that number."""
        if image_n <= self.kept_image_n:
            return 0
        folds = -(-(image_n - self.kept_image_n) // self.fold_image_n)

        return min(folds * self.fold_image_n, image_n)

    def samples(self, messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Returns the conversation as the samples its assistant turns train in, in order: one for the turns of each
        number of folded images."""
        counted_n = 0
        turn_folds = {}  # of each assistant message, by its place: the counted images folded when it is generated
        for place, message in enumerate(messages):
            if message.get("role") == "assistant":
                turn_folds[place] = self.folded_image_n(counted_n)
            else:
                counted_n += sum(self._is_counted(part) for part in self._parts(message))

        samples = []
        for folded_n in sorted(set(turn_folds.values())):
            end = max(place for place, turn_folded_n in turn_folds.items() if turn_folded_n == folded_n) + 1
            sample, image_n, counted_n = [], 0, 0  # the image parts, and the counted ones among them, so far
            for place, message in enumerate(messages[:end]):
                message = dict(message)
                if place in turn_folds and turn_folds[place] != folded_n:
                    message[ConversationRenderer.TRAIN_KEY] = False
                parts = []
                for part in self._parts(message):
                    if self._is_image(part):
                        # a part names its image by its index, or by its place among the image parts
                        index = image_n if part.get("index") is None else part["index"]
                        if self._is_counted(part):
                            is_folded = counted_n < folded_n
                            counted_n += 1
                        else:  # with the counted images before it, once any are folded
                            is_folded = 0 < folded_n and counted_n <= folded_n
                        part = {"type": "text", "text": self.folded_text} if is_folded else {**part, "index": index}
                        image_n += 1
                    parts.append(part)
                if parts:
                    message["content"] = parts
                sample.append(message)
            samples.append(sample)

        return samples or [messages]

    @staticmethod
    def _parts(message: dict[str, Any]) -> list[Any]:
        content = message.get("content")

        return content if isinstance(content, list) else []

    @staticmethod
    def _is_image(part: Any) -> bool:
        return isinstance(part, dict) and part.get("type") == "image"

    @classmethod
    def _is_counted(cls, part: Any) -> bool:
        """Whether a part is an image the window counts: one that is not marked ephemeral."""
        return cls._is_image(part) and not part.get(cls.EPHEMERAL_KEY)
