from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, ClassVar


class ChatFormat:
    """A model family's conversations as its SFT trains on them: what its chat template is called with, and where
    the rendered text of an assistant turn starts and ends."""

    # the chat template's variables besides the messages and the tools; a conversation's own override them
    TEMPLATE_KWARGS: ClassVar[dict[str, Any]]
    # what the template renders at the start of every assistant turn: the generation prompt of that turn, which the
    # model is given and is not trained on
    ASSISTANT_START: ClassVar[str]
    # the token that ends a turn: the last trained token of an assistant turn
    TURN_END: ClassVar[str]
    # what the template renders for an image, once: the token an image's own tokens are all copies of (None: the
    # family's conversations hold no images)
    IMAGE_TOKEN: ClassVar[str | None] = None
    # the family's ImageProcessor (pear/sft/images.py), by class path
    IMAGE_PROCESSOR: ClassVar[str | None] = None


class UnusableConversation(ValueError):
    """Raised for a conversation that cannot be trained on as it is; its message is the reason."""


@dataclass
class RenderedConversation:
    """A conversation as the model reads it: its tokens and the spans the loss is taken on."""

    input_ids: list[int]
    loss_spans: list[tuple[int, int]]  # [start, end) of each trained assistant turn's tokens, in order
    assistant_turn_n: int  # the assistant turns it holds, trained or not
    dropped_turn_n: int = 0  # the assistant turns a token limit cut off its end
    # of each image it holds, in their order: which of the conversation's images it is, and where its tokens start
    images: list[int] = field(default_factory=list)
    image_starts: list[int] = field(default_factory=list)


class ConversationRenderer:
    """Renders a conversation whole with the tokenizer's chat template, once, and tokenizes it as a rollout builds it:
    what precedes each assistant turn, through the turn's generation prompt, apart from what the model generated. A
    trained turn's loss runs from after its generation prompt through the token that ends the turn. An image, which
    the template renders as one token, takes the tokens the model reads it as."""

    # the keys of a message the chat template reads
    MESSAGE_KEYS = ("role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name")
    TRAIN_KEY = "train"  # on an assistant message: false keeps the turn as history without loss
    # the roles datasets write under another name than chat templates know them by
    ROLE_ALIASES = {"developer": "system", "function": "tool"}

    def __init__(self, tokenizer: Any, chat_format: type[ChatFormat]) -> None:
        self.tokenizer = tokenizer
        self.chat_format = chat_format
        self.end_id = tokenizer.convert_tokens_to_ids(chat_format.TURN_END)
        self.image_id = (
            None if chat_format.IMAGE_TOKEN is None else tokenizer.convert_tokens_to_ids(chat_format.IMAGE_TOKEN)
        )

    def render(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        template_kwargs: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        image_token_ns: list[int] | None = None,
    ) -> RenderedConversation:
        """Returns the conversation's tokens and loss spans; raises UnusableConversation when the template rejects it,
        its assistant turns cannot be told apart in the text, or nothing to train on fits ``max_tokens``. A
        conversation longer than ``max_tokens`` ends with its last assistant turn that fits. ``image_token_ns`` are
        the tokens of each of the conversation's images, which an image part of a message names by its ``index``
        (without one, the parts name the images in order)."""
        messages, trained, images = self._normalize(messages)
        for image in images:
            if not 0 <= image < len(image_token_ns or []):
                raise UnusableConversation("a message names an image the conversation does not have")
        if not any(trained):
            raise UnusableConversation("no assistant turn to train on")

        try:
            text = self.tokenizer.apply_chat_template(
                messages,
                tools=[self._tool(tool) for tool in tools] if tools else None,
                tokenize=False,
                add_generation_prompt=False,
                **{**self.chat_format.TEMPLATE_KWARGS, **(template_kwargs or {})},
            )
        except UnusableConversation:
            raise
        except Exception as exc:  # the template raises its own errors for a conversation it has no rendering for
            raise UnusableConversation(f"the chat template rejected it: {exc}") from None

        # A generation prompt ends where the model's tokens start. Tokenized in one piece, a turn that starts with what
        # merges with the prompt's last token (an empty thinking's newline) would have no such boundary.
        pieces = text.split(self.chat_format.ASSISTANT_START)
        # a message's text that holds the template's own markers would count as a turn
        if len(pieces) - 1 != len(trained):
            raise UnusableConversation(
                f"{len(pieces) - 1} assistant turns in the rendered text for {len(trained)} assistant messages"
            )

        input_ids: list[int] = []
        image_starts: list[int] = []
        # what follows a piece's own turn (all of the first piece) is what the model is given: where the images are
        self._extend(input_ids, self._encode(pieces[0]), images, image_token_ns, image_starts)
        turns = []  # [start, end) of every assistant turn's generated tokens
        for piece in pieces[1:]:
            input_ids += self._encode(self.chat_format.ASSISTANT_START)
            turn_ids = self._encode(piece)
            if self.end_id not in turn_ids:
                raise UnusableConversation("an assistant turn has no end token")
            turn_length = turn_ids.index(self.end_id) + 1
            if self.image_id in turn_ids[:turn_length]:
                raise UnusableConversation("an assistant turn holds an image")
            turns.append((len(input_ids), len(input_ids) + turn_length))
            input_ids += turn_ids[:turn_length]
            self._extend(input_ids, turn_ids[turn_length:], images, image_token_ns, image_starts)
        # a message's text that holds the template's image token would count as an image
        if len(image_starts) != len(images):
            raise UnusableConversation(
                f"{len(image_starts)} images in the rendered text for {len(images)} image parts of the messages"
            )

        kept_turn_n = len(turns)
        if max_tokens is not None and len(input_ids) > max_tokens:
            # A conversation up to the end of an assistant turn is a conversation of its own: the template renders
            # the turns before it the same whatever follows.
            kept_turn_n = sum(end <= max_tokens for _, end in turns)
            while kept_turn_n > 0 and not trained[kept_turn_n - 1]:  # it ends with a turn that is trained
                kept_turn_n -= 1
            if kept_turn_n == 0:
                raise UnusableConversation(f"no trained assistant turn within {max_tokens} tokens")
            input_ids = input_ids[: turns[kept_turn_n - 1][1]]
            # an image is in what a turn is given: none is cut in two
            image_starts = [start for start in image_starts if start < len(input_ids)]

        loss_spans = [turn for turn, is_trained in zip(turns[:kept_turn_n], trained) if is_trained]

        return RenderedConversation(
            input_ids,
            loss_spans,
            kept_turn_n,
            len(turns) - kept_turn_n,
            images=images[: len(image_starts)],
            image_starts=image_starts,
        )

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _extend(
        self,
        input_ids: list[int],
        ids: list[int],
        images: list[int],
        image_token_ns: list[int] | None,
        image_starts: list[int],
    ) -> None:
        """Appends ``ids`` to ``input_ids``, each image token among them as the tokens of the image it stands for:
        the next one of ``images`` that has no start yet."""
        if self.image_id is None or self.image_id not in ids:
            input_ids += ids
            return

        for token in ids:
            if token != self.image_id:
                input_ids.append(token)
                continue
            if len(image_starts) == len(images):
                raise UnusableConversation("more images in the rendered text than image parts in the messages")
            image_starts.append(len(input_ids))
            input_ids += [token] * image_token_ns[images[len(image_starts) - 1]]

    def _normalize(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[bool], list[int]]:
        """The messages as the chat template takes them, whether each assistant turn is trained, and the images
        their parts name, in the parts' order."""
        normalized, trained, images = [], [], []

        for message in messages:
            if message.get("role") == "assistant":
                trained.append(bool(message.get(self.TRAIN_KEY, True)))
            kept = {key: message[key] for key in self.MESSAGE_KEYS if message.get(key) is not None}
            kept["role"] = self.ROLE_ALIASES.get(kept.get("role"), kept.get("role"))
            if "tool_calls" in kept:
                kept["tool_calls"] = [self._tool_call(call) for call in kept["tool_calls"]]
            if isinstance(kept.get("content"), list):
                kept["content"] = self._parts(kept["content"], images)
            # a turn of tool calls alone has no content
            kept.setdefault("content", "")
            normalized.append(kept)

        return normalized, trained, images

    @staticmethod
    def _parts(content: list[Any], images: list[int]) -> list[dict[str, Any]]:
        """A message's parts as chat templates render them: an image, or a text. A part of another type is its text,
        and is left out without one: the template has no rendering for it. ``images`` takes each image part's image."""
        parts = []

        for part in content:
            if isinstance(part, str):
                parts.append({"type": "text", "text": part})
            elif part.get("type") == "image":
                index = part.get("index")
                images.append(len(images) if index is None else int(index))
                parts.append({"type": "image"})
            elif isinstance(part.get("text"), str):
                parts.append({"type": "text", "text": part["text"]})

        return parts

    @staticmethod
    def _tool_call(call: dict[str, Any]) -> dict[str, Any]:
        """A tool call with its arguments as a mapping, which chat templates iterate: datasets store them as JSON."""
        function = call.get("function") or call
        arguments = function.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise UnusableConversation(f"a tool call's arguments are not JSON: {exc.msg}") from None
        if not isinstance(arguments, dict):
            raise UnusableConversation(f"a tool call's arguments are a {type(arguments).__name__}, not an object")

        return {"type": "function", "function": {"name": function["name"], "arguments": arguments}}

    @staticmethod
    def _tool(tool: Any) -> dict[str, Any]:
        """A tool's definition as chat templates render it, an OpenAI function: datasets also store one as JSON text,
        bare (name, description, parameters), or with its parameters as ``input_schema``."""
        if isinstance(tool, str):
            try:
                tool = json.loads(tool)
            except json.JSONDecodeError as exc:
                raise UnusableConversation(f"a tool's definition is not JSON: {exc.msg}") from None
        if not isinstance(tool, dict):
            raise UnusableConversation(f"a tool's definition is a {type(tool).__name__}, not an object")
        if "function" in tool:
            return tool
        if "name" not in tool:
            raise UnusableConversation("a tool's definition has no name")

        function = {"name": tool["name"], "description": tool.get("description", "")}
        function["parameters"] = tool.get("parameters", tool.get("input_schema", {"type": "object", "properties": {}}))

        return {"type": "function", "function": function}
