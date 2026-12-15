"""Conversation files as tokenized shards for pear.sft: every conversation rendered with a model's chat template,
tokenized, and stored with the spans its loss is taken on and the images its tokens stand for.
  python -m pear.sft.preprocess --input <files or directories> --output <dir> --tokenizer <model dir> \\
    --chat-format <the model family's ChatFormat, by class path>
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import os
import pkgutil
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoTokenizer

from pear.sft.conversation import ConversationRenderer, UnusableConversation
from pear.sft.image_window import ImageWindow
from pear.sft.images import ImageProcessor
from pear.sft.shards import Shards


@dataclass(frozen=True)
class Task:
    """One worker's share of the input: a parquet file, or the lines of a jsonl file that start in a byte range."""

    path: str
    name: str  # of the shards it writes: the input file's and the share's number
    start: int = 0
    end: int | None = None  # None: the whole file


class Worker:
    """What a worker process does with a task: renders its conversations, writes their shards, counts them."""

    SHARD_TOKENS = 32 << 20  # tokens after which a shard is written: 128 MiB of token ids
    SHARD_IMAGE_BYTES = 1 << 30  # and the bytes of images after which one is
    PARQUET_ROWS = 8  # read at a time: a row holds its images
    NUMBER = re.compile(r"\d+")
    renderer: ConversationRenderer
    options: argparse.Namespace
    image_processor: ImageProcessor | None = None  # of the model, when its family's conversations hold images
    image_token_ns: dict[tuple[int, int], int]  # the tokens of an image by its size, as far as they were asked for
    tools: list[Any]  # the tools every conversation has, before its own
    image_window: ImageWindow | None = None  # the images a turn reads, when not all that came before it

    @classmethod
    def start(cls, options: argparse.Namespace) -> None:
        """A worker process's own tokenizer and image processor, loaded once."""
        chat_format = pkgutil.resolve_name(options.chat_format)
        tokenizer = AutoTokenizer.from_pretrained(options.tokenizer)
        cls.renderer = ConversationRenderer(tokenizer, chat_format)
        cls.options = options
        if chat_format.IMAGE_PROCESSOR is not None:
            cls.image_processor = pkgutil.resolve_name(chat_format.IMAGE_PROCESSOR)(options.tokenizer)
        cls.image_token_ns = {}
        cls.tools = [tool for path in options.tools_file for tool in json.loads(Path(path).read_text())]
        if options.image_window is not None:
            cls.image_window = ImageWindow(
                options.image_window, options.image_fold or options.image_window, options.folded_image
            )

    @classmethod
    def run(cls, task: Task) -> dict[str, Any]:
        """Writes the task's shards and returns its counts."""
        options, output = cls.options, Path(cls.options.output)
        counts: Counter[str] = Counter()
        left_out: Counter[str] = Counter()
        lengths: Counter[int] = Counter()  # conversations by the smallest power of two their length is within
        values: Counter[str] = Counter()  # rows by their value at each counted key, as "key=value"
        rows: list[dict[str, Any]] = []
        token_n = image_byte_n = shard_n = 0

        for row_index, row in enumerate(cls.rows(task)):
            counts["rows"] += 1
            values.update(f"{key}={cls.field(row, key)}" for key in options.count)
            if any(str(cls.field(row, key)) != value for key, value in options.where) or any(
                not cls.is_above(cls.field(row, key), bound) for key, bound in options.where_above
            ):
                counts["filtered"] += 1
                continue

            try:
                messages = cls.as_list(row, "messages")
                tools = cls.tools + [tool for key in options.tools_key for tool in cls.as_list(row, key)]
                images = [image["bytes"] if isinstance(image, dict) else image for image in row.get("images") or []]
                image_token_ns = [cls.image_token_n(image) for image in images]
            except UnusableConversation as exc:
                left_out[str(exc)] += 1
                continue
            for message in messages:
                if message.get("role") != "assistant":
                    continue
                counts["assistant_turns"] += 1
                if not (message.get("reasoning_content") or "").strip():
                    counts["empty_thinking_turns"] += 1
                    if options.empty_thinking == "untrained":
                        message[ConversationRenderer.TRAIN_KEY] = False
            template_kwargs = {
                name: value for name, key in options.template_kwarg if (value := cls.field(row, key)) is not None
            }

            if options.empty_thinking == "drop" and any(
                message.get("role") == "assistant" and not (message.get("reasoning_content") or "").strip()
                for message in messages
            ):
                left_out["an assistant turn without thinking"] += 1
                continue
            if not cls.trains(messages):
                left_out["no assistant turn to train on"] += 1
                continue

            samples = [messages] if cls.image_window is None else cls.image_window.samples(messages)
            counts["kept_rows"] += 1
            for sample in samples:
                if not cls.trains(sample):  # the turns of this window are history alone
                    counts["windows_without_trained_turn"] += 1
                    continue
                try:
                    rendered = cls.renderer.render(
                        sample, tools, template_kwargs, max_tokens=options.max_tokens, image_token_ns=image_token_ns
                    )
                except UnusableConversation as exc:
                    # the numbers of a reason differ by conversation: its kind is what is counted
                    left_out[cls.NUMBER.sub("N", str(exc))[: options.reason_chars]] += 1
                    continue

                length = len(rendered.input_ids)
                counts["conversations"] += 1
                counts["tokens"] += length
                counts["trained_tokens"] += sum(end - start for start, end in rendered.loss_spans)
                counts["trained_turns"] += len(rendered.loss_spans)
                counts["cut_conversations"] += rendered.dropped_turn_n > 0
                counts["dropped_turns"] += rendered.dropped_turn_n
                counts["max_length"] = max(counts["max_length"], length)
                counts["images"] += len(rendered.images)
                counts["image_tokens"] += sum(image_token_ns[image] for image in rendered.images)
                lengths[1 << (length - 1).bit_length()] += 1
                rows.append(
                    {
                        "input_ids": np.asarray(rendered.input_ids, dtype=np.int32),
                        "loss_starts": np.asarray([start for start, _ in rendered.loss_spans], dtype=np.int32),
                        "loss_ends": np.asarray([end for _, end in rendered.loss_spans], dtype=np.int32),
                        "length": length,
                        "source": task.path,
                        "row": row_index,
                        "image_starts": np.asarray(rendered.image_starts, dtype=np.int32),
                        "images": [images[image] for image in rendered.images],
                    }
                )
                token_n += length
                image_byte_n += sum(len(images[image]) for image in rendered.images)
                if token_n >= cls.SHARD_TOKENS or image_byte_n >= cls.SHARD_IMAGE_BYTES:
                    Shards.write(output / f"{task.name}-{shard_n:03d}{Shards.SUFFIX}", rows)
                    rows, token_n, image_byte_n, shard_n = [], 0, 0, shard_n + 1
        if rows:
            Shards.write(output / f"{task.name}-{shard_n:03d}{Shards.SUFFIX}", rows)

        return {"counts": dict(counts), "left_out": dict(left_out), "lengths": dict(lengths), "values": dict(values)}

    @classmethod
    def rows(cls, task: Task) -> Iterator[dict[str, Any]]:
        """The task's rows, the first ``limit`` of them when one is set."""
        path = Path(cls.options.root) / task.path
        if path.suffix == ".parquet":
            batches = pq.ParquetFile(path).iter_batches(batch_size=cls.PARQUET_ROWS)
            rows = (row for batch in batches for row in batch.to_pylist())
        else:
            rows = cls.lines(path, task.start, task.end)

        for index, row in enumerate(rows):
            if cls.options.limit is not None and index >= cls.options.limit:
                return
            yield row

    @staticmethod
    def lines(path: Path, start: int, end: int | None) -> Iterator[dict[str, Any]]:
        """The rows of a jsonl file whose lines start in [start, end)."""
        with path.open("rb") as file:
            if start > 0:
                file.seek(start - 1)
                file.readline()  # the rest of the line the byte before the range is in: the share before has it
            while end is None or file.tell() < end:
                line = file.readline()
                if not line:
                    return
                if line.strip():
                    yield json.loads(line)

    @staticmethod
    def trains(messages: list[dict[str, Any]]) -> bool:
        """Whether the loss is taken on any of the messages' assistant turns."""
        return any(
            message.get("role") == "assistant" and message.get(ConversationRenderer.TRAIN_KEY, True)
            for message in messages
        )

    @classmethod
    def image_token_n(cls, image: bytes) -> int:
        """The tokens the model reads an encoded image as: those of its size."""
        if cls.image_processor is None:
            raise UnusableConversation("it holds images, and the model family's conversations hold none")
        try:
            size = Image.open(io.BytesIO(image)).size  # of the file's header: the image is not decoded
        except OSError:
            raise UnusableConversation("one of its images is no image file") from None
        if size not in cls.image_token_ns:
            cls.image_token_ns[size] = cls.image_processor.token_n(*size)

        return cls.image_token_ns[size]

    @classmethod
    def as_list(cls, row: dict[str, Any], key: str) -> list[Any]:
        """A row's list at a dotted key, which a file may hold as JSON text, as empty text or not at all."""
        value = cls.field(row, key)
        if isinstance(value, str):
            try:
                value = json.loads(value) if value.strip() else None
            except json.JSONDecodeError:
                raise UnusableConversation(f"its {key} are not JSON") from None
        if value is not None and not isinstance(value, list):
            raise UnusableConversation(f"its {key} are a {type(value).__name__}, not a list")

        return value or []

    @staticmethod
    def field(row: dict[str, Any], key: str) -> Any:
        """The value at a dotted key of a row, None where the row has none. A value on the way that a file holds as
        JSON text is read as what it says."""
        value: Any = row
        for part in key.split("."):
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    return None
            if not isinstance(value, dict):
                return None
            value = value.get(part)

        return value

    @staticmethod
    def is_above(value: Any, bound: float) -> bool:
        """Whether a row's value is a number above the bound."""
        return isinstance(value, int | float) and not isinstance(value, bool) and value > bound


class Preprocessor:
    """Conversation files (jsonl or parquet rows with ``messages`` and optionally ``tools`` and ``images``) as
    tokenized shards, with the counts of what they hold and of what was left out and why. A conversation is one
    sample, or with an image window one for the turns between two folds of its images."""

    JSONL_SHARE_BYTES = 256 << 20  # of a jsonl file per task
    INPUT_SUFFIXES = (".jsonl", ".parquet")

    def __init__(self, options: argparse.Namespace) -> None:
        self.options = options
        self.output = Path(options.output)

    @classmethod
    def from_command_line(cls) -> Preprocessor:
        parser = argparse.ArgumentParser(description=cls.__doc__)
        parser.add_argument("--input", nargs="+", required=True, help="jsonl and parquet files, or directories of them")
        parser.add_argument("--output", required=True, help="the directory of the shards, which must not hold any")
        parser.add_argument("--tokenizer", required=True, help="the model directory whose tokenizer and chat template")
        parser.add_argument("--chat-format", required=True, help="the model family's ChatFormat, by class path")
        parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)), help="worker processes")
        parser.add_argument("--limit", type=int, default=None, help="rows read of each task (by default all)")
        parser.add_argument(
            "--max-tokens",
            type=int,
            default=None,
            help="a longer conversation ends with its last assistant turn within it, or is left out without one",
        )
        parser.add_argument(
            "--where",
            action="append",
            default=[],
            type=cls.pair,
            metavar="KEY=VALUE",
            help="only the rows whose value at the dotted key reads VALUE; repeat for more",
        )
        parser.add_argument(
            "--where-above",
            action="append",
            default=[],
            type=cls.bound,
            metavar="KEY=NUMBER",
            help="only the rows whose value at the dotted key is a number above NUMBER; repeat for more",
        )
        parser.add_argument(
            "--tools-key",
            action="append",
            default=None,
            metavar="KEY",
            help="the dotted key of a row's tools (default: tools); repeat for the tools of several keys, in order",
        )
        parser.add_argument(
            "--tools-file",
            action="append",
            default=[],
            metavar="FILE",
            help="a JSON list of tools every conversation has, before its row's own; repeat for more",
        )
        parser.add_argument(
            "--image-window",
            type=int,
            default=None,
            metavar="IMAGES",
            help="a turn reads at most this many of the latest images, the earlier ones folded into --folded-image: "
            "the turns between two folds are one sample (default: every image, one sample a conversation). An image "
            "part marked ephemeral is not counted, and is folded with the counted image before it",
        )
        parser.add_argument(
            "--image-fold",
            type=int,
            default=None,
            metavar="IMAGES",
            help="the images folded at a time once more than --image-window came (default: as many as it keeps)",
        )
        parser.add_argument(
            "--folded-image", default="This image has been collapsed.", help="the text in place of a folded image"
        )
        parser.add_argument(
            "--template-kwarg",
            action="append",
            default=[],
            type=cls.pair,
            metavar="NAME=KEY",
            help="a chat template variable taken from each row's value at the dotted key; repeat for more",
        )
        parser.add_argument(
            "--empty-thinking",
            choices=("keep", "untrained", "drop"),
            default="keep",
            help="an assistant turn without thinking is trained as it is, kept as history without loss, or leaves "
            "its conversation out",
        )
        parser.add_argument(
            "--count",
            action="append",
            default=[],
            metavar="KEY",
            help="count the rows, before --where, by their value at the dotted key; repeat for more",
        )
        parser.add_argument(
            "--reason-chars", type=int, default=100, help="of a reason in the counts of what was left out"
        )
        options = parser.parse_args()
        options.tools_key = options.tools_key or ["tools"]
        options.tools_file = [os.path.abspath(path) for path in options.tools_file]
        options.root = os.path.commonpath([os.path.abspath(path) for path in options.input])
        if os.path.isfile(options.root):
            options.root = os.path.dirname(options.root)

        return cls(options)

    @staticmethod
    def pair(text: str) -> tuple[str, str]:
        left, separator, right = text.partition("=")
        if not separator or not left:
            raise argparse.ArgumentTypeError(f"{text!r} is not LEFT=RIGHT")

        return left, right

    @classmethod
    def bound(cls, text: str) -> tuple[str, float]:
        key, number = cls.pair(text)
        try:
            return key, float(number)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{number!r} is not a number") from None

    def run(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        if any(self.output.iterdir()):
            raise SystemExit(f"{self.output} is not empty")

        tasks = self.tasks()
        print(f"{len(tasks)} tasks of {len({task.path for task in tasks})} files on {self.options.workers} workers")
        counts: Counter[str] = Counter()
        left_out: Counter[str] = Counter()
        lengths: Counter[int] = Counter()
        values: Counter[str] = Counter()
        by_file: dict[str, Counter[str]] = {}

        with multiprocessing.Pool(self.options.workers, initializer=Worker.start, initargs=(self.options,)) as pool:
            results = pool.imap(Worker.run, tasks)
            for done, (task, result) in enumerate(zip(tasks, results), start=1):
                max_length = max(counts["max_length"], result["counts"].get("max_length", 0))
                counts.update(result["counts"])
                counts["max_length"] = max_length
                left_out.update(result["left_out"])
                lengths.update({int(bound): n for bound, n in result["lengths"].items()})
                values.update(result["values"])
                file_counts = by_file.setdefault(task.path, Counter())
                file_counts.update({key: result["counts"].get(key, 0) for key in ("rows", "conversations", "tokens")})
                if done % 50 == 0 or done == len(tasks):
                    print(f"{done}/{len(tasks)} tasks: {counts['conversations']} conversations", flush=True)

        stats = {
            "options": {key: value for key, value in vars(self.options).items() if key != "root"},
            "root": self.options.root,
            **dict(counts),
            "left_out": dict(left_out.most_common()),
            # conversations by the smallest power of two their length is within
            "lengths_within": {str(bound): lengths[bound] for bound in sorted(lengths)},
            "values": dict(sorted(values.items())),
            "files": {path: dict(file_counts) for path, file_counts in sorted(by_file.items())},
        }
        (self.output / Shards.STATS_FILE).write_text(json.dumps(stats, indent=2) + "\n")
        print(json.dumps({key: value for key, value in stats.items() if key != "files"}, indent=2))

    def tasks(self) -> list[Task]:
        """Every input file as tasks: a parquet file whole, a jsonl file in shares of JSONL_SHARE_BYTES."""
        paths = []
        for path in map(Path, self.options.input):
            found = sorted(p for p in path.rglob("*") if p.suffix in self.INPUT_SUFFIXES) if path.is_dir() else [path]
            paths += [p.resolve() for p in found]
        if not paths:
            raise SystemExit("no jsonl or parquet file in the input")

        tasks = []
        for path in paths:
            relative = os.path.relpath(path, self.options.root)
            name = relative.rsplit(".", 1)[0].replace(os.sep, "__")
            if path.suffix == ".parquet":
                tasks.append(Task(relative, name))
                continue
            size = path.stat().st_size
            starts = range(0, size, self.JSONL_SHARE_BYTES)
            tasks += [
                Task(relative, f"{name}-{share:05d}", start, min(start + self.JSONL_SHARE_BYTES, size))
                for share, start in enumerate(starts)
            ]

        return tasks


if __name__ == "__main__":
    Preprocessor.from_command_line().run()
