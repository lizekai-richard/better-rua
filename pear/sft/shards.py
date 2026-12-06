from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa


class Shards:
    """The tokenized conversations of a directory, in Arrow files a reader maps into memory: one row a conversation,
    with the images its tokens stand for."""

    SUFFIX = ".arrow"
    STATS_FILE = "stats.json"
    SCHEMA = pa.schema(
        [
            ("input_ids", pa.list_(pa.int32())),
            ("loss_starts", pa.list_(pa.int32())),  # of each trained span, with loss_ends: [start, end)
            ("loss_ends", pa.list_(pa.int32())),
            ("length", pa.int32()),
            ("source", pa.string()),  # the input file, relative to the input's root
            ("row", pa.int64()),  # the conversation's place in its task's share of that file
            ("image_starts", pa.list_(pa.int32())),  # where the tokens of each of its images start
            ("images", pa.large_list(pa.large_binary())),  # its images as their files hold them (PNG, JPEG)
        ]
    )
    IMAGE_COLUMNS = ("image_starts", "images")  # a conversation without images has none: files before them neither

    @classmethod
    def write(cls, path: Path, rows: list[dict[str, Any]]) -> None:
        """Writes the rows as one file, complete or not there: a reader never sees a file being written."""
        columns = {
            name: [row.get(name, []) if name in cls.IMAGE_COLUMNS else row[name] for row in rows]
            for name in cls.SCHEMA.names
        }
        table = pa.Table.from_pydict(columns, cls.SCHEMA)
        partial = path.with_suffix(".partial")
        with pa.OSFile(str(partial), "wb") as sink, pa.ipc.new_file(sink, cls.SCHEMA) as writer:
            writer.write_table(table)
        partial.rename(path)

    @classmethod
    def read(cls, *directories: str | Path) -> pa.Table:
        """The conversations of every shard of the directories, mapped, not loaded."""
        paths = []
        for directory in directories:
            found = sorted(Path(directory).glob(f"*{cls.SUFFIX}"))
            if not found:
                raise FileNotFoundError(f"no shards in {directory}")
            paths += found

        return pa.concat_tables(
            cls._with_image_columns(pa.ipc.open_file(pa.memory_map(str(path))).read_all()) for path in paths
        )

    @classmethod
    def _with_image_columns(cls, table: pa.Table) -> pa.Table:
        """The table with the schema's image columns, empty where its file was written without them."""
        for name in cls.IMAGE_COLUMNS:
            if name in table.column_names:
                continue
            field = cls.SCHEMA.field(name)
            offsets = np.zeros(table.num_rows + 1, dtype=np.int64 if pa.types.is_large_list(field.type) else np.int32)
            lists = type(pa.array([], field.type)).from_arrays(pa.array(offsets), pa.array([], field.type.value_type))
            table = table.append_column(field, lists)

        return table.select(cls.SCHEMA.names)

    @classmethod
    def options(cls, directory: str | Path) -> dict[str, Any]:
        """The options the directory's shards were made with (pear/sft/preprocess.py), from its record of them."""
        return json.loads((Path(directory) / cls.STATS_FILE).read_text())["options"]
