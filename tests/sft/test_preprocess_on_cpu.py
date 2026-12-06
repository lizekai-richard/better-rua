import argparse
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from marker_chat import MarkerChatFormat, MarkerImageProcessor, MarkerTokenizer, png
from pear.sft.conversation import ConversationRenderer
from pear.sft.dataset import TokenizedConversationDataset
from pear.sft.image_window import ImageWindow
from pear.sft.preprocess import Preprocessor, Task, Worker
from pear.sft.shards import Shards

TOKENIZER = MarkerTokenizer()
QUESTION = {"role": "user", "content": "two plus two?"}


def conversation(index: int, thinking: str = "add", grade: str = "good") -> dict:
    """A row of two trained turns whose answers name the row."""
    answers = [
        {"role": "assistant", "reasoning_content": thinking, "content": f"answer {index}.{turn}"} for turn in (0, 1)
    ]

    return {"messages": [QUESTION, answers[0], QUESTION, answers[1]], "meta": {"grade": grade}}


def options(tmp_path, **overrides) -> argparse.Namespace:
    values = dict(
        root=str(tmp_path),
        output=str(tmp_path / "shards"),
        limit=None,
        max_tokens=None,
        where=[],
        where_above=[],
        tools_key=["tools"],
        template_kwarg=[],
        empty_thinking="keep",
        count=[],
        reason_chars=100,
    )

    return argparse.Namespace(**{**values, **overrides})


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """Worker with the marker tokenizer's renderer, as Worker.start leaves it with a model's, and its options set."""
    (tmp_path / "shards").mkdir()
    monkeypatch.setattr(Worker, "renderer", ConversationRenderer(TOKENIZER, MarkerChatFormat), raising=False)
    monkeypatch.setattr(Worker, "image_processor", MarkerImageProcessor("model"), raising=False)
    monkeypatch.setattr(Worker, "image_token_ns", {}, raising=False)
    monkeypatch.setattr(Worker, "tools", [], raising=False)

    def with_options(**overrides):
        monkeypatch.setattr(Worker, "options", options(tmp_path, **overrides), raising=False)
        return Worker

    return with_options


def write_jsonl(path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_the_shares_of_a_jsonl_file_hold_every_line_once(tmp_path, monkeypatch):
    rows = [{"n": index, "padding": "x" * (index % 7) * 10} for index in range(200)]
    write_jsonl(tmp_path / "rows.jsonl", rows)
    # shares far smaller than the file, of a size no line length divides
    monkeypatch.setattr(Preprocessor, "JSONL_SHARE_BYTES", 97)

    arguments = argparse.Namespace(input=[str(tmp_path / "rows.jsonl")], root=str(tmp_path), output="")
    tasks = Preprocessor(arguments).tasks()
    read = [row["n"] for task in tasks for row in Worker.lines(tmp_path / task.path, task.start, task.end)]

    assert len(tasks) > 10
    assert read == list(range(200))
    assert len({task.name for task in tasks}) == len(tasks)


def test_a_task_writes_its_conversations_as_shards_a_dataset_reads_back(tmp_path, worker):
    write_jsonl(tmp_path / "rows.jsonl", [conversation(index) for index in range(3)])

    result = worker().run(Task("rows.jsonl", "rows-00000"))

    assert result["counts"]["conversations"] == 3 and result["counts"]["trained_turns"] == 6
    assert result["left_out"] == {}
    table = Shards.read(tmp_path / "shards")
    assert table["source"].to_pylist() == ["rows.jsonl"] * 3 and table["row"].to_pylist() == [0, 1, 2]
    dataset = TokenizedConversationDataset(tmp_path / "shards")
    assert len(dataset) == 3
    sample = dataset[1]
    ids = table["input_ids"][1].as_py()
    assert sample["tokens"].tolist() == ids[:-1] and sample["labels"].tolist() == ids[1:]
    # the loss is on the labels of the trained spans
    trained_labels = [label for label, on in zip(sample["labels"].tolist(), sample["loss_mask"]) if on]
    trained = TOKENIZER.decode(trained_labels)
    assert trained == "add\n</think>\n\nanswer 1.0<e>add\n</think>\n\nanswer 1.1<e>"


def test_rows_are_counted_filtered_and_left_out_with_their_reason(tmp_path, worker):
    rows = [conversation(0), conversation(1, grade="bad"), {"messages": [QUESTION]}, conversation(3, thinking="")]
    write_jsonl(tmp_path / "rows.jsonl", rows)

    result = worker(where=[("meta.grade", "good")], count=["meta.grade"], empty_thinking="drop").run(
        Task("rows.jsonl", "rows-00000")
    )

    assert result["values"] == {"meta.grade=good": 2, "meta.grade=bad": 1, "meta.grade=None": 1}
    assert result["counts"]["rows"] == 4 and result["counts"]["filtered"] == 2
    assert result["counts"]["conversations"] == 1
    assert result["left_out"] == {"an assistant turn without thinking": 1}
    assert result["counts"]["empty_thinking_turns"] == 2


def test_a_turn_without_thinking_can_stay_as_history_without_loss(tmp_path, worker):
    row = conversation(0)
    row["messages"][1]["reasoning_content"] = ""
    write_jsonl(tmp_path / "rows.jsonl", [row])

    result = worker(empty_thinking="untrained").run(Task("rows.jsonl", "rows-00000"))

    assert result["counts"]["trained_turns"] == 1 and result["counts"]["assistant_turns"] == 2


def test_a_row_names_its_own_template_variables(tmp_path, worker):
    row = {**conversation(0), "teacher": {"effort": "low"}}
    write_jsonl(tmp_path / "rows.jsonl", [row, conversation(1)])

    worker(template_kwarg=[("effort", "teacher.effort")]).run(Task("rows.jsonl", "rows-00000"))

    texts = [TOKENIZER.decode(ids) for ids in Shards.read(tmp_path / "shards")["input_ids"].to_pylist()]
    assert "effort low" in texts[0] and "effort high" in texts[1]


def test_a_dataset_cuts_a_long_conversation_at_its_last_trained_turn_within_the_limit(tmp_path, worker):
    write_jsonl(tmp_path / "rows.jsonl", [conversation(0)])
    worker().run(Task("rows.jsonl", "rows-00000"))
    table = Shards.read(tmp_path / "shards")
    first_end, last_end = table["loss_ends"][0].as_py()

    whole = TokenizedConversationDataset(tmp_path / "shards", max_tokens=last_end)[0]
    cut = TokenizedConversationDataset(tmp_path / "shards", max_tokens=last_end - 1)[0]

    assert len(whole["tokens"]) == last_end - 1 and len(cut["tokens"]) == first_end - 1
    uncut = TokenizedConversationDataset(tmp_path / "shards")
    assert uncut.sample_lengths().tolist() == [table["length"][0].as_py() - 1]
    assert TokenizedConversationDataset(tmp_path / "shards", max_tokens=last_end - 1).sample_lengths().tolist() == [
        first_end - 1
    ]
    assert len(TokenizedConversationDataset(tmp_path / "shards", min_tokens=table["length"][0].as_py())) == 1
    with pytest.raises(ValueError, match="is left with min_tokens="):
        TokenizedConversationDataset(tmp_path / "shards", min_tokens=table["length"][0].as_py() + 1)
    assert cut["tokens"].tolist() == whole["tokens"].tolist()[: first_end - 1]
    assert bool(cut["loss_mask"][-1])
    with pytest.raises(ValueError, match="no conversation of .* is left with min_tokens=None and max_tokens="):
        TokenizedConversationDataset(tmp_path / "shards", max_tokens=first_end - 1)


def test_a_rows_lists_may_be_json_text_empty_text_or_absent(tmp_path, worker):
    plain = conversation(0)
    rows = [
        {**plain, "tools": ""},
        {"messages": json.dumps(plain["messages"]), "tools": json.dumps([{"name": "add"}])},
        {**plain, "tools": "{not json"},
        {"messages": {"role": "user"}},
    ]
    write_jsonl(tmp_path / "rows.jsonl", rows)

    result = worker().run(Task("rows.jsonl", "rows-00000"))

    assert result["counts"]["conversations"] == 2
    assert result["left_out"] == {"its tools are not JSON": 1, "its messages are a dict, not a list": 1}
    texts = [TOKENIZER.decode(ids) for ids in Shards.read(tmp_path / "shards")["input_ids"].to_pylist()]
    assert "tool " not in texts[0] and "tool " in texts[1]


def screens(index: int, score: float) -> dict:
    """A parquet row of two trained turns, each given an image: its second image first."""
    messages = [
        {"role": "user", "content": [{"type": "image", "index": 1}, {"type": "text", "text": "what next?"}]},
        {"role": "assistant", "reasoning_content": "look", "content": f"click {index}"},
        {"role": "tool", "content": [{"type": "image", "index": 0}]},
        {"role": "assistant", "reasoning_content": "done", "content": f"stop {index}"},
    ]
    metadata = {"score": score, "tools": [{"name": f"click{index}"}]}

    return {
        "messages": json.dumps(messages),
        "images": [{"bytes": png(1, 2), "path": None}, {"bytes": png(3, 1), "path": None}],
        "metadata": json.dumps(metadata),
    }


def write_shards_record(tmp_path) -> None:
    """The record of how the shards were made, as Preprocessor.run leaves it."""
    made_with = {"chat_format": "marker_chat.MarkerChatFormat", "tokenizer": "model"}
    (tmp_path / "shards" / Shards.STATS_FILE).write_text(json.dumps({"options": made_with}))


def test_a_rows_images_are_stored_in_their_tokens_order_and_a_dataset_hands_the_models_inputs(
    tmp_path, worker, monkeypatch
):
    pq.write_table(pa.Table.from_pylist([screens(0, 1.0), screens(1, 0.2), screens(2, 0.9)]), tmp_path / "rows.parquet")
    monkeypatch.setattr(Worker, "tools", [{"name": "computer"}])

    result = worker(tools_key=["metadata.tools"], where_above=[("metadata.score", 0.5)]).run(
        Task("rows.parquet", "rows")
    )

    assert result["counts"]["filtered"] == 1 and result["counts"]["conversations"] == 2
    assert result["counts"]["images"] == 4 and result["counts"]["image_tokens"] == 2 * (3 + 2)
    table = Shards.read(tmp_path / "shards")
    assert table["images"].to_pylist() == [[png(3, 1), png(1, 2)]] * 2
    text = TOKENIZER.decode(table["input_ids"][1].as_py())
    # every conversation's tools come first, then its row's own
    assert 0 < text.index('"name": "computer"') < text.index('"name": "click2"')
    assert text.count("<image>") == 5
    write_shards_record(tmp_path)
    sample = TokenizedConversationDataset(tmp_path / "shards")[0]
    assert sample["image_sizes"].tolist() == [[3, 1], [1, 2]]
    assert (sample["tokens"] == TOKENIZER.convert_tokens_to_ids("<image>")).sum() == 5
    first_end = table["loss_ends"][0].as_py()[0]
    cut = TokenizedConversationDataset(tmp_path / "shards", max_tokens=first_end)[0]
    assert cut["image_sizes"].tolist() == [[3, 1]]


def test_shards_written_before_images_read_as_conversations_without_them(tmp_path, worker):
    write_jsonl(tmp_path / "rows.jsonl", [conversation(0)])
    worker().run(Task("rows.jsonl", "rows-00000"))
    path = next((tmp_path / "shards").glob(f"*{Shards.SUFFIX}"))
    table = pa.ipc.open_file(str(path)).read_all().drop_columns(list(Shards.IMAGE_COLUMNS))
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)

    read = Shards.read(tmp_path / "shards")

    assert read.schema == Shards.SCHEMA
    assert read["images"].to_pylist() == [[]] and read["image_starts"].to_pylist() == [[]]
    assert "image_sizes" not in TokenizedConversationDataset(tmp_path / "shards")[0]


def test_a_row_with_images_is_left_out_for_a_family_without_them(tmp_path, worker, monkeypatch):
    pq.write_table(pa.Table.from_pylist([screens(0, 1.0)]), tmp_path / "rows.parquet")
    monkeypatch.setattr(Worker, "image_processor", None)

    result = worker().run(Task("rows.parquet", "rows"))

    assert result["left_out"] == {"it holds images, and the model family's conversations hold none": 1}


def test_with_an_image_window_a_row_is_a_sample_for_the_turns_between_two_folds(tmp_path, worker, monkeypatch):
    row = screens(0, 1.0)
    row["messages"] = json.dumps([*json.loads(row["messages"])[:3], {"role": "assistant", "content": "no thinking"}])
    pq.write_table(pa.Table.from_pylist([screens(1, 1.0), row]), tmp_path / "rows.parquet")
    monkeypatch.setattr(Worker, "image_window", ImageWindow(1, 1, "(folded)"))

    result = worker(empty_thinking="untrained").run(Task("rows.parquet", "rows"))

    # the first row's two turns each read one image; the second row's second turn is not trained
    assert result["counts"]["kept_rows"] == 2 and result["counts"]["conversations"] == 3
    assert result["counts"]["windows_without_trained_turn"] == 1 and result["left_out"] == {}
    table = Shards.read(tmp_path / "shards")
    assert table["row"].to_pylist() == [0, 0, 1]
    assert table["images"].to_pylist() == [[png(3, 1)], [png(1, 2)], [png(3, 1)]]
    texts = [TOKENIZER.decode(ids) for ids in table["input_ids"].to_pylist()]
    assert ["(folded)" in text for text in texts] == [False, True, False]
    assert [len(ends) for ends in table["loss_ends"].to_pylist()] == [1, 1, 1]
    assert texts[1].rstrip().endswith("done\n</think>\n\nstop 1<e>")
