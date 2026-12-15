import pytest

from marker_chat import MarkerChatFormat, MarkerTokenizer
from pear.sft.conversation import ConversationRenderer
from pear.sft.image_window import ImageWindow

TOKENIZER = MarkerTokenizer()
RENDERER = ConversationRenderer(TOKENIZER, MarkerChatFormat)
FOLDED = "(folded)"


def episode(step_n: int) -> list[dict]:
    """A task with its first image, then per step an answer and, but after the last, the image that follows it."""
    messages = [{"role": "user", "content": [{"type": "image", "index": 0}, {"type": "text", "text": "do it"}]}]
    for step in range(step_n):
        messages.append({"role": "assistant", "reasoning_content": f"think {step}", "content": f"act {step}"})
        if step < step_n - 1:
            messages.append({"role": "tool", "content": [{"type": "image", "index": step + 1}]})

    return messages


def shown(sample: list[dict]) -> list:
    """Of each image part of a sample, in order: the image it names, or the text it was folded into."""
    parts = [part for message in sample if isinstance(message["content"], list) for part in message["content"]]

    return [part.get("index", part.get("text")) for part in parts if part.get("text") != "do it"]


def trained(sample: list[dict]) -> list[str]:
    return [m["content"] for m in sample if m["role"] == "assistant" and m.get(ConversationRenderer.TRAIN_KEY, True)]


@pytest.mark.parametrize(
    ("kept", "fold", "folded_by_image_n"),
    [
        (4, 4, {1: 0, 4: 0, 5: 4, 8: 4, 9: 8, 12: 8, 13: 12}),
        (20, 10, {20: 0, 21: 10, 30: 10, 31: 20}),
        (2, 1, {2: 0, 3: 1, 4: 2}),
        (1, 3, {1: 0, 2: 2, 3: 3, 5: 5}),
    ],
)
def test_the_earliest_images_are_folded_in_whole_folds_once_more_than_the_kept_came(kept, fold, folded_by_image_n):
    window = ImageWindow(kept, fold, FOLDED)

    assert {image_n: window.folded_image_n(image_n) for image_n in folded_by_image_n} == folded_by_image_n


def test_the_turns_between_two_folds_are_one_sample_with_the_earlier_turns_as_history():
    samples = ImageWindow(2, 2, FOLDED).samples(episode(5))

    # the turn of step n follows n + 1 images: none folded for two images, two for up to four, four for the fifth
    assert [shown(sample) for sample in samples] == [[0, 1], [FOLDED, FOLDED, 2, 3], [FOLDED] * 4 + [4]]
    assert [trained(sample) for sample in samples] == [["act 0", "act 1"], ["act 2", "act 3"], ["act 4"]]
    # a sample ends with the last of its turns, and holds every turn before it
    assert [sum(m["role"] == "assistant" for m in sample) for sample in samples] == [2, 4, 5]
    assert all(sample[-1]["role"] == "assistant" for sample in samples)


def test_a_sample_renders_with_the_text_of_its_folded_images_and_the_loss_on_its_own_turns():
    sample = ImageWindow(2, 2, FOLDED).samples(episode(4))[1]

    rendered = RENDERER.render(sample, image_token_ns=[1, 1, 3, 5])

    text = TOKENIZER.decode(rendered.input_ids)
    assert text.count(FOLDED) == 2 and rendered.images == [2, 3]
    assert text.count("<image>") == 3 + 5
    spans = [TOKENIZER.decode(rendered.input_ids[start:end]) for start, end in rendered.loss_spans]
    assert spans == ["think 2\n</think>\n\nact 2<e>", "think 3\n</think>\n\nact 3<e>"]
    # the turns before the fold are read with their thinking, as the turns after them were generated
    assert "think 0" in text and "think 1" in text


def test_a_turn_that_is_not_trained_stays_untrained_in_its_sample():
    messages = episode(3)
    messages[1][ConversationRenderer.TRAIN_KEY] = False

    samples = ImageWindow(2, 2, FOLDED).samples(messages)

    assert [trained(sample) for sample in samples] == [["act 1"], ["act 2"]]


def test_parts_without_an_index_keep_naming_their_images_once_earlier_ones_are_folded():
    messages = episode(3)
    for message in messages:
        if isinstance(message["content"], list):
            message["content"] = [{k: v for k, v in part.items() if k != "index"} for part in message["content"]]

    samples = ImageWindow(1, 1, FOLDED).samples(messages)

    assert [shown(sample) for sample in samples] == [[0], [FOLDED, 1], [FOLDED, FOLDED, 2]]


def test_an_ephemeral_image_is_not_counted_and_is_folded_with_the_counted_image_before_it():
    # an observation with the task and after every second step; a rendered result after the steps between
    messages = [{"role": "user", "content": [{"type": "image", "index": 0}, {"type": "text", "text": "do it"}]}]
    for step in range(5):
        messages.append({"role": "assistant", "content": f"act {step}"})
        if step < 4:
            part = {"type": "image", "index": step + 1}
            messages.append({"role": "tool", "content": [part if step % 2 else {**part, "ephemeral": True}]})

    samples = ImageWindow(2, 1, FOLDED).samples(messages)

    # two observations came before step 3, with a result after each: nothing is folded until the third observation,
    # which folds the first one and the result that followed it
    assert [shown(sample) for sample in samples] == [[0, 1, 2, 3], [FOLDED, FOLDED, 2, 3, 4]]
    assert [trained(sample) for sample in samples] == [["act 0", "act 1", "act 2", "act 3"], ["act 4"]]
    # a result that follows a kept observation stays, with its mark
    assert samples[1][6]["content"] == [{"type": "image", "index": 3, "ephemeral": True}]


def test_an_ephemeral_image_between_the_last_folded_and_the_first_kept_image_is_folded():
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "image", "ephemeral": True}, {"type": "image"}]},
        {"role": "assistant", "content": "act 0"},
        {"role": "tool", "content": [{"type": "image", "ephemeral": True}, {"type": "image"}]},
        {"role": "assistant", "content": "act 1"},
    ]

    samples = ImageWindow(2, 1, FOLDED).samples(messages)

    assert [shown(sample) for sample in samples] == [[0, 1, 2], [FOLDED, FOLDED, 2, 3, 4]]


def test_a_conversation_within_the_window_or_without_images_is_one_sample():
    text_only = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]

    assert len(ImageWindow(4, 4, FOLDED).samples(episode(4))) == 1
    assert ImageWindow(4, 4, FOLDED).samples(text_only) == [text_only]
    assert ImageWindow(4, 4, FOLDED).samples(text_only[:1]) == [text_only[:1]]


def test_a_window_keeps_and_folds_at_least_one_image():
    with pytest.raises(ValueError, match="keeps and folds at least one image"):
        ImageWindow(0, 4, FOLDED)
