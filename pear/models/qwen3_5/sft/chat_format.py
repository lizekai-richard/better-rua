from pear.sft.conversation import ChatFormat


class Qwen3_5ChatFormat(ChatFormat):
    """A Qwen3.5 model's conversations as PEAR's rollouts render them: thinking on at the template's default effort,
    and the thinking of past turns kept."""

    # enable_thinking as the recipes' data.apply_chat_template_kwargs; reasoning_effort and preserve_thinking stay the
    # template's defaults (xhigh, kept)
    TEMPLATE_KWARGS = {"enable_thinking": True}
    # the generation prompt of a thinking turn (the template's add_generation_prompt)
    ASSISTANT_START = "<|im_start|>assistant\n<think>\n"
    TURN_END = "<|im_end|>"
    # between the template's <|vision_start|> and <|vision_end|>
    IMAGE_TOKEN = "<|image_pad|>"
    IMAGE_PROCESSOR = "pear.models.qwen3_5.sft.images.Qwen3_5ImageProcessor"
