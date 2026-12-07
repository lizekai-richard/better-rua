from __future__ import annotations

import json
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from megatron.bridge.models.hybrid.model_config import BridgeHybridModelConfig
from megatron.core.utils import get_pg_size
from megatron.training.models.hybrid import HybridModelBuilder

from pear.models.qwen4.sft.config import Qwen4TransformerConfig
from pear.models.qwen4.sft.model import Qwen4Model
from pear.models.qwen4.sft.weights import SafetensorsDirectory


@dataclass(kw_only=True)
class Qwen4ModelConfig(BridgeHybridModelConfig):
    """What a Megatron-LM checkpoint of a Qwen4 vision-language model says its model is, and what Megatron-LM's
    training loop builds one from (Qwen4ModelBuilder): the language model's config, the vision encoder's, and the
    parts a run does not train. Megatron-LM's config of a model of attention and gated delta net layers, without
    its pattern of layers: a Qwen4 model's layers are its own, and its transformer config says which attend."""

    builder: ClassVar[str] = "pear.models.qwen4.sft.builder.Qwen4ModelBuilder"
    transformer_config_class: ClassVar[type] = Qwen4TransformerConfig

    # the fields of the Hugging Face model config's vision_config
    vision_config: dict[str, Any] = field(default_factory=dict)
    freeze_language_model: bool = False
    freeze_vision_model: bool = False
    freeze_vision_projection: bool = False

    # the tensors of a Hugging Face checkpoint that are the rows of a layer's n-gram table, whole or in shards
    NGRAM_TABLE = ".ple_embedding.ngram_embedding."

    @classmethod
    def from_hugging_face(cls, model_dir: str | Path, **overrides: Any) -> Qwen4ModelConfig:
        """The config of the Hugging Face Qwen4 model in ``model_dir``; the overrides are fields of its transformer
        config, such as a run's parallelism."""
        model_config = types.SimpleNamespace(**json.loads((Path(model_dir) / "config.json").read_text()))
        vision_config = model_config.vision_config
        model_config.text_config = types.SimpleNamespace(**model_config.text_config)
        tensors = SafetensorsDirectory(model_dir)
        # the rows of each layer's table, by the layer
        rows: dict[str, int] = {}
        for name in tensors.keys():
            layer, table, _ = name.partition(cls.NGRAM_TABLE)
            if table:
                rows[layer] = rows.get(layer, 0) + tensors.shape(name)[0]
        if len(set(rows.values())) > 1:
            raise ValueError(f"the n-gram tables of {model_dir} differ in their rows: {rows}")
        transformer = Qwen4TransformerConfig.from_hugging_face(
            model_config, ngram_rows=next(iter(rows.values()), 0), **overrides
        )

        return cls(
            transformer=transformer,
            vision_config=vision_config,
            vocab_size=transformer.vocab_size,
            seq_length=transformer.language_max_sequence_length,
        )


class Qwen4ModelBuilder(HybridModelBuilder):
    """Builds the Qwen4Model of a Qwen4ModelConfig, for Megatron-LM's training loop on the process groups of a run."""

    def build_model(
        self,
        pg_collection: Any,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> Qwen4Model:
        """The model on this rank, one pipeline stage: the arguments after ``pg_collection`` are a stage's."""
        config = self._model_config
        if get_pg_size(pg_collection.pp) > 1 or vp_stage is not None or pre_process is False or post_process is False:
            raise NotImplementedError("a Qwen4 model is one pipeline stage")
        model = Qwen4Model(config.transformer, types.SimpleNamespace(**config.vision_config), pg_collection)
        # what Megatron-LM saves beside the weights as the model a checkpoint is of
        model.model_config = config
        model.freeze(config.freeze_language_model, config.freeze_vision_model, config.freeze_vision_projection)

        return model
