from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from megatron.bridge.models.conversion.param_mapping import (
    _fuse_gdn_separate_to_grouped,
    _split_gdn_grouped_to_separate,
    merge_gdn_linear_weights,
    merge_qkv_weights,
    split_gdn_linear_weights,
    split_qkv_biases,
    split_qkv_weights,
)
from megatron.core.utils import get_pg_rank, get_pg_size
from safetensors import safe_open

from pear.models.qwen4.sft.language_model import Qwen4LanguageModel
from pear.models.qwen4.sft.model import Qwen4Model


class SafetensorsDirectory:
    """The tensors of a Hugging Face model directory by their names, each read from its file when it is asked for."""

    INDEX_FILE = "model.safetensors.index.json"
    SINGLE_FILE = "model.safetensors"

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        index = self.directory / self.INDEX_FILE
        if index.exists():
            self.files: dict[str, str] = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(str(self.directory / self.SINGLE_FILE), framework="pt") as file:
                self.files = dict.fromkeys(file.keys(), self.SINGLE_FILE)

    def keys(self) -> Iterable[str]:
        return self.files.keys()

    def shape(self, name: str) -> tuple[int, ...]:
        with safe_open(str(self.directory / self.files[name]), framework="pt") as file:
            return tuple(file.get_slice(name).get_shape())

    def __getitem__(self, name: str) -> torch.Tensor:
        with safe_open(str(self.directory / self.files[name]), framework="pt") as file:
            return file.get_tensor(name)


@dataclass(frozen=True)
class Split:
    """A tensor split over the ranks of a tensor parallel group: along ``dim`` into equal parts, in the ranks'
    order."""

    dim: int
    group: Any

    def part(self, whole: torch.Tensor) -> torch.Tensor:
        """This rank's part of the whole tensor."""
        return whole.chunk(get_pg_size(self.group), dim=self.dim)[get_pg_rank(self.group)]

    def whole(self, part: torch.Tensor) -> torch.Tensor:
        """The whole tensor of every rank's part, of which ``part`` is this rank's (on its GPU)."""
        rank_n = get_pg_size(self.group)
        if rank_n == 1:
            return part
        every = part.new_empty(rank_n * part.shape[0], *part.shape[1:])
        torch.distributed.all_gather_into_tensor(every, part.contiguous(), group=self.group)

        return torch.cat(every.unflatten(0, (rank_n, -1)).unbind(0), dim=self.dim)


def interleaved(sizes: tuple[int, ...], part_n: int) -> tuple[Callable, Callable]:
    """Both ways between a tensor whose rows are components of ``sizes`` one after another (a gated unit's gate
    and what it gates) and the same rows as ``part_n`` parts, each an equal share of every component in order: the
    parts the ranks of a tensor parallel group hold of a layer that makes the components."""

    def parts(components: torch.Tensor) -> torch.Tensor:
        shares = [component.chunk(part_n) for component in components.split(list(sizes))]

        return torch.cat([shares[component][part] for part in range(part_n) for component in range(len(sizes))])

    def components(parts: torch.Tensor) -> torch.Tensor:
        shares = parts.split([size // part_n for size in sizes] * part_n)
        every = range(len(sizes))

        return torch.cat([shares[part * len(sizes) + component] for component in every for part in range(part_n)])

    return parts, components


@dataclass
class Entry:
    """One parameter or buffer of the model with the checkpoint tensors it is made of, and both ways between them
    and the model's whole tensor: the parts of every rank where it is split over a tensor parallel group."""

    target: str
    sources: tuple[str, ...]
    to_target: Callable[..., torch.Tensor] = lambda tensor: tensor
    to_sources: Callable[[torch.Tensor], tuple[torch.Tensor, ...]] = lambda tensor: (tensor,)
    # where a transformers model holds this tensor as one row of a parameter, with the entries after it: that
    # parameter's name, and the row of the model's whole tensor
    row_of: str | None = None
    to_row: Callable[[torch.Tensor], torch.Tensor] = lambda tensor: tensor
    # how the ranks of a tensor parallel group split the tensor, where they do
    split: Split | None = None


class HuggingFaceWeights:
    """A Hugging Face Qwen4 checkpoint's weights as the parameters of a Qwen4Model, or its language model's as those
    of a Qwen4LanguageModel, and those parameters' gradients back under the names a transformers model has its
    parameters by. On several tensor parallel ranks each rank reads the checkpoint and takes its part of the tensors
    the model splits; all the experts are on every rank (an expert parallel size of one)."""

    LANGUAGE_MODEL = "model.language_model."
    VISION_MODEL = "model.visual."
    GATE_NAMES = {
        "norm.weight": "hc_norm.weight",
        "gate_down.weight": "input_mix_weight_down.weight",
        "gate_up.weight": "input_mix_weight_up.weight",
        "write.weight": "block_inject_weight.weight",
    }
    SHARD = re.compile(r"shard_(\d+)\.weight$")
    RECENT_N = 4  # the checkpoint tensors kept between entries
    CONVERTED_ELEMENTS = 1 << 28  # the elements of a tensor converted to the model's precision at a time
    # the model's state that is a run's own, not a checkpoint's: a router's counts of the tokens it sent to each expert
    RUN_STATE = ("router.ga_steps", "router.global_tokens_per_expert")

    def __init__(self, model: Qwen4Model | Qwen4LanguageModel, checkpoint_names: Iterable[str]) -> None:
        self.model = model
        self.language_model = model.language_model if isinstance(model, Qwen4Model) else model
        self.config = self.language_model.config
        self.checkpoint_names = set(checkpoint_names)
        self.targets = {**dict(model.named_buffers()), **dict(model.named_parameters())}
        # a linear layer's weight split by its outputs or by its inputs: over the model's tensor parallel group, and
        # over the experts'
        groups = self.language_model.pg_collection
        self.outputs, self.inputs = Split(0, groups.tp), Split(1, groups.tp)
        self.expert_outputs, self.expert_inputs = Split(0, groups.expt_tp), Split(1, groups.expt_tp)
        self.rank_n, self.expert_rank_n = get_pg_size(groups.tp), get_pg_size(groups.expt_tp)
        self._entries: list[Entry] | None = None

    def load(self, tensors: SafetensorsDirectory) -> None:
        """Sets every parameter and buffer of the model the checkpoint has a tensor for; raises when the model has
        one the checkpoint's layout does not cover."""
        entries = self.entries()
        covered = {entry.target for entry in entries}
        uncovered = sorted(name for name in set(self.targets) - covered if not name.endswith(self.RUN_STATE))
        if uncovered:
            raise KeyError(f"{len(uncovered)} tensors of the model have no source in the checkpoint: {uncovered[:12]}")
        recent: dict[str, torch.Tensor] = {}  # a tensor several entries in a row are made of is read once
        for entry in entries:
            target = self.targets[entry.target]
            for name in entry.sources:
                if name not in recent:
                    recent[name] = tensors[name]
            for name in list(recent)[: -self.RECENT_N]:
                if name not in entry.sources:
                    del recent[name]
            value = entry.to_target(*(recent[name] for name in entry.sources))
            if entry.split is not None:
                value = entry.split.part(value)
            if value.shape != target.shape:
                raise ValueError(f"{entry.target} is {tuple(target.shape)}, the checkpoint's {tuple(value.shape)}")
            self.assign(target, value)

    @classmethod
    def assign(cls, target: torch.Tensor, value: torch.Tensor) -> None:
        """Sets a tensor of the model to a checkpoint's values. Where the model's precision is not the checkpoint's
        the values are converted on the model's device, a piece at a time: a CPU takes minutes for a large model's,
        and the device has no room for a second copy of its largest tensor."""
        with torch.no_grad():
            if value.dtype == target.dtype or value.dim() == 0:
                target.copy_(value)
                return
            rows = max(cls.CONVERTED_ELEMENTS // max(value[0].numel(), 1), 1)
            for start in range(0, len(value), rows):
                piece = value[start : start + rows].to(device=target.device)
                target[start : start + rows].copy_(piece.to(dtype=target.dtype))

    def parameter_names(self, entry: Entry) -> tuple[str, ...]:
        """The names a transformers model has an entry's tensor by, or the tensors it is made of."""
        return (entry.row_of,) if entry.row_of is not None else entry.sources

    def gradients(self, prefix: str = "") -> dict[str, torch.Tensor]:
        """The gradients of the model's parameters in float32, under the names a transformers model has the same
        parameters by: every expert's of a layer in one tensor, whichever way the checkpoint stores them. With a
        prefix, of the parameters whose names there start with it. On several tensor parallel ranks every rank
        calls this: a split parameter's gradient is gathered from them, and one every rank holds whole is this
        rank's (Megatron-LM's training adds those up over the ranks where each has a part)."""
        gradients: dict[str, torch.Tensor] = {}
        rows: dict[str, list[torch.Tensor]] = {}
        for entry in self.entries():
            if not any(name.startswith(prefix) for name in self.parameter_names(entry)):
                continue
            gradient = getattr(self.targets[entry.target], "grad", None)
            if gradient is None:
                continue
            gradient = gradient.float()
            if entry.split is not None:
                gradient = entry.split.whole(gradient)
            if entry.row_of is not None:
                rows.setdefault(entry.row_of, []).append(entry.to_row(gradient))
            else:
                gradients.update(zip(entry.sources, entry.to_sources(gradient)))
        for name, tensors in rows.items():
            gradients[name] = torch.stack(tensors)

        return gradients

    def entries(self) -> list[Entry]:
        """Every parameter and buffer of the model that a checkpoint holds, with where it comes from."""
        if self._entries is None:
            self._entries = self.model_entries()

        return self._entries

    def model_entries(self) -> list[Entry]:
        if self.model is self.language_model:
            return self.language_entries()
        entries = [replace(entry, target=f"language_model.{entry.target}") for entry in self.language_entries()]

        return entries + self.vision_entries("vision_model.", self.VISION_MODEL)

    def vision_entries(self, target: str, source: str) -> list[Entry]:
        config = self.model.vision_model.config
        entries = [
            Entry(f"{target}patch_embed.proj.weight", (f"{source}patch_embed.proj.weight",)),
            Entry(f"{target}patch_embed.proj.bias", (f"{source}patch_embed.proj.bias",)),
            Entry(f"{target}pos_embed.weight", (f"{source}pos_embed.weight",)),
        ]
        for index in range(config.num_layers):
            layer, block = f"{target}decoder.layers.{index}.", f"{source}blocks.{index}."
            # a layer that splits its outputs splits its weight and its bias by them; one that splits its inputs,
            # its weight
            for kind, apart, inputs in (("weight", split_qkv_weights, self.inputs), ("bias", split_qkv_biases, None)):
                entries += [
                    # the checkpoint's queries, keys and values one after another; Megatron-LM's by head
                    Entry(
                        f"{layer}self_attention.linear_qkv.{kind}",
                        (f"{block}attn.qkv.{kind}",),
                        lambda qkv: merge_qkv_weights(config, *qkv.chunk(3)),
                        lambda qkv, apart=apart: (torch.cat(apart(config, qkv)),),
                        split=self.outputs,
                    ),
                    # a layer's norm is a part of the projection after it
                    Entry(f"{layer}self_attention.linear_qkv.layer_norm_{kind}", (f"{block}norm1.{kind}",)),
                    Entry(f"{layer}mlp.linear_fc1.layer_norm_{kind}", (f"{block}norm2.{kind}",)),
                    Entry(f"{layer}self_attention.linear_proj.{kind}", (f"{block}attn.proj.{kind}",), split=inputs),
                    Entry(f"{layer}mlp.linear_fc1.{kind}", (f"{block}mlp.linear_fc1.{kind}",), split=self.outputs),
                    Entry(f"{layer}mlp.linear_fc2.{kind}", (f"{block}mlp.linear_fc2.{kind}",), split=inputs),
                ]
        for kind, inputs in (("weight", self.inputs), ("bias", None)):
            entries += [
                Entry(f"{target}merger.patch_norm.{kind}", (f"{source}merger.norm.{kind}",)),
                Entry(f"{target}merger.linear_fc1.{kind}", (f"{source}merger.linear_fc1.{kind}",), split=self.outputs),
                Entry(f"{target}merger.linear_fc2.{kind}", (f"{source}merger.linear_fc2.{kind}",), split=inputs),
            ]

        return entries

    def language_entries(self) -> list[Entry]:
        prefix = self.LANGUAGE_MODEL
        entries = [
            # both split by the vocabulary
            Entry("embedding.word_embeddings.weight", (f"{prefix}embed_tokens.weight",), split=self.outputs),
            Entry("output_layer.weight", ("lm_head.weight",), split=self.outputs),
            *self.gate_entries("decoder.readout.", f"{prefix}hyper_connection_mixer.", writes=False),
        ]
        for index, layer in enumerate(self.language_model.decoder.layers):
            target, source = f"decoder.layers.{index}.", f"{prefix}layers.{index}."
            entries += self.gate_entries(f"{target}mixer_gate.", f"{source}attn_hyper_connection.")
            entries += self.gate_entries(f"{target}mlp_gate.", f"{source}mlp_hyper_connection.")
            entries += self.expert_entries(f"{target}mlp.", f"{source}mlp.")
            if layer.attends:
                entries += self.attention_entries(f"{target}mixer.", f"{source}self_attn.")
            else:
                entries += self.delta_net_entries(f"{target}mixer.", f"{source}linear_attn.")
            if layer.ngram is not None:
                entries += self.ngram_entries(f"{target}ngram.", f"{source}ple.")

        return entries

    def gate_entries(self, target: str, source: str, writes: bool = True) -> list[Entry]:
        names = {ours: theirs for ours, theirs in self.GATE_NAMES.items() if writes or not ours.startswith("write")}

        return [Entry(target + ours, (source + theirs,)) for ours, theirs in names.items()]

    def delta_net_entries(self, target: str, source: str) -> list[Entry]:
        config = self.config
        projections = tuple(f"{source}in_proj_{part}.weight" for part in ("qkv", "z", "b", "a"))

        # a rank has its share of the heads: of each projection's outputs, of the convolution's filters and of the
        # decays, which the checkpoint has for the queries, the keys and the values one after another
        rank_n = self.rank_n
        keys = config.linear_key_head_dim * config.linear_num_key_heads
        values = config.linear_value_head_dim * config.linear_num_value_heads
        by_rank, by_kind = interleaved((keys, keys, values), rank_n)

        def fused(qkv: torch.Tensor, z: torch.Tensor, b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
            grouped = _fuse_gdn_separate_to_grouped(config, qkv, z, b, a)

            return merge_gdn_linear_weights(config, *grouped, tp_size=rank_n)

        def separate(in_proj: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return _split_gdn_grouped_to_separate(config, *split_gdn_linear_weights(config, in_proj, tp_size=rank_n))

        return [
            Entry(f"{target}in_proj.weight", projections, fused, separate, split=self.outputs),
            Entry(
                f"{target}conv1d.weight",
                (f"{source}conv1d.weight",),
                by_rank,
                lambda filters: (by_kind(filters),),
                split=self.outputs,
            ),
            Entry(f"{target}A_log", (f"{source}A_log",), split=self.outputs),
            Entry(f"{target}dt_bias", (f"{source}dt_bias",), split=self.outputs),
            # the checkpoint's gain, Megatron-LM's as its distance from one
            Entry(f"{target}out_norm.weight", (f"{source}norm.weight",), lambda gain: gain - 1),
            Entry(f"{target}out_proj.weight", (f"{source}out_proj.weight",), split=self.inputs),
        ]

    def attention_entries(self, target: str, source: str) -> list[Entry]:
        config = self.config
        projections = tuple(f"{source}{part}_proj.weight" for part in ("q", "k", "v"))

        return [
            Entry(
                f"{target}linear_qkv.weight",
                projections,
                lambda q, k, v: merge_qkv_weights(config, q, k, v),
                lambda qkv: split_qkv_weights(config, qkv),
                split=self.outputs,
            ),
            Entry(f"{target}q_layernorm.weight", (f"{source}q_norm.weight",)),
            Entry(f"{target}k_layernorm.weight", (f"{source}k_norm.weight",)),
            Entry(f"{target}linear_proj.weight", (f"{source}o_proj.weight",), split=self.inputs),
            Entry(f"{target}indexer.index_qk_proj.weight", (f"{source}indexer.index_qk_proj.weight",)),
            Entry(f"{target}indexer.q_layernorm.weight", (f"{source}indexer.q_layernorm.weight",)),
            Entry(f"{target}indexer.k_layernorm.weight", (f"{source}indexer.k_layernorm.weight",)),
        ]

    def expert_entries(self, target: str, source: str) -> list[Entry]:
        shared = tuple(f"{source}shared_expert.{part}_proj.weight" for part in ("gate", "up"))
        # a gated unit's first projection: its gate's rows, then the rows it gates, a rank's share of both
        width = self.config.moe_shared_expert_intermediate_size
        by_rank, by_kind = interleaved((width, width), self.rank_n)
        entries = [
            Entry(f"{target}router.weight", (f"{source}gate.weight",)),
            Entry(
                f"{target}shared_experts.linear_fc1.weight",
                shared,
                lambda gate, up: by_rank(torch.cat([gate, up])),
                lambda first: tuple(by_kind(first).chunk(2)),
                split=self.outputs,
            ),
            Entry(
                f"{target}shared_experts.linear_fc2.weight",
                (f"{source}shared_expert.down_proj.weight",),
                split=self.inputs,
            ),
            Entry(f"{target}shared_experts.gate_weight", (f"{source}shared_expert_gate.weight",)),
        ]
        # the experts are split over their own tensor parallel group, as wide as the model's unless a run says so
        width = self.config.moe_ffn_hidden_size
        by_rank, by_kind = interleaved((width, width), self.expert_rank_n)
        halves = dict(to_row=by_kind, split=self.expert_outputs)
        # every expert's weights in one tensor: a transformers model's parameters, and a released checkpoint's
        packed_first, packed_second = f"{source}experts.gate_up_proj", f"{source}experts.down_proj"
        packed = packed_first in self.checkpoint_names
        for expert in range(self.config.num_moe_experts):
            if self.config.moe_grouped_gemm:
                first, second = (f"{target}experts.linear_fc{layer}.weight{expert}" for layer in (1, 2))
            else:
                first, second = (f"{target}experts.local_experts.{expert}.linear_fc{layer}.weight" for layer in (1, 2))
            if packed:
                entries += [
                    Entry(first, (packed_first,), self.row(expert, by_rank), row_of=packed_first, **halves),
                    Entry(second, (packed_second,), self.row(expert), row_of=packed_second, split=self.expert_inputs),
                ]
            else:
                # an expert's weights as transformers saves a model it holds
                own = tuple(f"{source}experts.{expert}.{part}_proj.weight" for part in ("gate", "up"))
                down = (f"{source}experts.{expert}.down_proj.weight",)
                entries += [
                    Entry(first, own, lambda gate, up: by_rank(torch.cat([gate, up])), row_of=packed_first, **halves),
                    Entry(second, down, row_of=packed_second, split=self.expert_inputs),
                ]

        return entries

    def ngram_entries(self, target: str, source: str) -> list[Entry]:
        table = f"{source}ple_embedding.ngram_embedding."
        shards = sorted(
            (name for name in self.checkpoint_names if name.startswith(table) and self.SHARD.search(name)),
            key=lambda name: int(self.SHARD.search(name).group(1)),
        )

        def joined(*rows: torch.Tensor) -> torch.Tensor:
            if len({len(shard) for shard in rows}) != 1:
                raise ValueError(f"the shards of {table} differ in their rows: the table's gradient is split evenly")

            return torch.cat(rows)

        entries = [
            # the table's rows, whole or as the equal shards a checkpoint stores them in; the ranks split their
            # features
            Entry(
                f"{target}table.weight",
                tuple(shards) or (f"{table}weight",),
                joined,
                lambda rows: tuple(rows.chunk(max(len(shards), 1))),
                split=self.inputs,
            ),
            Entry(f"{target}multipliers", (f"{source}ple_embedding.layer_multipliers",)),
            Entry(f"{target}head_rows", (f"{source}ple_embedding.ngram_heads_vocab_sizes",)),
            Entry(f"{target}head_first_rows", (f"{source}ple_embedding.ngram_heads_offsets",)),
            Entry(f"{target}conv_weight", (f"{source}conv1d.weight",)),
        ]
        for name in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv"):
            entries.append(Entry(f"{target}{name}.weight", (f"{source}{name}.weight",)))

        return entries

    @staticmethod
    def row(index: int, of_row: Callable[[torch.Tensor], torch.Tensor] = lambda row: row) -> Callable:
        """A tensor's row ``index``, as ``of_row`` gives it."""
        return lambda tensor: of_row(tensor[index])
