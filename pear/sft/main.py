"""SFT on tokenized conversations with Megatron-LM's training loop, on a model a Megatron checkpoint's own config
describes (one imported from a Hugging Face model, or one this entry point saved). In every rank of a
torch.distributed.run launch, with Megatron-LM's checkout on the path:
  python -m pear.sft.main --sft-data <shards> --pretrained-checkpoint <Megatron checkpoint> <Megatron-LM's arguments>
"""

from __future__ import annotations

import argparse
import math
import pkgutil
from functools import partial
from typing import Any

import torch
from megatron.bridge.models.conversion.checkpoint import load_model_config
from megatron.core import parallel_state
from megatron.core.datasets.utils import Split
from megatron.core.enums import ModelType
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training import pretrain, print_rank_0
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.config.instantiate_utils import target_allowlist
from megatron.training.global_vars import set_run_config

from pear.sft.dataset import TokenizedConversationDataset
from pear.sft.packing import PackedConversationDataset
from pear.sft.trained_logits import TrainedLogits


class SFT:
    """A run of Megatron-LM's training loop on tokenized conversations: the model of the checkpoint the run starts
    from, a micro-batch of one conversation or of one pack of them, the loss on the tokens the conversations'
    assistant turns generated."""

    # the parts of a vision-language model --sft-freeze may name, by the model config's field of each
    FREEZE_FIELDS = {
        "language_model": "freeze_language_model",
        "vision_model": "freeze_vision_model",
        "vision_projection": "freeze_vision_projection",
    }

    # a micro-batch's keys that are its conversations' own: the others are what the model takes for their images
    CONVERSATION_KEYS = ("tokens", "labels", "loss_mask", "cu_seqlens", "cu_seqlens_padded")

    # Megatron-LM's arguments that describe the model, which its argument checks require, and the field of the
    # checkpoint's transformer config each takes its value from
    MODEL_ARGUMENTS = {
        "num_layers": "num_layers",
        "hidden_size": "hidden_size",
        "num_attention_heads": "num_attention_heads",
        "ffn_hidden_size": "ffn_hidden_size",
        "kv_channels": "kv_channels",
    }

    def __init__(self, args: argparse.Namespace, model_config: Any) -> None:
        self.args = args
        self.checkpoint_model_config = model_config
        self.trained_logits: TrainedLogits | None = None  # of the model, once it runs
        # A micro-batch is one sample here, a conversation or a pack of them, and every rank reads its own copy of
        # it: the ranks of a data-parallel group draw the same samples, so neither a tensor-parallel nor a
        # context-parallel group needs a rank to hand it its batch, and the model takes each context-parallel rank's
        # slice of the pack itself. A pipeline stage's inputs it would have to be given.
        if args.micro_batch_size != 1:
            raise ValueError("pear.sft trains one conversation or one pack per micro-batch: --micro-batch-size 1")
        if args.sft_pack_tokens is not None and args.sft_pack_tokens != args.seq_length:
            raise ValueError("a pack is the run's sequence: --seq-length must be --sft-pack-tokens")
        # a model of Megatron-LM's stack of a pattern of layers; another's layers are its family's own
        patterned = getattr(model_config, "hybrid_layer_pattern", None) is not None
        stack_arguments = (args.sft_context_parallel_stack, args.sft_yarn_factor, args.sft_yarn_stack)
        if not patterned and (any(argument is not None for argument in stack_arguments) or args.sft_drop_mtp):
            raise ValueError(
                f"--sft-context-parallel-stack, --sft-yarn-factor, --sft-yarn-stack and --sft-drop-mtp are for a "
                f"model of a pattern of layers, which {type(model_config).__name__} is not"
            )
        mtp_layers = getattr(model_config.transformer, "mtp_num_layers", None)
        if args.sft_trained_logits and mtp_layers and not args.sft_drop_mtp:
            raise ValueError("the multi-token-prediction layers take every token's logits: --sft-drop-mtp")
        if args.context_parallel_size > 1:
            # each rank an equal slice of a pack, by the model family's own layers for it: the stack of them that
            # takes the place of Megatron-LM's (--sft-context-parallel-stack), or the layers the model has anyway
            if patterned and args.sft_context_parallel_stack is None:
                raise ValueError("context parallelism is the model family's own: --sft-context-parallel-stack")
            if args.sft_pack_tokens is None:
                raise ValueError("a context-parallel rank holds a slice of a pack: --sft-pack-tokens")
            slice_multiple = args.context_parallel_size * self.sequence_multiple()
            if args.sft_pack_tokens % slice_multiple:
                raise ValueError(f"a pack splits evenly over the ranks that hold it: a multiple of {slice_multiple}")
        if args.pipeline_model_parallel_size != 1:
            raise NotImplementedError(
                "pear.sft does not split the model into stages yet: --pipeline-model-parallel-size 1"
            )

    @classmethod
    def from_command_line(cls) -> SFT:
        """The run of the command line: the model's own arguments come from the checkpoint it starts from."""
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--load")
        parser.add_argument("--pretrained-checkpoint")
        parser.add_argument("--sft-yarn-factor", type=float)
        known, _ = parser.parse_known_args()
        # a checkpoint names the classes of its model's config and builder: pear's model families are among those
        # Megatron-LM may import for it
        target_allowlist.add_prefix("pear.models.")
        model_config = cls.checkpoint_model_config_of(known.load, known.pretrained_checkpoint)

        defaults = {
            argument: getattr(model_config.transformer, field) for argument, field in cls.MODEL_ARGUMENTS.items()
        }
        # the positions the model reads: those it was trained on, times the factor YaRN extends them by
        transformer = model_config.transformer
        yarn_factor = known.sft_yarn_factor or getattr(transformer, "yarn_rotary_scaling_factor", None) or 1.0
        trained_positions = getattr(transformer, "yarn_original_max_position_embeddings", None)
        defaults["max_position_embeddings"] = int((trained_positions or model_config.seq_length) * yarn_factor)
        # the conversations are tokenized already: the run needs the vocabulary's size alone
        defaults["tokenizer_type"] = "NullTokenizer"
        defaults["vocab_size"] = model_config.vocab_size
        args = parse_and_validate_args(extra_args_provider=cls.add_arguments, args_defaults=defaults)

        return cls(args, model_config)

    @staticmethod
    def checkpoint_model_config_of(load: str | None, pretrained_checkpoint: str | None) -> Any:
        """The model config of the checkpoint a run starts from: the one it resumes (--load) once that exists, else
        the one it is initialized from (--pretrained-checkpoint)."""
        for path in (load, pretrained_checkpoint):
            if path is None:
                continue
            try:
                return load_model_config(path)[0]
            except ValueError:  # no checkpoint there yet: a run's first launch names where it will save
                continue
        raise ValueError("pear.sft takes its model from a checkpoint: --pretrained-checkpoint or --load")

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        group = parser.add_argument_group(title="pear sft")
        group.add_argument(
            "--sft-data", nargs="+", required=True, help="the directories of tokenized shards to train on"
        )
        group.add_argument(
            "--sft-valid-data",
            nargs="+",
            default=None,
            help="the directories of tokenized shards the validation loss is taken on, cut and packed as the training "
            "ones; with --full-validation every one of them at each evaluation (default: no validation)",
        )
        group.add_argument(
            "--sft-pack-tokens",
            type=int,
            default=None,
            help="a micro-batch is a pack of conversations of this many tokens in all, padding included (default: "
            "one conversation); a conversation is cut to it unless --sft-max-tokens is less",
        )
        group.add_argument(
            "--sft-max-tokens",
            type=int,
            default=None,
            help="a longer conversation ends with its last trained assistant turn within them (default: none is cut)",
        )
        group.add_argument(
            "--sft-min-tokens", type=int, default=None, help="shorter conversations are left out (default: none are)"
        )
        group.add_argument(
            "--sft-freeze",
            nargs="*",
            default=[],
            choices=sorted(SFT.FREEZE_FIELDS),
            help="the parts of a vision-language model that are not trained",
        )
        group.add_argument(
            "--sft-pad-multiple",
            type=int,
            default=1,
            help="a conversation is padded, without loss, to a multiple of this many tokens, and of what the run's "
            "parallelism needs: fewer distinct lengths, and the same packs under another parallelism",
        )
        group.add_argument(
            "--sft-context-parallel-stack",
            default=None,
            metavar="CLASS_PATH",
            help="the model family's layer stack for a context-parallel size above one, by the path of the function "
            "that returns its spec, for a model of Megatron-LM's stack of a pattern of layers: every rank of a "
            "context-parallel group holds an equal slice of a pack",
        )
        group.add_argument(
            "--sft-trained-logits",
            action="store_true",
            help="compute the logits and the cross entropy of the trained tokens alone: the same loss without the "
            "memory and the time of the other tokens' logits, most of a long pack's where few tokens are trained",
        )
        group.add_argument(
            "--sft-yarn-factor",
            type=float,
            default=None,
            help="read sequences up to this many times the length the model was trained on, by YaRN: as rope_type "
            "yarn with this factor does in the model's Hugging Face config (default: the checkpoint's own, if any); "
            "the trained model is to be served with the same",
        )
        group.add_argument(
            "--sft-yarn-stack",
            default=None,
            metavar="CLASS_PATH",
            help="the model family's layer stack for YaRN, by the path of the function that returns its spec for "
            "the model config, context-parallel or not, for a model of Megatron-LM's stack of a pattern of layers",
        )
        group.add_argument(
            "--sft-drop-mtp",
            action="store_true",
            help="build the model without the checkpoint's multi-token-prediction layers: they add their own loss",
        )

        return parser

    def model_config(self) -> Any:
        """The config of the checkpoint's model, with this run's parallelism, precision and frozen parts."""
        args = self.args
        config = self.checkpoint_model_config

        transformer = config.transformer
        transformer.tensor_model_parallel_size = args.tensor_model_parallel_size
        transformer.pipeline_model_parallel_size = args.pipeline_model_parallel_size
        transformer.context_parallel_size = args.context_parallel_size
        # a mixture of experts' own: the ranks an expert's weights are split over, and those the experts are
        transformer.expert_tensor_parallel_size = args.expert_tensor_parallel_size
        transformer.expert_model_parallel_size = args.expert_model_parallel_size
        if args.context_parallel_size > 1:
            # the residual stream is an equal slice of the pack per rank at every layer, and the family's own layers
            # do what crosses the ranks: Megatron-LM's own context parallelism has nothing left to convert or split
            transformer.linear_cp_layout = transformer.attention_cp_layout = "contiguous"
            if args.sft_context_parallel_stack is not None:
                config.hybrid_stack_spec = pkgutil.resolve_name(args.sft_context_parallel_stack)
            # every rank is given the whole pack: the ranks encode a share of its images each and gather their
            # embeddings, where Megatron-LM would have every rank encode them all and keep its slice's
            transformer.vision_dp_when_cp = True
        transformer.sequence_parallel = args.sequence_parallel
        dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
        transformer.params_dtype = dtype
        transformer.pipeline_dtype = dtype
        transformer.autocast_dtype = dtype
        # what Megatron-LM casts the built model to: this run's precision, not the one the checkpoint was saved in
        transformer.bf16, transformer.fp16 = bool(args.bf16), bool(args.fp16)
        # the weights come from the checkpoint
        transformer.perform_initialization = False
        # every micro-batch has its own number of trained tokens
        transformer.calculate_per_token_loss = True
        transformer.max_seq_length_per_sample = args.seq_length
        transformer.recompute_granularity = args.recompute_granularity
        transformer.recompute_method = args.recompute_method
        transformer.recompute_num_layers = args.recompute_num_layers

        if args.sft_drop_mtp:
            # the layers after the pattern's "/" are the multi-token-prediction layers
            config.hybrid_layer_pattern = config.hybrid_layer_pattern.partition("/")[0]
            transformer.mtp_num_layers = None

        if args.sft_yarn_factor is not None:
            transformer.yarn_rotary_scaling_factor = args.sft_yarn_factor
            if transformer.yarn_original_max_position_embeddings is None:
                transformer.yarn_original_max_position_embeddings = config.seq_length
        # a model family whose transformer config has no YaRN has none
        if getattr(transformer, "yarn_rotary_scaling_factor", None) is not None:
            # this run's or the checkpoint's: the family's stack with it takes the place of any other
            if args.sft_yarn_stack is None:
                raise ValueError("YaRN is the model family's own: --sft-yarn-stack")
            config.hybrid_stack_spec = pkgutil.resolve_name(args.sft_yarn_stack)

        for part in args.sft_freeze:
            field = self.FREEZE_FIELDS[part]
            if not hasattr(config, field):
                raise ValueError(f"--sft-freeze {part}: {type(config).__name__} has no {field}")
            setattr(config, field, True)

        return config

    def datasets(self, train_val_test_num_samples: Any, vp_stage: int | None = None) -> tuple:
        """The training conversations, and with --sft-valid-data the validation ones; no test split."""
        args = self.args
        train = self.conversations(args.sft_data, "training")
        valid = None
        if args.sft_valid_data is not None:
            # with --full-validation every data-parallel rank takes one of them at a time, each of them once
            valid = self.conversations(
                args.sft_valid_data, "validation", pack_multiple=parallel_state.get_data_parallel_world_size()
            )
            valid.split = Split.valid  # what Megatron-LM's data loader knows a validation set by

        return train, valid, None

    def conversations(self, shard_dirs: list[str], name: str, pack_multiple: int = 1) -> Any:
        """The conversations of the directories, cut to the run's tokens: one a sample, or with --sft-pack-tokens a
        pack of them a sample."""
        args = self.args
        max_tokens = args.sft_max_tokens
        if args.sft_pack_tokens is not None:
            # a sample is its conversation less the token the labels are shifted by, so one of a pack's tokens fits
            max_tokens = min(max_tokens or args.sft_pack_tokens, args.sft_pack_tokens)
        dataset = TokenizedConversationDataset(shard_dirs, max_tokens=max_tokens, min_tokens=args.sft_min_tokens)
        print_rank_0(f"> pear.sft: {len(dataset)} {name} conversations from {shard_dirs}")
        if args.sft_pack_tokens is None:
            return dataset

        packs = PackedConversationDataset(
            dataset,
            args.sft_pack_tokens,
            seed=args.seed,
            sequence_multiple=math.lcm(args.sft_pad_multiple, self.sequence_multiple()),
            pack_multiple=pack_multiple,
        )
        print_rank_0(
            f"> pear.sft: {len(packs)} {name} packs of {args.sft_pack_tokens} tokens, {packs.filled_fraction:.1%} of "
            "them conversations"
        )

        return packs

    def sequence_multiple(self) -> int:
        """The tokens a conversation's length is a multiple of, padding included: sequence parallelism splits what
        a rank holds evenly over the tensor-parallel ranks."""
        return self.args.tensor_model_parallel_size if self.args.sequence_parallel else 1

    def forward_step(self, data_iterator: Any, model: torch.nn.Module) -> tuple:
        """One micro-batch through the model: the per-token losses and the function that reduces them."""
        batch = next(data_iterator)
        tokens = batch["tokens"].cuda(non_blocking=True)
        labels = batch["labels"].cuda(non_blocking=True)
        loss_mask = batch["loss_mask"].cuda(non_blocking=True)
        # what a vision-language model takes for the micro-batch's images, in their tokens' order
        images = {name: batch[name][0].cuda(non_blocking=True) for name in batch if name not in self.CONVERSATION_KEYS}

        if "cu_seqlens" in batch:
            # a pack: its conversations attend to themselves alone, each from its own first position
            ends = batch["cu_seqlens"][0].cuda(non_blocking=True)
            padded_ends = batch["cu_seqlens_padded"][0].cuda(non_blocking=True)
            longest = int((padded_ends[1:] - padded_ends[:-1]).max())
            self.name_trained_tokens(model, loss_mask)
            packed_seq_params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=ends,
                cu_seqlens_kv=ends,
                cu_seqlens_q_padded=padded_ends,
                cu_seqlens_kv_padded=padded_ends,
                max_seqlen_q=longest,
                max_seqlen_kv=longest,
            )
            output = model(
                tokens, None, None, labels=labels, loss_mask=loss_mask, packed_seq_params=packed_seq_params, **images
            )

            return self.losses_and_reduction(output, loss_mask)

        # Padding follows the conversation, where no token before it attends to it, and carries no loss.
        multiple = math.lcm(self.args.sft_pad_multiple, self.sequence_multiple())
        padding = -tokens.size(1) % multiple
        if padding:
            tokens = torch.nn.functional.pad(tokens, (0, padding), value=int(tokens[0, -1]))
            labels = torch.nn.functional.pad(labels, (0, padding), value=int(labels[0, -1]))
            loss_mask = torch.nn.functional.pad(loss_mask, (0, padding), value=0.0)

        self.name_trained_tokens(model, loss_mask)
        # no position ids: a vision-language model derives its own from the tokens
        output = model(tokens, None, None, labels=labels, loss_mask=loss_mask, **images)

        return self.losses_and_reduction(output, loss_mask)

    def name_trained_tokens(self, model: torch.nn.Module, loss_mask: torch.Tensor) -> None:
        """With --sft-trained-logits, the model computes the logits of this micro-batch's trained tokens alone."""
        if not self.args.sft_trained_logits:
            return
        if self.trained_logits is None:
            self.trained_logits = TrainedLogits.of(model)
        self.trained_logits.train(loss_mask)

    def losses_and_reduction(self, output: Any, loss_mask: torch.Tensor) -> tuple:
        """The model's per-token losses and the function that reduces them. In a context-parallel group the model
        returns the losses of this rank's share of the sequence with its share of the loss mask."""
        if isinstance(output, tuple):
            output, loss_mask = output

        return output, partial(self.loss, loss_mask)

    @staticmethod
    def loss(loss_mask: torch.Tensor, output: torch.Tensor) -> tuple:
        """The summed loss of the trained tokens, their number, and both for the log."""
        losses = output.view(-1).float()
        loss_mask = loss_mask.view(-1).float()
        loss = torch.sum(losses * loss_mask)
        token_n = loss_mask.sum().clone().detach().to(torch.int)

        return loss, token_n, {"lm loss": torch.cat([loss.clone().detach().view(1), token_n.view(1)])}

    def run(self) -> None:
        config = pretrain_cfg_container_from_args(self.args, self.model_config())
        set_run_config(config)

        datasets = partial(self.datasets)
        datasets.is_distributed = True  # every rank builds its own
        pretrain(config, datasets, ModelType.encoder_or_decoder, self.forward_step)


if __name__ == "__main__":
    SFT.from_command_line().run()
