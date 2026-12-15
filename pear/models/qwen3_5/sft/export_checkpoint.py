"""A checkpoint of a pear.sft run of a Qwen3.5 model as a Hugging Face model: its weights in safetensors under the
Hugging Face model's names, beside the config, the tokenizer and the chat template of the model the run started from.
The model is the checkpoint's own, so a run without the multi-token-prediction layer exports none. One process on one
GPU, with Megatron-LM's checkout on the path, whatever the parallelism of the run that saved the checkpoint:
  python -m pear.models.qwen3_5.sft.export_checkpoint --checkpoint <run dir>/ckpt \
    --model <Hugging Face model dir> --output <export dir>
"""

from __future__ import annotations

import argparse
import os

import torch
from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.checkpoint import temporary_distributed_context
from megatron.bridge.models.qwen_vl.modeling_qwen35.hybrid_model import qwen35_vl_hybrid_stack_spec
from megatron.core import parallel_state
from megatron.training.config.instantiate_utils import target_allowlist

# the precision the family's models are published in
WEIGHT_DTYPE = torch.bfloat16


def export_checkpoint(checkpoint_dir: str, model_dir: str, output_dir: str) -> None:
    """Writes the model of the Megatron-LM checkpoint in ``checkpoint_dir``, a run's directory of checkpoints (its
    last one) or one of them, to ``output_dir``, which holds nothing yet, as a Hugging Face model like the one in
    ``model_dir``."""
    if os.path.isdir(output_dir) and os.listdir(output_dir):
        raise FileExistsError(f"{output_dir} is not empty")
    # a run's checkpoint names the layers pear gave its model: those are among what Megatron-LM may import for it
    target_allowlist.add_prefix("pear.models.")
    torch.cuda.set_device(0)
    with temporary_distributed_context(backend="nccl"):
        # one rank holds the whole model
        parallel_state.initialize_model_parallel()
        bridge = AutoBridge.from_hf_pretrained(model_dir, torch_dtype=WEIGHT_DTYPE)
        # the reference model's files and names, with the config of the model the checkpoint holds
        bridge.hf_pretrained.config = AutoBridge.from_auto_config(checkpoint_dir, model_dir).hf_pretrained
        model = bridge.load_megatron_model(
            checkpoint_dir,
            # the weights are those of the run, whose ranks' shares of them and of a sequence this one rank has
            # whole, in Megatron-LM's own layers of the family: the ones it knows the Hugging Face names of, with
            # the weights of the layers pear.sft ran in their place
            mp_overrides={
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "context_parallel_size": 1,
                "sequence_parallel": False,
                "hybrid_stack_spec": qwen35_vl_hybrid_stack_spec,
            },
            wrap_with_ddp=False,
        )
        bridge.save_hf_pretrained(model, output_dir, strict=True, distributed_save=True, weight_dtype=WEIGHT_DTYPE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="a run's directory of checkpoints, or one checkpoint")
    parser.add_argument("--model", required=True, help="the Hugging Face model directory the run started from")
    parser.add_argument("--output", required=True, help="the directory the Hugging Face model is written to")
    arguments = parser.parse_args()
    export_checkpoint(arguments.checkpoint, arguments.model, arguments.output)
