"""A Hugging Face Qwen4 model as the Megatron-LM checkpoint a pear.sft run starts from: its weights under a
Qwen4Model's names, with the model's Qwen4ModelConfig beside them. One process on one GPU, with Megatron-LM's
checkout on the path; a run of any tensor parallel size reads its ranks' parts from the checkpoint:
  python -m pear.models.qwen4.sft.import_checkpoint --model <Hugging Face model dir> --output <checkpoint dir>
"""

from __future__ import annotations

import argparse

from megatron.bridge.models.conversion.checkpoint import save_megatron_model, temporary_distributed_context
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection

from pear.models.qwen4.sft.builder import Qwen4ModelBuilder, Qwen4ModelConfig
from pear.models.qwen4.sft.weights import HuggingFaceWeights, SafetensorsDirectory


def import_checkpoint(model_dir: str, output_dir: str) -> None:
    """Writes the Megatron-LM checkpoint of the Hugging Face Qwen4 model in ``model_dir`` to ``output_dir``, which
    has none yet."""
    with temporary_distributed_context():
        # one rank holds the whole model
        parallel_state.initialize_model_parallel()
        config = Qwen4ModelConfig.from_hugging_face(model_dir)
        model = Qwen4ModelBuilder(config).build_model(ProcessGroupCollection.use_mpu_process_groups())
        model = model.to(config.transformer.params_dtype).cuda()
        tensors = SafetensorsDirectory(model_dir)
        HuggingFaceWeights(model, tensors.keys()).load(tensors)
        save_megatron_model([model], output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the Hugging Face Qwen4 model directory")
    parser.add_argument("--output", required=True, help="the directory the Megatron-LM checkpoint is written to")
    arguments = parser.parse_args()
    import_checkpoint(arguments.model, arguments.output)
