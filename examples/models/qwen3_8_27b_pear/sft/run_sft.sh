#!/usr/bin/env bash
# SFT of Qwen3.8-27B on tokenized conversations (pear/sft/preprocess.py) with Megatron-LM's training loop: text and
# the images the conversations hold, the vision tower frozen, the model without its multi-token-prediction layer, each
# micro-batch a pack of conversations of PACK_TOKENS tokens. Each node is one tensor-parallel group of its GPUs; the
# nodes are data parallel, or with CONTEXT_PARALLEL above one that many nodes hold a pack together, each an equal
# slice of it (pear/models/qwen3_5/sft/context_parallel.py), and those groups of nodes are data parallel.
# Run it once on every node of a GPU allocation, inside the SFT image
# (scripts/install/megatron/build_in_container.sh), with the same variables but NODE_RANK; an existing RUN resumes
# from its last checkpoint:
#   NODE_RANK=<this node's place, 0 the first> NNODES=<nodes> MASTER_ADDR=<the first node> \
#     MEGATRON_SRC=<Megatron-LM checkout> CHECKPOINT=<the model as a Megatron checkpoint> DATA="<shard dirs>" \
#     RUN=<run dir> STEPS=<steps> [VALID_DATA="<shard dirs>" EVAL_EVERY=<steps>] \
#     bash examples/models/qwen3_8_27b_pear/sft/run_sft.sh
# Extra arguments are Megatron-LM's. A finished run's last checkpoint as a Hugging Face model, with MEGATRON_SRC and
# this repository on PYTHONPATH:
#   python -m pear.models.qwen3_5.sft.export_checkpoint --checkpoint <run dir>/ckpt \
#     --model <the Hugging Face model CHECKPOINT was imported from> --output <export dir>
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd -P)

# ---- user-adjustable ----
# the Megatron-LM checkout, at the commit of 3rdparty/Megatron-LM/UPSTREAM with its patches
MEGATRON_SRC=${MEGATRON_SRC:?the Megatron-LM checkout}
# the model as a Megatron checkpoint: the Hugging Face model imported with Megatron-LM's
# examples/bridge/conversion/run_conversion.py
CHECKPOINT=${CHECKPOINT:?the model as a Megatron checkpoint}
# the directories of tokenized shards, separated by spaces
DATA=${DATA:?the directories of tokenized shards}
# the directories of tokenized shards the validation loss is taken on, separated by spaces: every pack of them every
# EVAL_EVERY steps and at the run's end; empty: no validation
VALID_DATA=${VALID_DATA:-}
RUN=${RUN:?the run directory}
STEPS=${STEPS:?the steps the run takes in all}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-$(hostname)}
MASTER_PORT=${MASTER_PORT:-29500}
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
# the nodes that hold a pack together, a divisor of the nodes: each holds an equal slice of the pack, so a pack takes
# that many times the tokens in a GPU's memory; above one it needs the Megatron-LM patches
CONTEXT_PARALLEL=${CONTEXT_PARALLEL:-1}
# the tokens of a micro-batch: a longer conversation ends with its last trained turn within them
PACK_TOKENS=${PACK_TOKENS:-65536}
# packs per step, a multiple of the groups of nodes that hold a pack: each takes as many
BATCH=${BATCH:-$((4 * NNODES / CONTEXT_PARALLEL))}
# the peak learning rate, after WARMUP_STEPS on a cosine down to a tenth of it
LR=${LR:-1e-5}
MIN_LR=${MIN_LR:-1e-6}
WARMUP_STEPS=${WARMUP_STEPS:-$((STEPS * 3 / 100 + 1))}
EVAL_EVERY=${EVAL_EVERY:-$STEPS}
# a checkpoint every so many steps, the model with its optimizer state: the last one is kept, and the run's last
SAVE_EVERY=${SAVE_EVERY:-$STEPS}
# the steps between the checkpoints that stay: none before the run's last, in whole checkpoint intervals as
# Megatron-LM requires
RETAIN_EVERY=$(((STEPS + SAVE_EVERY - 1) / SAVE_EVERY * SAVE_EVERY))
# minutes after which the run saves a checkpoint and ends, to resume in an allocation after this one; empty: none
EXIT_MINUTES=${EXIT_MINUTES:-}
# the Weights & Biases project the run reports to beside its TensorBoard files (WANDB_API_KEY in the environment),
# under the name of the run directory unless WANDB_NAME gives another; empty: TensorBoard alone
WANDB_PROJECT=${WANDB_PROJECT:-}
WANDB_ENTITY=${WANDB_ENTITY:-}
WANDB_NAME=${WANDB_NAME:-$(basename "$RUN")}
# ---- end user-adjustable ----

EXIT_ARGS=()
if [ -n "$EXIT_MINUTES" ]; then
  EXIT_ARGS=(--exit-duration-in-mins "$EXIT_MINUTES")
fi

# a run of one name is one Weights & Biases run, which every launch of it resumes
WANDB_ARGS=()
if [ -n "$WANDB_PROJECT" ]; then
  WANDB_ARGS=(--wandb-project "$WANDB_PROJECT" --wandb-exp-name "$WANDB_NAME" --wandb-save-dir "$RUN/wandb")
  if [ -n "$WANDB_ENTITY" ]; then
    WANDB_ARGS+=(--wandb-entity "$WANDB_ENTITY")
  fi
fi

# the directories, one word each, whatever blanks or line ends are between them
read -r -d '' -a SHARD_DIRS <<< "$DATA" || true
DATA_ARGS=(
  --sft-data "${SHARD_DIRS[@]}"
  --sft-pack-tokens "$PACK_TOKENS"
  --seq-length "$PACK_TOKENS"
  --dataloader-type cyclic
  --num-workers 4
)

# no validation, or the whole validation set at a time
EVAL_ARGS=(--eval-iters 0 --eval-interval "$((STEPS + 1))")
if [ -n "$VALID_DATA" ]; then
  read -r -d '' -a VALID_DIRS <<< "$VALID_DATA" || true
  EVAL_ARGS=(
    --sft-valid-data "${VALID_DIRS[@]}"
    --full-validation
    # as a list of one validation set: Megatron-LM's evaluation takes the steps of a full validation from a list
    --multiple-validation-sets
    --validation-set-names heldout
    --eval-interval "$EVAL_EVERY"
    # a pack at a time for every group of nodes that holds one: each pack once
    --eval-global-batch-size "$((NNODES / CONTEXT_PARALLEL))"
    --eval-micro-batch-size 1
    # what an evaluation allocated goes back to the GPU before training goes on
    --eval-empty-cuda-cache
  )
fi

MODEL_ARGS=(
  --pretrained-checkpoint "$CHECKPOINT"
  --sft-freeze vision_model vision_projection
  --sft-drop-mtp
  --bf16
  # a node's GPUs hold a quarter of the model each and split every sequence between them
  --tensor-model-parallel-size "$GPUS_PER_NODE"
  --sequence-parallel
  --context-parallel-size "$CONTEXT_PARALLEL"
  --sft-context-parallel-stack pear.models.qwen3_5.sft.context_parallel.stack_spec
  # every layer's activations are computed again in the backward pass
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
)

OPTIMIZER_ARGS=(
  --micro-batch-size 1
  --global-batch-size "$BATCH"
  --train-iters "$STEPS"
  --lr "$LR"
  --min-lr "$MIN_LR"
  --lr-decay-style cosine
  --lr-warmup-iters "$WARMUP_STEPS"
  --weight-decay 0.1
  --clip-grad 1.0
  --adam-beta1 0.9
  --adam-beta2 0.95
  --use-distributed-optimizer
  # every pack has its own number of trained tokens
  --calculate-per-token-loss
)

RUN_ARGS=(
  --load "$RUN/ckpt"
  --save "$RUN/ckpt"
  --save-interval "$SAVE_EVERY"
  --save-retain-interval "$RETAIN_EVERY"
  "${EXIT_ARGS[@]}"
  --log-interval 1
  "${EVAL_ARGS[@]}"
  --tensorboard-dir "$RUN/tensorboard"
  "${WANDB_ARGS[@]}"
)

# ---- launch ----
mkdir -p "$RUN"
export PYTHONPATH=$MEGATRON_SRC:$ROOT${PYTHONPATH:+:$PYTHONPATH}
# Megatron-LM's image sets it (docker/Dockerfile.ci.dev): torch's earlier NCCL backend
export TORCH_DIST_USE_NCCL2=0
export TOKENIZERS_PARALLELISM=false
python -m torch.distributed.run \
  --nnodes="$NNODES" --nproc-per-node="$GPUS_PER_NODE" --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  --module pear.sft.main \
  "${DATA_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${RUN_ARGS[@]}" \
  "$@"
