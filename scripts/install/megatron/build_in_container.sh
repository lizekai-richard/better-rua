#!/usr/bin/env bash
# The SFT environment: Megatron-LM's dependencies (Transformer Engine from source, the Gated DeltaNet kernels, the
# Hugging Face conversion's) in /opt/venv of Megatron-LM's base image, the image docker/.ngc_version.dev of the checkout
# names. Run it as root inside that image and save the container as the image the SFT recipes run in; Megatron-LM
# itself is not installed: the recipes put its checkout on PYTHONPATH. With Slurm and Pyxis:
#   srun --container-image=<base image> --container-save=<image to write> --container-mounts=<dir>:<dir> \
#     --no-container-mount-home --container-remap-root \
#     env MEGATRON_SRC=<Megatron-LM checkout> UV_CACHE_DIR=<a cache directory> bash <this file>
# The steps are those of the checkout's docker/Dockerfile.ci.dev (stage main) that a dense Qwen3.5 model's training
# and conversion use. Left out: what only mixture-of-experts models use (cuBLAS's grouped GEMM fix, MoK, DeepEP, the
# NCCL EP headers, nccl_m2n), mamba-ssm (no Mamba layer) and flash_mla.
#   NVTE_CUDA_ARCHS=<list>: the GPU targets Transformer Engine compiles for (100: Blackwell, which a GB300 runs)
#   MAX_JOBS=<n>: the parallel compile jobs of every source build
set -euxo pipefail

MEGATRON_SRC=${MEGATRON_SRC:?the Megatron-LM checkout}
UV_VERSION=0.7.2 # docker/Dockerfile.ci.dev's, with its checksums
case "$(uname -m)" in
  x86_64) UV_SHA256=cfaab1b5166a6439ff66f020333d3a12bbdf622deee3b510718283e8f06c9de7 ;;
  aarch64) UV_SHA256=2872fdf4785666575d129ba90590c44e6508e22584735f3e7e8a30d773dfc3db ;;
  *)
    echo "unsupported machine $(uname -m)"
    exit 1
    ;;
esac
BUILD_DIR=/opt/megatron-build # the project files uv resolves, as the Dockerfile copies them
PATCHES_DIR=$MEGATRON_SRC/docker/patches

export PIP_CONSTRAINT=""
export DEBIAN_FRONTEND=noninteractive
export UV_PROJECT_ENVIRONMENT=/opt/venv
export VIRTUAL_ENV=$UV_PROJECT_ENVIRONMENT
export PATH=$UV_PROJECT_ENVIRONMENT/bin:/usr/local/bin:$PATH
export UV_LINK_MODE=copy
export NVTE_BUILD_NUM_PHILOX_ROUNDS=3
export NVTE_CUDA_ARCHS=${NVTE_CUDA_ARCHS:-100}
export MAX_JOBS=${MAX_JOBS:-32}

# ---- uv ----
UV_ARCHIVE=uv-$(uname -m)-unknown-linux-gnu.tar.gz
curl -fLSs -o "/tmp/$UV_ARCHIVE" "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_ARCHIVE"
echo "$UV_SHA256  /tmp/$UV_ARCHIVE" | sha256sum -c -
tar -xzf "/tmp/$UV_ARCHIVE" -C /tmp
install -m 0755 "/tmp/${UV_ARCHIVE%.tar.gz}/uv" "/tmp/${UV_ARCHIVE%.tar.gz}/uvx" /usr/local/bin/
rm -rf "/tmp/$UV_ARCHIVE" "/tmp/${UV_ARCHIVE%.tar.gz}"

# ---- the locked dependencies ----
mkdir -p "$BUILD_DIR/megatron/core"
cp "$MEGATRON_SRC/pyproject.toml" "$MEGATRON_SRC/uv.lock" "$BUILD_DIR/"
cp "$MEGATRON_SRC/megatron/core/__init__.py" "$MEGATRON_SRC/megatron/core/package_info.py" "$BUILD_DIR/megatron/core/"
cd "$BUILD_DIR"
NVCC=${CUDA_HOME:-/usr/local/cuda}/bin/nvcc
TMS_CUDA_MAJOR=$("$NVCC" --version | sed -n 's/.*release \([0-9][0-9]*\).*/\1/p' | head -1)
test -n "$TMS_CUDA_MAJOR"
export TMS_CUDA_MAJOR
# torch, torchvision and triton stay the base image's: the environment sees the image's packages
uv venv "$UV_PROJECT_ENVIRONMENT" --system-site-packages
uv sync --only-group build
# one install at a time: the CUTLASS base and the CUDA wheels' payloads overlap
UV_CONCURRENT_INSTALLS=1 uv sync -v \
  --extra dev --extra inference --extra mlm --extra ssm --extra te --extra bridge --link-mode copy --locked \
  --no-install-project \
  --no-install-package torch \
  --no-install-package torchvision \
  --no-install-package triton \
  --no-install-package mamba-ssm \
  --no-install-package transformer-engine-cu12 \
  --no-install-package nvidia-cublas-cu12 \
  --no-install-package nvidia-cuda-cupti-cu12 \
  --no-install-package nvidia-cuda-nvrtc-cu12 \
  --no-install-package nvidia-cuda-runtime-cu12 \
  --no-install-package nvidia-cudnn-cu12 \
  --no-install-package nvidia-cufft-cu12 \
  --no-install-package nvidia-cufile-cu12 \
  --no-install-package nvidia-curand-cu12 \
  --no-install-package nvidia-cusolver-cu12 \
  --no-install-package nvidia-cusparse-cu12 \
  --no-install-package nvidia-cusparselt-cu12 \
  --no-install-package nvidia-nccl-cu12

# ---- the Dockerfile's fixes of what was installed ----
# the base image's FlashAttention-4 would shadow the locked wheel's CuTe code
BASE_PYTHON=$(python -c 'import sys; print(sys._base_executable)')
uv --no-config pip uninstall --python "$BASE_PYTHON" --break-system-packages flash-attn-4
SITE_PACKAGES=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
patch --batch --forward --fuzz=0 -d "$SITE_PACKAGES" -p1 < "$PATCHES_DIR/te-grouped-linear-fsdp.patch"
# FLA lists an autotune key Triton 3.9 rejects at import
patch --batch --forward --fuzz=0 -d "$SITE_PACKAGES" -p1 < "$PATCHES_DIR/fla-triton-autotune.patch"
# Triton 3.9 removed the block pointers the FLA and GDP kernels use
TRITON_LANGUAGE_DIR=$(python -c 'import pathlib, triton.language; print(pathlib.Path(triton.language.__file__).parent)')
install -m 0644 "$MEGATRON_SRC/docker/common/triton_block_ptr_compat.py" \
  "$TRITON_LANGUAGE_DIR/_megatron_block_ptr_compat.py"
printf '\nfrom . import _megatron_block_ptr_compat\n' >> "$TRITON_LANGUAGE_DIR/__init__.py"

# ---- what the build made ----
mkdir -p /opt/pear-sft-build-info
git -C "$MEGATRON_SRC" rev-parse HEAD > /opt/pear-sft-build-info/megatron_commit
uv pip freeze > /opt/pear-sft-build-info/freeze.txt
python - << 'PY'
from importlib.metadata import version

import triton.language as tl
from fla.ops.cp.chunk_delta_h import merge_fwd_bwd_kernel  # noqa: F401

assert callable(tl.advance)
for package in ("torch", "transformer_engine", "transformers", "flash-linear-attention", "flash-attn-4", "triton"):
    print(package, version(package))
PY
echo "the SFT environment is built"
