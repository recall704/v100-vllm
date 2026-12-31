# syntax=docker/dockerfile:1.7
#
# vLLM v0.32.0 for NVIDIA Tesla V100 (sm_70) built with the CUDA 12.9 toolkit.
#
# Why this differs from upstream vllm/docker/Dockerfile:
#   1. vLLM 0.32.0 only allows "7.5;8.0;..." in CUDA_SUPPORTED_ARCHS when the
#      toolkit is >= 12.8, so a 7.0 build is rejected by CMake. We add 7.0 back.
#   2. PyTorch >= 2.11 dropped Volta from cu128/cu129 wheels. torch 2.13.0 from
#      the cu126 index still ships sm_70 kernels, so torch/torchvision/torchaudio
#      and torchcodec are installed from the cu126 index while vLLM's own CUDA
#      extensions are compiled by the CUDA 12.9 nvcc.
#   3. CUDA 13 no longer compiles sm_70, so CUDA 12.9 / vLLM 0.32.0 is the last
#      upstream combination that can be rebuilt for V100.
#
# Runtime notes for V100:
#   - Use --dtype float16 (bf16 is rejected below compute capability 8.0).
#   - Attention auto-selects TRITON_ATTN; FlashAttention/FlashInfer are skipped.
#   - AWQ, FP8 and Marlin (GPTQ-Marlin, WNA16) kernels require sm_75+.

ARG CUDA_VERSION=12.9.1
ARG PYTHON_VERSION=3.12
ARG VLLM_VERSION=0.32.0
ARG VLLM_TARBALL_SHA256=bf592c132f27bbb5f65cff0bbd2ee873eae722b79c8286934fd5b5cf88b43d61
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
ARG BUILD_BASE_IMAGE=pytorch/manylinux2_28-builder:cuda12.9-78e737ad29420ffc4800e677c51e2a852caf8359

#################### BUILDER ####################
FROM ${BUILD_BASE_IMAGE} AS builder

ARG PYTHON_VERSION
ARG VLLM_VERSION
ARG VLLM_TARBALL_SHA256
ARG TORCH_INDEX_URL
ARG max_jobs=2
ARG nvcc_threads=4

ENV UV_HTTP_TIMEOUT=500 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_CACHE_DIR=/opt/uv/cache \
    UV_INSTALL_DIR=/opt/uv/bin \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/uv/bin:/usr/local/cuda/bin:${PATH} \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST=7.0 \
    VLLM_TARGET_DEVICE=cuda \
    MAX_JOBS=${max_jobs} \
    NVCC_THREADS=${nvcc_threads} \
    SETUPTOOLS_SCM_PRETEND_VERSION=${VLLM_VERSION} \
    CARGO_BUILD_JOBS=2

RUN dnf install -y --setopt=install_weak_deps=False \
        git \
        curl \
        tar \
        gzip \
        make \
        perl-core \
    && dnf clean all \
    && rm -rf /var/cache/dnf

# Create /opt/venv from the manylinux Python interpreter (same as upstream).
RUN mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" "${UV_INSTALL_DIR}" \
    && curl -LsSf https://astral.sh/uv/install.sh | sh \
    && PYV_NODOT=$(echo "${PYTHON_VERSION}" | tr -d '.') \
    && MANYLINUX_PY="/opt/python/cp${PYV_NODOT}-cp${PYV_NODOT}/bin/python${PYTHON_VERSION}" \
    && uv venv --seed /opt/venv --python "${MANYLINUX_PY}" \
    && python3 --version \
    && python3 -m pip --version

# Set after `uv venv` so the venv links back to the manylinux Python.
ENV UV_LINK_MODE=copy

WORKDIR /workspace

# Fetch vLLM v0.32.0 and patch the CUDA >= 12.8 architecture list (CMakeLists.txt:129).
RUN set -eux; \
    curl -fsSL --retry 3 -o /tmp/vllm.tar.gz \
        "https://github.com/vllm-project/vllm/archive/refs/tags/v${VLLM_VERSION}.tar.gz"; \
    echo "${VLLM_TARBALL_SHA256}  /tmp/vllm.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/vllm.tar.gz -C /workspace --strip-components=1; \
    rm -f /tmp/vllm.tar.gz; \
    sed -i 's/set(CUDA_SUPPORTED_ARCHS "7.5;8.0;8.6;8.7;8.9;9.0;10.0;10.1;10.3;12.0;12.1")/set(CUDA_SUPPORTED_ARCHS "7.0;7.5;8.0;8.6;8.7;8.9;9.0;10.0;10.1;10.3;12.0;12.1")/' CMakeLists.txt; \
    grep -qF 'set(CUDA_SUPPORTED_ARCHS "7.0;7.5;8.0;8.6;8.7;8.9;9.0;10.0;10.1;10.3;12.0;12.1")' CMakeLists.txt

# The cu129/cu13x torch wheels have no sm_70 kernels; cu126 still does.
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --python /opt/venv/bin/python3 --index-url "${TORCH_INDEX_URL}" \
        torch==2.13.0 \
        torchvision==0.28.0 \
        torchaudio==2.11.0 \
        torchcodec==0.17.0 \
    && python3 -c "import torch; a = torch.cuda.get_arch_list(); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'archs', a); assert torch.version.cuda.startswith('12.6'), torch.version.cuda; assert 'sm_70' in a, a" \
    && printf '%s\n' \
        'torch==2.13.0+cu126' \
        'torchvision==0.28.0+cu126' \
        'torchaudio==2.11.0+cu126' \
        'torchcodec==0.17.0+cu126' > /tmp/torch-constraints.txt

# Strip torch pins, drop torchcodec (not resolvable from PyPI for cu126 without
# pulling the CUDA 13 wheel), switch cu13 extras to cu12, then install deps.
RUN --mount=type=cache,target=/opt/uv/cache \
    python3 tools/use_existing_torch.py --prefix \
    && sed -i -E '/^[[:space:]]*torchcodec([[:space:]]|$)/d' requirements/cuda.txt \
    && sed -i 's/^nvidia-cutlass-dsl\[cu13\]/nvidia-cutlass-dsl/; s/^humming-kernels\[cu13\]/humming-kernels[cu12]/' requirements/cuda.txt \
    && uv pip install --python /opt/venv/bin/python3 \
        -c /tmp/torch-constraints.txt \
        -r requirements/cuda.txt \
    && uv pip install --python /opt/venv/bin/python3 \
        -c /tmp/torch-constraints.txt \
        -r requirements/build/cuda.txt

# Build the optional Rust frontend in place (setup.py then ships it as-is).
RUN --mount=type=cache,target=/root/.cargo/registry,sharing=locked \
    --mount=type=cache,target=/root/.cargo/git,sharing=locked \
    bash tools/build_rust.sh

# Build the vLLM wheel for sm_70 only.
RUN --mount=type=cache,target=/opt/uv/cache \
    --mount=type=cache,target=/root/.cache/ccache \
    python3 setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp38 \
    && ls -lh dist

# Install the wheel into the build venv and verify sm_70 cubins are present.
RUN set -eux; \
    uv pip install --python /opt/venv/bin/python3 --no-deps dist/*.whl; \
    SITE=$(python3 -c "import sysconfig; print(sysconfig.get_path('platlib'))"); \
    SO=$(ls "$SITE"/vllm/_C_stable_libtorch*.so | head -n 1); \
    CUOBJDUMP=$(command -v cuobjdump || echo /usr/local/cuda/bin/cuobjdump); \
    echo "Checking sm_70 cubins in ${SO}"; \
    "$CUOBJDUMP" --list-elf "${SO}" | grep -q 'sm_70'; \
    "$CUOBJDUMP" --list-elf "${SO}" | grep -oE 'sm_[0-9]+' | sort -u

#################### RUNTIME ####################
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04 AS runtime

ARG CUDA_VERSION
ARG VLLM_VERSION
ARG TORCH_INDEX_URL

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-venv \
        python3-dev \
        curl \
        ca-certificates \
        ffmpeg \
        libsm6 \
        libxext6 \
        libgl1 \
        libnuma-dev \
        numactl \
        libibverbs-dev \
    && rm -rf /var/lib/apt/lists/*

# CUDA 12.9 runtime + compiler bits for Triton/JIT at runtime (matches upstream).
RUN CUDA_VERSION_DASH=$(echo "${CUDA_VERSION}" | cut -d. -f1,2 | tr '.' '-') \
    && apt-get update -y \
    && apt-get install -y --no-install-recommends --allow-change-held-packages \
        cuda-nvcc-${CUDA_VERSION_DASH} \
        cuda-cudart-${CUDA_VERSION_DASH} \
        cuda-nvrtc-${CUDA_VERSION_DASH} \
        cuda-nvrtc-dev-${CUDA_VERSION_DASH} \
        cuda-cuobjdump-${CUDA_VERSION_DASH} \
        libcurand-dev-${CUDA_VERSION_DASH} \
        libcublas-dev-${CUDA_VERSION_DASH} \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/usr/local/cuda/bin:${PATH} \
    CUDA_HOME=/usr/local/cuda \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
    UV_HTTP_TIMEOUT=500 \
    UV_INDEX_STRATEGY=unsafe-best-match \
    UV_LINK_MODE=copy \
    VLLM_USAGE_SOURCE=production-docker-image

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir uv

COPY --from=builder /tmp/torch-constraints.txt /tmp/torch-constraints.txt

RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --python /opt/venv/bin/python3 --index-url "${TORCH_INDEX_URL}" \
        torch==2.13.0 \
        torchvision==0.28.0 \
        torchaudio==2.11.0 \
        torchcodec==0.17.0 \
    && python3 -c "import torch; a = torch.cuda.get_arch_list(); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'archs', a); assert torch.version.cuda.startswith('12.6'), torch.version.cuda; assert 'sm_70' in a, a"

# requirements were already stripped of torch pins and cu13 extras in builder.
COPY --from=builder /workspace/requirements /tmp/requirements
RUN --mount=type=cache,target=/opt/uv/cache \
    uv pip install --python /opt/venv/bin/python3 \
        -c /tmp/torch-constraints.txt \
        -r /tmp/requirements/cuda.txt \
    && rm -rf /tmp/requirements

COPY --from=builder /workspace/dist/ /tmp/dist/
RUN set -eux; \
    uv pip install --python /opt/venv/bin/python3 --no-deps /tmp/dist/*.whl; \
    rm -rf /tmp/dist /tmp/torch-constraints.txt; \
    SITE=$(python3 -c "import sysconfig; print(sysconfig.get_path('platlib'))"); \
    SO=$(ls "$SITE"/vllm/_C_stable_libtorch*.so | head -n 1); \
    CUOBJDUMP=$(command -v cuobjdump || echo /usr/local/cuda/bin/cuobjdump); \
    "$CUOBJDUMP" --list-elf "${SO}" | grep -q 'sm_70'; \
    echo "vLLM sm_70 extension verified"

# tini (statically linked, x86-64, v0.19.0) as PID 1: forwards signals and
# reaps zombies. Copied from the build context so no apt source is needed.
COPY tini /usr/bin/tini
RUN chmod 0755 /usr/bin/tini && tini --version

ARG VLLM_VERSION
LABEL org.opencontainers.image.title="v100-vllm" \
      org.opencontainers.image.version="${VLLM_VERSION}" \
      ai.vllm.version="${VLLM_VERSION}" \
      ai.vllm.cuda="12.9" \
      ai.vllm.gpu-arch="sm_70"

EXPOSE 8000
# ENTRYPOINT is tini only, with no default vllm command; pass the full command
# at runtime, e.g. `docker run ... <image> vllm serve --model xxx --port 8000`.
ENTRYPOINT ["tini", "--"]
