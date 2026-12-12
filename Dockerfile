# flames with MACE (uMOF-MH / uMOF-POLAR) and UMA (fairchem) models in one environment, PACMAN-charge
# and CUDA (PyTorch wheels bundle the CUDA runtime; the host needs an NVIDIA driver and the NVIDIA
# container toolkit for --gpus).
#
#   docker build -t flames .
#   docker run --rm --gpus all flames                                   # flames-check
#   docker run --rm --gpus all -v $PWD:/work -v /path/to/models:/models:ro flames \
#       flames-gctmmc --framework MIL-120.cif --model uMOF-MH ...       # model looked up in /models
#
# /models is meant to be mounted read-only; models are found there and one directory level below
# (e.g. -v .../umof/models:/models/umof:ro -v .../uma/models:/models/uma:ro).
# Build arguments: TORCH_INDEX_URL (empty: torch from PyPI as required by fairchem, CUDA 13 wheels that need
# a driver >= 580; https://download.pytorch.org/whl/cu128 for older drivers, .../whl/cpu for a CPU image),
# FAIRCHEM_VERSION (pin fairchem-core and with it torch), EXTRAS (additional pip extras of flames).
FROM python:3.12-slim

ARG TORCH_INDEX_URL=
ARG EXTRAS=test
ARG FAIRCHEM_VERSION=

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    FLAMES_MODEL_DIR=/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/flames
COPY pyproject.toml README.md LICENSE ./
COPY flames ./flames
COPY scripts ./scripts
COPY tests ./tests
# flames[uma,mace-deps,charges] (+ torch) -> mace-torch and graph_longrange without the e3nn pin
RUN EDITABLE=0 TORCH_INDEX_URL="${TORCH_INDEX_URL}" EXTRAS="${EXTRAS}" FAIRCHEM_VERSION="${FAIRCHEM_VERSION}" \
    scripts/install_shared_env.sh
# (the C++ compiler stays: torch inductor / Triton kernels of fairchem and MACE compile at run time)

# PACMAN-charge downloads its model files (GitHub) on first import: do it at build time, with retries
RUN for i in 1 2 3 4 5 6; do \
        python -c "from flames.charges import _import_pacman; _import_pacman()" > /dev/null && break; \
        echo "PACMAN model download failed (attempt $i), retrying"; sleep 15; \
    done \
    && python -c "from flames.charges import _import_pacman; _import_pacman()"

# /models: MLFF checkpoints, mounted read-only (-v /path/to/models:/models:ro); /work: inputs/outputs
RUN mkdir -p /models /work
WORKDIR /work
CMD ["flames-check"]
