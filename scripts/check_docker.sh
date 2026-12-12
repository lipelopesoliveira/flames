#!/bin/bash
# Build the Docker image and check it: flames-check, the test suite, a short GC-TMMC run with the
# command-line driver, and (if a GPU is visible) CUDA from inside the container.
#
#   scripts/check_docker.sh                  # builds flames:latest
#   IMAGE=flames:test BUILD=0 scripts/check_docker.sh   # check an existing image
#   MODELS="/usr/local/share/umof/models:umof /usr/local/share/uma/models:uma" scripts/check_docker.sh
#       # also mount model directories read-only under /models and test uMOF / UMA inside the image
set -euo pipefail
IMAGE=${IMAGE:-flames:latest}
cd "$(dirname "$0")/.."
if [ "${BUILD:-1}" = "1" ]; then
    docker build -t "$IMAGE" ${BUILD_ARGS:-} .
fi
GPU=()
if command -v nvidia-smi > /dev/null && docker info 2> /dev/null | grep -q nvidia; then GPU=(--gpus all); fi
MOUNTS=()
for m in ${MODELS:-}; do MOUNTS+=(-v "${m%%:*}:/models/${m##*:}:ro"); done
run() { docker run --rm "${GPU[@]}" "${MOUNTS[@]}" "$IMAGE" "$@"; }
echo "== flames-check (inside the image)"
run flames-check --require charges,mace,uma
echo "== pytest (inside the image, CPU)"
docker run --rm -e CUDA_VISIBLE_DEVICES= "${MOUNTS[@]}" -w /opt/flames "$IMAGE" \
    python -m pytest -q -p no:cacheprovider -rs tests
if [ ${#MOUNTS[@]} -gt 0 ]; then
    echo "== /models is read-only"
    first=${MODELS%% *}; sub=/models/${first##*:}
    run bash -c "touch $sub/.write_test 2>/dev/null && { echo '  $sub is writable'; exit 1; } || echo '  [ok] $sub is read-only'"
fi
echo "== flames-gctmmc on MgMOF-74 (tests/mofs, classical, 300 steps)"
run bash -c "cd /tmp && flames-gctmmc --framework /opt/flames/tests/mofs/MgMOF-74.cif \
    --adsorbate CO2 --pressure 40 --temperature 298 --model classical --device cpu --n-max 6 \
    --steps 300 --cbmc-k1 50 --cbmc-k2 10 --wl-lnf-initial 0 --out run | grep -v 'GCMC Step' | tail -3"
if [ ${#GPU[@]} -gt 0 ]; then
    echo "== CUDA inside the container"
    run python -c "import torch; assert torch.cuda.is_available(); print('  [ok]', torch.cuda.get_device_name(0))"
fi
echo "Docker image $IMAGE OK"
