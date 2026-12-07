#!/bin/bash
# Install flames with MACE *and* UMA (fairchem) models in ONE environment (the active python).
#
#   conda create -n flames python=3.12 -y && conda activate flames && scripts/install_shared_env.sh
#   python3.12 -m venv ~/venvs/flames && . ~/venvs/flames/bin/activate && scripts/install_shared_env.sh
#
# mace-torch pins e3nn==0.4.4 and fairchem-core needs e3nn>=0.5 (and a specific torch), so pip cannot
# install both in one go. MACE runs with e3nn 0.6: old checkpoints are rebuilt on load by
# flames.calculators.e3nn_compat with bit-identical energies, forces and charges (tests/test_mlff_models.py).
# Steps: flames[uma,mace-deps,charges,...] (torch as required by fairchem) -> mace-torch --no-deps
# -> graph_longrange --no-deps.
# Tested: fairchem-core 2.21 + torch 2.8 (cu128) and fairchem-core 2.23 + torch 2.13 (cu130), e3nn 0.6.
#
# Environment: TORCH_INDEX_URL (optional: reinstall the same torch version from this index, e.g.
# https://download.pytorch.org/whl/cu128 for drivers older than CUDA 13, .../whl/cpu for CPU only),
# FAIRCHEM_VERSION (e.g. 2.21.0 to pin fairchem-core and with it torch),
# EXTRAS (more flames extras, e.g. "test,notebooks"), EDITABLE=0 (non-editable install, e.g. Docker),
# POLAR=0 (skip graph_longrange, needed by uMOF-POLAR), MACE_VERSION (default 0.3.16).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
TORCH_INDEX_URL=${TORCH_INDEX_URL:-}
MACE_VERSION=${MACE_VERSION:-0.3.16}
GRAPH_LONGRANGE=${GRAPH_LONGRANGE:-git+https://github.com/WillBaldwin0/graph_electrostatics@1fd8c45}
extras="uma,mace-deps,charges${EXTRAS:+,$EXTRAS}"
target="."
[ "${EDITABLE:-1}" = "1" ] && target="-e ."

echo "== flames[$extras]${FAIRCHEM_VERSION:+, fairchem-core==$FAIRCHEM_VERSION}"
$PY -m pip install $target"[$extras]" ${FAIRCHEM_VERSION:+"fairchem-core==$FAIRCHEM_VERSION"}
if [ -n "$TORCH_INDEX_URL" ]; then
    tv=$($PY -c "import torch; print(torch.__version__.split('+')[0])")
    echo "== torch $tv from $TORCH_INDEX_URL"
    $PY -m pip install --force-reinstall "torch==$tv" --index-url "$TORCH_INDEX_URL"
fi
echo "== mace-torch $MACE_VERSION without its e3nn==0.4.4 pin"
$PY -m pip install --no-deps "mace-torch==$MACE_VERSION"
if [ "${POLAR:-1}" = "1" ]; then
    echo "== graph_longrange 0.4.0 (uMOF-POLAR), without its e3nn pin"
    $PY -m pip install --no-deps "$GRAPH_LONGRANGE"
fi
echo "== check"
$PY -m pip check 2>&1 | grep -vE "requires e3nn==0.4.4|has requirement e3nn==0.4.4" || true
$PY -m flames.check_install --quick --require mace,uma
