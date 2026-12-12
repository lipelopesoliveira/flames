#!/bin/bash
# Check a Python installation of flames: flames-check, then the test suite (CPU only).
#
#   scripts/check_install.sh                 # in the active environment
#   PYTHON=/path/to/env/bin/python scripts/check_install.sh
#   QUICK=1 scripts/check_install.sh         # skip the slow tests
set -euo pipefail
PY=${PYTHON:-python}
cd "$(dirname "$0")/.."
echo "== flames-check"
$PY -m flames.check_install ${REQUIRE:+--require "$REQUIRE"}
echo "== command-line entry points"
for cmd in flames-gctmmc flames-gctmmc-merge flames-check; do
    "$(dirname "$($PY -c 'import sys; print(sys.executable)')")/$cmd" --help > /dev/null && echo "  [ok] $cmd"
done
echo "== pytest"
CUDA_VISIBLE_DEVICES="" $PY -m pytest -q -p no:cacheprovider tests ${QUICK:+-m "not slow"}
echo "installation OK"
