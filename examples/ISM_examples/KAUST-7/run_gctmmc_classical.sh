#!/bin/bash
# GC-TMMC isotherm of CO2 in KAUST-7 at 298 K (classical UFF/TraPPE): 8 overlapping windows over
# N = 0..60 (3x3x4 cell), 8 in parallel on the CPU (~3 min), merged at the end.
# Reference fugacity 40 Pa; the merged isotherm is reweighted to every --pressures value.
cd "$(dirname "$0")"
export NUMBA_NUM_THREADS=1
WINDOWS="0:9 8:17 16:25 24:33 32:41 40:49 48:55 54:60" OUT=gctmmc_classical PARALLEL=8 SEED=1 \
    ../../../scripts/run_gctmmc_windows.sh \
    --framework KAUST-7.cif --adsorbate CO2 --pressure 40 --temperature 298 --model classical --device cpu \
    --eq-drive 2000 --steps ${STEPS:-60000} --wl-lnf-final 0.0625 --update-every 1000 --save-every 5000 \
    --pressures 1 5 10 20 30 40 60 100
