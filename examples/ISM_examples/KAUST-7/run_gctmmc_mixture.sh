#!/bin/bash
# CO2 (40 Pa) + TIP4P water at 10 % RH (317 Pa) in KAUST-7, 298 K, classical model: GC-TMMC in
# N_CO2 with water moved by plain GC moves at its partial pressure. Every window first loads water
# at fixed N_CO2 (--eq-others), because water is a slow coordinate.
cd "$(dirname "$0")"
export NUMBA_NUM_THREADS=1
WINDOWS="0:8 7:16 15:24 23:32 31:40 39:48" OUT=gctmmc_mixture_rh10 PARALLEL=6 SEED=1 \
    ../../../scripts/run_gctmmc_windows.sh \
    --framework KAUST-7.cif --adsorbate CO2 --pressure 40 --co-adsorbate TIP4P:317:H2O --species-weight 0.5 \
    --temperature 298 --model classical --device cpu --eq-drive 2000 --eq-others 20000 \
    --steps ${STEPS:-60000} --update-every 1000 --save-every 5000 --pressures 10 40 100
