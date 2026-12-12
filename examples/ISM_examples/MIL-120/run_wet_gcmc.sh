#!/bin/bash
# CO2 (0.15 bar) + TIP4P water at 75 % RH (3184 Pa = 0.75 x 4246 Pa) in MIL-120 at 303 K:
# plain GCMC with CBMC (no TMMC bias).
#   1. rigid framework from the empty framework, 20 000 steps (water loading is slow);
#   2. flexible framework from the final state of 1: 60 cycles of 300 GC steps + 100 NPT MD steps.
#
#   MODEL=/path/uMOF-MH.model HEAD=r2scan+d4 ./run_wet_gcmc.sh
#
# Why not GC-TMMC: at 75 % RH water (40-65 molecules per cell) is a slow coordinate that changes
# while N_CO2 is sampled; the Wang-Landau histogram never became flat and the bias drifted by
# hundreds of kT (see README.md). Report the averages over the second half of each run.
set -e
cd "$(dirname "$0")"
MODEL=${MODEL:?set MODEL (MACE .model file or fairchem:<checkpoint>)}
TAG=${TAG:-$(basename "${MODEL#fairchem:}" | sed 's/\.[a-z]*$//')_rh75}
args=(--framework MIL-120.cif --framework-charges MIL-120_charges_umof_polar.npy --adsorbate CO2
      --pressure 15000 --co-adsorbate TIP4P:3184:H2O --temperature 303 --model "$MODEL"
      --unbiased --n-max 40 --seed 101)
[ -n "$HEAD" ] && args+=(--mace-head "$HEAD")
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
flames-gctmmc "${args[@]}" --mode fixed --steps 20000 --out ${TAG}_fixed | tee ${TAG}_fixed.log
flames-gctmmc "${args[@]}" --mode flex --cycles 60 --cycle-gc 300 --cycle-md 100 \
    --init-from ${TAG}_fixed/gctmmc_state.traj --out ${TAG}_flex | tee ${TAG}_flex.log
