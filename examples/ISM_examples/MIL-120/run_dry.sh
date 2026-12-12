#!/bin/bash
# Dry CO2 in MIL-120 at 303 K and 0.15 bar: GC-TMMC in 6 overlapping windows (N = 0..30), rigid
# (fixed) or flexible framework (32 cycles of 250 GC-TMMC steps + 100 NPT MD steps).
#
#   MODEL=/path/uMOF-MH.model HEAD=r2scan+d4 MODE=fixed ./run_dry.sh
#   MODEL=fairchem:/path/uma-s-1p2.pt MODE=flex ./run_dry.sh        # UMA (fairchem env)
#
# The CBMC bias uses the uMOF-POLAR charges (the CIF has none); without --framework-charges
# flames would use PACMAN DDEC6 charges instead.
set -e
cd "$(dirname "$0")"
MODEL=${MODEL:?set MODEL (MACE .model file or fairchem:<checkpoint>)}
MODE=${MODE:-fixed}
TAG=${TAG:-$(basename "${MODEL#fairchem:}" | sed 's/\.[a-z]*$//')_dry_${MODE}}
args=(--framework MIL-120.cif --framework-charges MIL-120_charges_umof_polar.npy --adsorbate CO2
      --pressure 15000 --temperature 303 --model "$MODEL" --mode "$MODE"
      --eq-drive 1500 --steps 8000 --cycles 32 --cycle-gc 250 --cycle-md 100
      --wl-lnf-final 0.125 --update-every 300
      --pressures 1000 2000 5000 10000 15000 20000 50000 100000)
[ -n "$HEAD" ] && args+=(--mace-head "$HEAD")
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WINDOWS="0:6 5:11 10:16 15:21 20:26 25:30" OUT=$TAG SEED=10 ../../../scripts/run_gctmmc_windows.sh "${args[@]}"
