#!/bin/bash
# GC-TMMC of CO2 in KAUST-7 at 298 K / 40 Pa with a MACE model (e.g. uMOF-MH), window N = 0..10,
# rigid and flexible framework (cycles of 200 GC-TMMC steps + 100 NPT-MTK MD steps of 0.5 fs).
#
#   MODEL=/path/uMOF-MH.model HEAD=r2scan+d4 ./run_gctmmc_mlff.sh
#
# Results (uMOF-MH, float32): rigid 2.65 molecules per 2x2x2 cell (0.392 mol/kg, Q_st 55 kJ/mol);
# flexible 1.86 (0.275 mol/kg; the model expands the cell by 3.5 %).
set -e
cd "$(dirname "$0")"
MODEL=${MODEL:?set MODEL to a MACE .model file}
common=(--framework KAUST-7.cif --adsorbate CO2 --pressure 40 --temperature 298 --model "$MODEL"
        --dtype float32 --n-max 10 --pressures 10 20 40 60 100)
[ -n "$HEAD" ] && common+=(--mace-head "$HEAD")
flames-gctmmc "${common[@]}" --mode fixed --steps 25000 --out gctmmc_mlff_rigid
flames-gctmmc "${common[@]}" --mode flex --cycles 100 --cycle-gc 200 --cycle-md 100 --out gctmmc_mlff_flex
