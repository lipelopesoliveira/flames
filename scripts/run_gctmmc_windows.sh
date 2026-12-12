#!/bin/bash
# Run overlapping GC-TMMC windows one after the other and merge them.
#
#   WINDOWS="0:6 5:11 10:16" OUT=runs/co2 ./scripts/run_gctmmc_windows.sh \
#       --framework MIL-120.cif --adsorbate CO2 --pressure 15000 --temperature 303 \
#       --model uMOF-MH.model --mace-head r2scan+d4 --eq-drive 1500 --steps 8000
#
# Every window gets --n-min/--n-max, --out $OUT/wNN_MM and --seed SEED+n_min; all other
# arguments go to flames-gctmmc unchanged. PARALLEL=k runs k windows at the same time (mind the
# GPU memory). The merged isotherm is written to $OUT/merged_results.json.
set -euo pipefail
WINDOWS=${WINDOWS:?set WINDOWS, e.g. "0:6 5:11 10:16"}
OUT=${OUT:?set OUT, the output directory}
SEED=${SEED:-10}
PARALLEL=${PARALLEL:-1}
RUN=${FLAMES_GCTMMC:-flames-gctmmc}
MERGE=${FLAMES_GCTMMC_MERGE:-flames-gctmmc-merge}
mkdir -p "$OUT/logs"
log() { echo "$(date '+%F %T') $*" | tee -a "$OUT/queue.status"; }
run_window() {
    local lo=$1 hi=$2 dir
    shift 2
    dir=$(printf "%s/w%02d_%02d" "$OUT" "$lo" "$hi")
    log "start window $lo-$hi"
    if $RUN "$@" --n-min "$lo" --n-max "$hi" --out "$dir" --seed $((SEED + lo)) \
        > "$OUT/logs/$(basename "$dir").log" 2>&1; then
        log "end window $lo-$hi"
    else
        log "FAILED window $lo-$hi (see $OUT/logs/$(basename "$dir").log)"
    fi
}
ARGS=("$@")
for w in $WINDOWS; do
    lo=${w%%:*}; hi=${w##*:}
    run_window "$lo" "$hi" "${ARGS[@]}" &
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n; done
done
wait
$MERGE "$OUT"/w*/ --out "$OUT/merged_results.json" | tee "$OUT/merged_results.txt"
log "all windows done"
