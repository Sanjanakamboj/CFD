#!/bin/bash
# Post-process both runs: reconstruct (LES), write cell centres, then run the
# Python analysis and comparison. Force statistics use the same window as the
# time-averaged fields: from *_T0 to the last written time. Run from the project root:
#   scripts/postprocess.sh [CFD_REPO_PATH]
# Environment: URANS_CTX / LES_CTX = docker contexts used for each run (default: current).
#              URANS_T0 / LES_T0     = start of the averaging windows (defaults 100 / 40).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
IMG=opencfd/openfoam-default:latest
URANS_T0=${URANS_T0:-100}
LES_T0=${LES_T0:-40}

latest() { ls "$1" | grep -E '^[0-9.e+-]+$' | sort -g | tail -1; }

# --- URANS ---------------------------------------------------------------
T=$(latest runs/urans2d)
docker ${URANS_CTX:+--context $URANS_CTX} run --rm -v "$ROOT/runs/urans2d:/case" $IMG \
    bash -lc "cd /case && postProcess -func writeCellCentres -time $T > log.writeCellCentres 2>&1"
python3 scripts/analyse_forces.py runs/urans2d --t0 "$URANS_T0" --t1 "$T" --name urans2d
python3 scripts/analyse_fields.py runs/urans2d "$T" --name urans2d

# --- LES -----------------------------------------------------------------
if [ -d runs/les3d/processor0 ]; then
    docker ${LES_CTX:+--context $LES_CTX} run --rm -v "$ROOT/runs/les3d:/case" $IMG bash -lc "
        cd /case
        reconstructPar -latestTime > log.reconstructPar 2>&1
        T=\$(ls | grep -E '^[0-9.e+-]+\$' | sort -g | tail -1)
        postProcess -func writeCellCentres -time \$T > log.writeCellCentres 2>&1"
    T=$(latest runs/les3d)
    python3 scripts/analyse_forces.py runs/les3d --t0 "$LES_T0" --t1 "$T" --name les3d
    python3 scripts/analyse_fields.py runs/les3d "$T" --name les3d
fi

# --- laminar context, comparison, figures --------------------------------
if [ -n "$1" ]; then
    python3 scripts/laminar_context.py "$1/Flow past cylinder"
fi
python3 scripts/compare.py
