#!/bin/bash
# Prepare the 3D LES case: mesh -> map the developed 2D URANS field onto the
# 3D mesh (same x-y grid, uniform in z) -> add 3D random noise -> decompose.
# Run on the host from the project root:
#   scripts/prepare_les.sh runs/les3d runs/urans2d [sourceTime]
# (leave the URANS argument empty, "", to start from uniform flow + noise)
set -e
LES=$1
SRC=$2
STIME=${3:-latestTime}
IMG=opencfd/openfoam-default:latest
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LESB=$(basename "$LES")
SRCB=$( [ -n "$SRC" ] && basename "$SRC" || echo "")

# --- stage A (container): mesh, map, write cell centres (ASCII) -------------
docker run --rm -v "$ROOT/runs:/runs" $IMG bash -lc "
set -e
cd /runs/$LESB
blockMesh > log.blockMesh 2>&1
checkMesh > log.checkMesh 2>&1 || true
rm -rf 0 && cp -r 0.orig 0
foamDictionary system/controlDict -entry writeFormat -set ascii > /dev/null
if [ -n '$SRCB' ]; then
  # front/back are 'empty' in the 2D source and 'cyclic' in the 3D target,
  # so map the other patches explicitly instead of using -consistent
  cat > system/mapFieldsDict <<'EOF'
FoamFile { version 2.0; format ascii; class dictionary; object mapFieldsDict; }
patchMap ( inlet inlet outlet outlet top top bottom bottom cylinder cylinder );
cuttingPatches ( );
EOF
  mapFields /runs/$SRCB -sourceTime $STIME > log.mapFields 2>&1
  # keep only the instantaneous U and p of the URANS; the LES nut starts from 0
  find 0 -mindepth 1 -maxdepth 1 ! -name U ! -name p -exec rm -rf {} +
  cp 0.orig/nut 0/nut
fi
foamFormatConvert -time 0 > /dev/null 2>&1
postProcess -func writeCellCentres -time 0 > log.writeCellCentres 2>&1
"

# --- stage B (host): add the 3D perturbation --------------------------------
python3 "$ROOT/scripts/add_noise.py" "$LES/0" --amp 0.1
rm -f "$LES"/0/C "$LES"/0/Cx "$LES"/0/Cy "$LES"/0/Cz "$LES"/0/V

# --- stage C (container): back to binary output, decompose ------------------
docker run --rm -v "$ROOT/runs:/runs" $IMG bash -lc "
set -e
cd /runs/$LESB
foamDictionary system/controlDict -entry writeFormat -set binary > /dev/null
touch .initialised
decomposePar -force > log.decomposePar 2>&1
grep -m1 'cells:' log.checkMesh
"
