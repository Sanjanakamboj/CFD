#!/bin/bash
# Reproduce the whole study from scratch.
# Needs: Docker with the opencfd/openfoam-default image (OpenFOAM v2512) and
#        Python 3 with numpy, scipy and matplotlib.
# Optional: LES_CTX=<docker context> to run the LES in another Docker VM
#           (this study used a colima VM with 6 CPUs for the LES, see README).
# Wall times on the shared MacBook Pro (Apple M5 Pro) used here: URANS ~1.4 h
# (1 core), LES ~7.5 h (6 vCPUs in a separate VM).
set -e
cd "$(dirname "$0")"
IMG=opencfd/openfoam-default:latest
NP=${NP:-6}

# 1. 2D URANS, k-omega SST (one cell in z, same x-y grid as the LES)
python3 case/make_case.py urans2d runs/urans2d --np 1 --end-time 220 --avg-start 100 \
    --write-interval 10 --force
docker run --rm -v "$PWD/runs/urans2d:/case" $IMG bash -lc 'cd /case && ./Allrun 1'

# 2. Coarse 3D LES, WALE, spanwise extent pi*D, periodic in z,
#    initialised from the developed URANS field plus 3D noise.
#    Note: the LES reported in the README was mapped from the URANS save at
#    t = 77.9 (written when that run was paused); this script maps from the
#    final URANS field, so a reproduced LES will not be identical instant by
#    instant, only statistically comparable.
python3 case/make_case.py les3d runs/les3d --nz 48 --np "$NP" --end-time 150 --avg-start 40 \
    --dt 0.005 --maxco 0.8 --write-interval 25 --purge 3 --force
scripts/prepare_les.sh runs/les3d runs/urans2d latestTime
docker ${LES_CTX:+--context $LES_CTX} run --rm -v "$PWD/runs/les3d:/case" $IMG \
    bash -lc "cd /case && ./Allrun $NP"

# 3. Mesh figure (ASCII copy of the 2D mesh)
python3 case/make_case.py urans2d runs/mesh2d_ascii --write-format ascii --force
docker run --rm -v "$PWD/runs/mesh2d_ascii:/case" $IMG bash -lc 'cd /case && blockMesh > log.blockMesh 2>&1'
python3 scripts/plot_mesh.py runs/mesh2d_ascii

# 4. Analysis, comparison table and figures
#    (pass the path of a clone of github.com/Sanjanakamboj/CFD to add the laminar context)
scripts/postprocess.sh "${CFD_REPO:-}"
