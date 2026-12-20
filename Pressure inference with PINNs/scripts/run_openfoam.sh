#!/usr/bin/env bash
# Run blockMesh + simpleFoam for one case on ONE CPU core in the OpenFOAM v2512 Docker image.
# Uses the same copy-in/copy-out workaround as Sanjana's CFD repo (cfd_common/docker_runner.py):
# OpenFOAM utilities can crash on macOS Docker Desktop bind mounts, so the case is copied
# into the container, run there, and copied back.
#   bash scripts/run_openfoam.sh openfoam/cyl_Re40_M1
set -euo pipefail
CASE="$(cd "$1" && pwd)"
IMAGE="${OPENFOAM_IMAGE:-opencfd/openfoam-default:2512}"
docker run --rm --cpus 1 -v "$CASE":/data "$IMAGE" bash -lc '
set -e
mkdir -p /work && cp -r /data/. /work/ && cd /work
set +e
blockMesh > log.blockMesh 2>&1
checkMesh > log.checkMesh 2>&1
simpleFoam > log.simpleFoam 2>&1
postProcess -func writeCellCentres -latestTime > log.writeCellCentres 2>&1
postProcess -func writeCellVolumes -latestTime > log.writeCellVolumes 2>&1
set -e
cp -r /work/. /data/
'
mkdir -p "$CASE/logs"
cp "$CASE/log.checkMesh" "$CASE/logs/"
{ head -40 "$CASE/log.simpleFoam"; echo "..."; tail -60 "$CASE/log.simpleFoam"; } > "$CASE/logs/log.simpleFoam.headtail"
grep -E "SIMPLE solution converged|^End" "$CASE/log.simpleFoam" || echo "WARNING: no convergence message"
tail -5 "$CASE/log.checkMesh"
