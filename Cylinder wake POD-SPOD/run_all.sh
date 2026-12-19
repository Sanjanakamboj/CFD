#!/usr/bin/env bash
# Full pipeline for Re = 100. Needs Docker (image opencfd/openfoam-default:2512)
# and the Python packages in requirements.txt. The two solver phases take
# about 1 h and 2 h on one core; raw snapshots need about 6 GB of disk.
set -euo pipefail
cd "$(dirname "$0")"
RE=${RE:-100}

python3 -m pytest -q                                   # synthetic-data checks first
python3 case/openfoam_case.py mesh                     # gmsh -> polyMesh (45,484 cells)
python3 case/openfoam_case.py setup --re "$RE"
python3 case/openfoam_case.py run   --re "$RE" --phase transient   # t = 0 -> 200
python3 case/openfoam_case.py run   --re "$RE" --phase sample      # t = 200 -> 600, snapshot every 0.2
python3 scripts/extract_snapshots.py --re "$RE"
python3 scripts/analyse_forces.py    --re "$RE"
python3 scripts/run_pod.py           --re "$RE"
python3 scripts/run_spod.py          --re "$RE"
