#!/usr/bin/env bash
# Full pipeline: tests first, then every result and figure (~5 min on a laptop CPU).
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pytest -q
python3 scripts/01_mixing_layer.py > results/01_log.txt
python3 scripts/02_wake.py > results/02_log.txt
python3 scripts/03_resolvent.py > results/03_log.txt
# Section 4 needs the DNS mean field (not in this repository):
if [ -n "${LSR_CYLINDER_NPZ:-}" ]; then
  python3 scripts/04_cylinder_mean_flow.py "$LSR_CYLINDER_NPZ" --st 0.17063 --seed 1.25 \
    --guess 1.5585221357760406,-0.7901477872816918,1.0282805565166149,0.21903860843653344 > results/04_log.txt
fi
echo "done: results/*.json, figures/*.png"
