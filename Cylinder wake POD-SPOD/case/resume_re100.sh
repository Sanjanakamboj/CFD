#!/usr/bin/env bash
# Finish the Re = 100 run after an interruption (e.g. a Docker restart):
# waits for any running transient driver to exit and for Docker to come back,
# resumes the start-up phase from its latest write if it did not reach
# t = 200, then runs the sampling phase (which also resumes from its latest write).
cd "$(dirname "$0")/.."
while pgrep -f "openfoam_case.py run --re 100 --phase transient" >/dev/null; do sleep 20; done
until docker info >/dev/null 2>&1; do sleep 20; done
sleep 20
if [ -f runs/Re100/200/U ] && grep -q "^End" runs/Re100/log.icoFoam.transient; then
  echo "start-up phase already complete"
else
  echo "resuming start-up phase from latest write: $(ls -d runs/Re100/[0-9]* | xargs -n1 basename | sort -g | tail -1)"
  python3 case/openfoam_case.py run --re 100 --phase transient >> runs/Re100/driver.transient.log 2>&1 \
    || { echo "start-up phase failed"; tail -5 runs/Re100/log.icoFoam.transient; exit 1; }
fi
[ -f runs/Re100/200/U ] || { echo "no t = 200 field"; exit 1; }
python3 case/openfoam_case.py run --re 100 --phase sample >> runs/Re100/driver.sample.log 2>&1
echo "sample exit $?"
tail -4 runs/Re100/log.icoFoam.sample
