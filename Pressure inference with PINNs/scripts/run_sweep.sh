#!/usr/bin/env bash
# Sensitivity sweep for the cylinder hidden-pressure PINN (Apple MPS, 2 runs at a time).
# Each line of the job list is the argument string for scripts/cylinder_pinn.py.
#   bash scripts/run_sweep.sh            # runs the default job list below
#   JOBS=my_jobs.txt bash scripts/run_sweep.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=results/cylinder
mkdir -p "$OUT/logs"
PARALLEL="${PARALLEL:-2}"
export PINN_THREADS="${PINN_THREADS:-2}"

default_jobs() {
  # baseline: 1000 samples, no noise, 3 seeds (fields saved for the figures)
  for s in 0 1 2; do echo "--n-data 1000 --noise 0 --seed $s --save-fields"; done
  # number of samples, no noise
  for n in 100 250 500 2000 4000; do for s in 0 1; do echo "--n-data $n --noise 0 --seed $s"; done; done
  # noise level, 1000 samples (noise std as a fraction of U_inf)
  for e in 0.01 0.03 0.05 0.1; do for s in 0 1; do echo "--n-data 1000 --noise $e --seed $s --save-fields"; done; done
  # unknown viscosity (starts at 2x the true value)
  echo "--n-data 1000 --noise 0 --seed 0 --learn-nu"
  echo "--n-data 1000 --noise 0.01 --seed 0 --learn-nu"
}

LIST_FILE=$(mktemp)
if [[ -n "${JOBS:-}" ]]; then cp "$JOBS" "$LIST_FILE"; else default_jobs > "$LIST_FILE"; fi
echo "$(wc -l < "$LIST_FILE" | tr -d ' ') jobs, $PARALLEL at a time"
run() {
  local args="$1"
  local tag
  tag=$(echo "$args" | tr -d '-' | tr ' ' '_')
  # skip jobs whose metrics already exist (makes the sweep resumable)
  local n e s nu
  n=$(echo "$args" | sed -E 's/.*--n-data ([0-9]+).*/\1/')
  e=$(echo "$args" | sed -E 's/.*--noise ([0-9.]+).*/\1/')
  s=$(echo "$args" | sed -E 's/.*--seed ([0-9]+).*/\1/')
  e=$($PY -c "print(f'{float($e):g}')")
  nu=""; [[ "$args" == *learn-nu* ]] && nu="_learnnu"
  if [[ -f "$OUT/N${n}_noise${e}_seed${s}${nu}.json" ]]; then echo "skip $args"; return; fi
  echo "$(date +%H:%M) start $args"
  $PY scripts/cylinder_pinn.py $args ${EXTRA_ARGS:-} > "$OUT/logs/$tag.log" 2>&1
  echo "$(date +%H:%M) done  $args (exit $?)"
}
i=0
while IFS= read -r job; do
  [[ -z "$job" ]] && continue
  run "$job" < /dev/null &
  i=$((i + 1))
  if (( i % PARALLEL == 0 )); then wait; fi
done < "$LIST_FILE"
wait
rm -f "$LIST_FILE"
echo "sweep finished $(date)"
