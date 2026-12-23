#!/bin/sh
# status of the study: sweep logs, FD progress, running processes, power; updates errors and convergence plots
C=$HOME/.cache/regdyn_bvp/minimal_experiment
PY=$HOME/.venvs/regdyn_bvp/bin/python
cd "$(dirname "$0")"
date
for d in 1 2; do [ -f $C/runs/deg$d/sweep.log ] && { echo "deg $d:"; tail -n 4 $C/runs/deg$d/sweep.log; }; done
for f in $C/fd4_h*.log; do echo "$(basename $f): $(tail -n 1 $f)"; done
echo "processes: $(ps -axo command | grep -c '[r]un_one.py') runs, $(ps -axo command | grep -c '[r]un_fd.py') FD, $(ps -axo command | grep -c '[s]weep.py') sweeps"
pmset -g batt | sed -n 2p
for p in $(pgrep -f "run_one.py"); do renice 15 -p $p > /dev/null 2>&1; done  # the FD reference first
for d in 1 2; do
  if ls $C/runs/deg$d/N*_eps*.pickle > /dev/null 2>&1; then
    caffeinate -i $PY evaluate.py $d > /dev/null 2>&1 && $PY plot_convergence.py $d 2>/dev/null | tail -n +2
  fi
done
# solution and parameter plots of the runs not plotted yet (all of them again once the FD reference exists)
for d in 1 2; do
  for f in $C/runs/deg$d/N*_eps*.pickle; do
    [ -f "$f" ] || continue
    b=$(basename $f .pickle); N=${b#N}; N=${N%%_*}; e=${b#*_eps}
    [ -f plots/solution_deg${d}_N${N}_eps${e}.png ] || caffeinate -i $PY plot_run.py $d $e $N > /dev/null 2>&1
  done
done
