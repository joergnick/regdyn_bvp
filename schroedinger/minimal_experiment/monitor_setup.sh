#!/bin/sh
# status of the sweep of the setup in the environment (MINI_*): its sweep log, then errors and convergence plot
PY=$HOME/.venvs/regdyn_bvp/bin/python
cd "$(dirname "$0")"
F=$($PY -c "import problem; print(problem.run_folder(${MINI_DEG:-1}))")
date; tail -n 4 $F/sweep.log; pmset -g batt | sed -n 2p
for p in $(pgrep -f "run_one.py"); do renice 15 -p $p > /dev/null 2>&1; done
caffeinate -i $PY evaluate.py ${MINI_DEG:-1} > /dev/null 2>&1 && $PY plot_convergence.py ${MINI_DEG:-1} 2>/dev/null
