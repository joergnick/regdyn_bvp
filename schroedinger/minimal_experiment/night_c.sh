#!/bin/sh
# stage C of the overnight queue (all 99 packets: pruning at 1e-3 removed none): GN2 / frozen-Jacobian convergence
# sweeps, slit then wall, 2 jobs; log night.log
PY=$HOME/.venvs/regdyn_bvp/bin/python
cd "$(dirname "$0")"
log() { echo "$(date +%H:%M) $*" >> night.log; }
for geo in slit wall; do
  [ $geo = wall ] && I=wall_d0.5_fit_initial_slit_t00.8_deg1_lm_clipinfcoef_kband1.14777 || I=d0.5_fit_initial_slit_t00.8_deg1_lm_clipinfcoef_kband1.14777
  export MINI_DELTA=0.5 MINI_T0=0.8 MINI_LAYOUT=slit MINI_DEG=1 MINI_RECOMPUTE=5 MINI_GN=2 MINI_GEOMETRY=$geo MINI_INIT=$I MINI_NS=120,240,480,960,1920
  log "C: sweep $geo (GN2, frozen Jacobian)"; $PY sweep.py 1 2; $PY evaluate.py 1 > /dev/null 2>&1; $PY plot_convergence.py 1 > /dev/null 2>&1
  for v in 0.001:1920 0.003:960 0.01:480 0.03:240; do $PY plot_run.py 1 ${v%%:*} ${v#*:} > /dev/null 2>&1; done
  log "C: sweep $geo done"
done
