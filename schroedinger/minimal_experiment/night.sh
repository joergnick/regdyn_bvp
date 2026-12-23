#!/bin/sh
# the overnight queue (2026-11-02/03), run under caffeinate: stage by stage, sweeps with sweep.py (3 jobs); log night.log
PY=$HOME/.venvs/regdyn_bvp/bin/python
cd "$(dirname "$0")"
C=$HOME/.cache/regdyn_bvp/minimal_experiment
log() { echo "$(date +%H:%M) $*" >> night.log; }
INIT0=d0.5_fit_initial_slit_t00.8_deg1_lm_clipinfcoef_kband1.14777
WINIT0=wall_d0.5_fit_initial_slit_t00.8_deg1_lm_clipinfcoef_kband1.14777
common() { export MINI_DELTA=0.5 MINI_T0=0.8 MINI_LAYOUT=slit MINI_DEG=1 MINI_RECOMPUTE=5 MINI_GN=2; }
one() {  # one run eps N in the current environment, then errors and plots
  F=$($PY -c "import problem; print(problem.run_folder(1))"); mkdir -p $F
  [ -f $F/N$2_eps$1.pickle ] || $PY run_one.py $1 $2 > $F/N$2_eps$1.log 2>&1
  $PY evaluate.py 1 > /dev/null 2>&1; $PY plot_run.py 1 $1 $2 > /dev/null 2>&1
  log "done $MINI_GEOMETRY $MINI_INIT N $2 eps $1: $(grep -o 'diverged.*' $F/N$2_eps$1.log)"
}
log "start"
# A: the GN2 runs (frozen Jacobian) with all packets: slit (started separately) and wall
common; export MINI_GEOMETRY=wall MINI_INIT=$WINIT0; one 0.001 1920
common; export MINI_GEOMETRY=slit MINI_INIT=$INIT0
F=$($PY -c "import problem; print(problem.run_folder(1))"); while [ ! -f $F/N1920_eps0.001.pickle ]; do sleep 30; done; one 0.001 1920
# B: remove the unused packets (norm < 1e-3 over the run), rerun
for geo in slit wall; do
  common; export MINI_GEOMETRY=$geo; [ $geo = wall ] && I=$WINIT0 || I=$INIT0; export MINI_INIT=$I
  P=$($PY prune.py 0.001 1920 2>&1 | tail -1); log "prune $geo: $($PY prune.py 0.001 1920 2>&1 | grep frames)"
  export MINI_INIT=$P; one 0.001 1920
done
# C: convergence sweeps (GN2, frozen Jacobian), slit and wall, with the pruned packets
for geo in slit wall; do
  common; export MINI_GEOMETRY=$geo; [ $geo = wall ] && I=$WINIT0 || I=$INIT0; export MINI_INIT=${I}_pruned MINI_NS=120,240,480,960,1920
  log "sweep $geo"; $PY sweep.py 1 3; $PY evaluate.py 1 > /dev/null 2>&1; $PY plot_convergence.py 1 > /dev/null 2>&1
  for v in 0.001:1920 0.003:960 0.01:480; do $PY plot_run.py 1 ${v%%:*} ${v#*:} > /dev/null 2>&1; done
done
# D: the old experiments: delta 0.5 (GN5, Jacobian every 2nd, all packets) remaining runs; delta 0.1 degree 1 remaining
# runs, degree 2 sweep (original setup)
unset MINI_GEOMETRY MINI_RECOMPUTE MINI_GN
export MINI_DELTA=0.5 MINI_T0=0.8 MINI_LAYOUT=slit MINI_INIT=$INIT0 MINI_DEG=1 MINI_NS=120,240,480,960,1920
F=$($PY -c "import problem; print(problem.run_folder(1))"); rm -f $F/N1920_eps0.001.log  # stopped earlier
log "old: delta 0.5 sweep"; $PY sweep.py 1 3; $PY evaluate.py 1 > /dev/null 2>&1; $PY plot_convergence.py 1 > /dev/null 2>&1
unset MINI_DELTA MINI_T0 MINI_LAYOUT MINI_INIT MINI_NS
for d in 1 2; do
  export MINI_DEG=$d; log "old: delta 0.1 degree $d sweep"; $PY sweep.py $d 3
  $PY evaluate.py $d > /dev/null 2>&1; $PY plot_convergence.py $d > /dev/null 2>&1
done
log "all done"
