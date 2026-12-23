#!/bin/bash
# usage: hp_pool.sh <todo file>: worker of a job list of 'CASE eps N alpha beta' lines (halfplane.py), several
# workers take the next line under a lock; logs in results/logs, start / end lines in results/logs/hp_queue.log
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
todo="$1"
while true; do
  until mkdir "$todo.lock" 2>/dev/null; do /bin/sleep 1; done
  line=$(head -n 1 "$todo")
  tail -n +2 "$todo" > "$todo.tmp" && mv "$todo.tmp" "$todo"
  rmdir "$todo.lock"
  [ -z "$line" ] && break
  set -- $line
  log="results/logs/hp_$1_eps$2_N$3_a$4_b$5.log"
  echo "$(date +%H:%M:%S) start $line" >> results/logs/hp_queue.log
  start=$(date +%s)
  caffeinate -ims ~/.venvs/regdyn_bvp/bin/python halfplane.py "$@" > "$log" 2>&1
  rc=$?
  echo "$(date +%H:%M:%S) end (exit $rc, $(( $(date +%s) - start )) s wall) $line" >> results/logs/hp_queue.log
done
