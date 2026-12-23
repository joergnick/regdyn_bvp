#!/bin/bash
# usage: pool.sh <todo file>: worker of a shared job list ('ENV... eps N' lines), several workers take the next line
# under a lock; logs in results/logs, start / end lines in results/logs/queue.log
cd "$(dirname "$0")"
todo="$1"
while true; do
  until mkdir "$todo.lock" 2>/dev/null; do /bin/sleep 1; done
  line=$(head -n 1 "$todo")
  tail -n +2 "$todo" > "$todo.tmp" && mv "$todo.tmp" "$todo"
  rmdir "$todo.lock"
  [ -z "$line" ] && break
  set -- $line
  envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
  log="results/logs/$(echo "${envs[*]}" | tr ' =' '__')eps$1_N$2.log"
  echo "$(date +%H:%M:%S) start ${envs[*]} eps $1 N $2" >> results/logs/queue.log
  start=$(date +%s)
  env "${envs[@]}" caffeinate -ims ~/.venvs/regdyn_bvp/bin/python run_fast.py "$1" "$2" > "$log" 2>&1
  rc=$?
  echo "$(date +%H:%M:%S) end (exit $rc, $(( $(date +%s) - start )) s wall) ${envs[*]} eps $1 N $2" >> results/logs/queue.log
done
