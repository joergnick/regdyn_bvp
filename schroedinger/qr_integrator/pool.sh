#!/bin/bash
# usage: pool.sh <todo file> [pid]: worker of a shared job list ('ENV... eps N' lines, run in the order of the file;
# several workers take the next line under a lock). With a pid: first waits for that (already running) run to end.
cd "$(dirname "$0")"
todo="$1"
if [ -n "$2" ]; then
  while kill -0 "$2" 2>/dev/null; do /bin/sleep 30; done
  echo "$(date +%H:%M:%S) end (pid $2, started by a study queue)" >> results/logs/queue.log
fi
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
  env "${envs[@]}" caffeinate -ims nice -n 10 ~/.venvs/regdyn_bvp/bin/python run_qr.py "$1" "$2" > "$log" 2>&1
  echo "$(date +%H:%M:%S) end (exit $?) ${envs[*]} eps $1 N $2" >> results/logs/queue.log
done
