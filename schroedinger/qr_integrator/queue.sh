#!/bin/bash
# usage: queue.sh <list file>: runs 'ENV... eps N' lines one after the other (nice, caffeinate), logs in results/logs
cd "$(dirname "$0")"
while read -r line; do
  [ -z "$line" ] && continue
  set -- $line
  envs=(); while [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
  log="results/logs/$(echo "${envs[*]}" | tr ' =' '__')eps$1_N$2.log"
  echo "$(date +%H:%M:%S) start ${envs[*]} eps $1 N $2" >> results/logs/queue.log
  env "${envs[@]}" caffeinate -ims nice -n 10 ~/.venvs/regdyn_bvp/bin/python run_qr.py "$1" "$2" > "$log" 2>&1
  echo "$(date +%H:%M:%S) end (exit $?) ${envs[*]} eps $1 N $2" >> results/logs/queue.log
done < "$1"
