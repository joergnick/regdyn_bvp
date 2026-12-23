#!/bin/zsh
# Works through the job file $1 (lines "name <json configuration>", results in results/name.jsonl, log in
# results/logs/name.log): always runs the first line that was not started yet, so lines can be added or reordered
# while it runs. Every job runs on a copy of the code. Ends with the line "stop"; no new jobs after $UNTIL (HHMM).
cd "${0:a:h}"
mkdir -p results/logs
base=$PWD jobs=${1:a}
touch "$jobs.started"
while true; do
  [[ -n "$UNTIL" && $(date +%H%M) -ge $UNTIL ]] && break
  job=$(grep -vxFf "$jobs.started" "$jobs" | grep -v '^\s*$' | head -1)
  if [[ -z "$job" ]]; then sleep 3; continue; fi
  [[ "$job" == stop ]] && break
  print -r -- "$job" >> "$jobs.started"
  name=${job%% *} config=${job#* }
  code=$(mktemp -d) && cp "$base"/*.py "$code"
  echo "[$(date +%H:%M)] start $job" >> "$jobs.log"
  (cd "$code" && caffeinate -i ~/.venvs/regdyn_bvp/bin/python -u experiment.py "$base/results/$name.jsonl" "$config") \
    >> "$base/results/logs/$name.log" 2>&1 || echo "[$(date +%H:%M)] FAILED $job" >> "$jobs.log"
  rm -rf "$code"
done
echo "[$(date +%H:%M)] worker finished" >> "$jobs.log"
