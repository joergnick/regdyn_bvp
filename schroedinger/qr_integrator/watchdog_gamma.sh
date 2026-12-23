#!/bin/bash
# Watchdog of the QR_GAMMA=value study (pool.sh workers on results/todo_gammavalue.txt), every 5 minutes:
# - fewer than WORKERS pool workers while runs are queued -> starts new workers (a worker died)
# - a run that ended with exit != 0 -> requeued once (at the end of the queue); a second failure is only logged
# - a stale queue lock (> 10 min old) -> removed
# - a running run whose log has not changed for > 90 min -> logged as STALL (not killed)
# - the redraw script (redraw_gamma.sh) not running -> restarted
# Status lines in results/logs/watchdog.log (problems marked ALERT); keeps the Mac awake; ends after the last run.
cd "$(dirname "$0")"
WORKERS=4
todo=results/todo_gammavalue.txt
wlog=results/logs/watchdog.log
seen=results/logs/watchdog_seen.txt   # queue.log lines already handled
retried=results/logs/watchdog_retried.txt
touch "$seen" "$retried"
caffeinate -ims -w $$ &
say() { echo "$(date '+%F %H:%M:%S') $*" >> "$wlog"; }
say "watchdog start (pid $$)"
while true; do
  queued=$(grep -c . "$todo" 2>/dev/null); queued=${queued:-0}
  workers=$(pgrep -f "pool.sh $todo" | wc -l | tr -d ' ')
  running=$(pgrep -f "^/[^ ]*python run_qr.py" | wc -l | tr -d ' ')
  # failed runs (exit != 0) of this study: requeue once
  grep "end (exit [^0]" results/logs/queue.log | grep "QR_GAMMA=value" | while read -r line; do
    grep -qxF "$line" "$seen" && continue
    echo "$line" >> "$seen"
    job=$(echo "$line" | sed -E 's/.*(QR_GAMMA=value) eps ([^ ]+) N ([0-9]+).*/\1 \2 \3/')
    if grep -qxF "$job" "$retried"; then
      say "ALERT failed twice, not requeued: $job ($line)"
    else
      echo "$job" >> "$retried"
      until mkdir "$todo.lock" 2>/dev/null; do /bin/sleep 1; done
      echo "$job" >> "$todo"; rmdir "$todo.lock"
      say "ALERT run failed, requeued: $job ($line)"
    fi
  done
  # stale lock
  if [ -d "$todo.lock" ] && [ -n "$(find "$todo.lock" -maxdepth 0 -mmin +10)" ]; then
    rmdir "$todo.lock" && say "ALERT removed stale queue lock"
  fi
  # dead workers
  queued=$(grep -c . "$todo" 2>/dev/null); queued=${queued:-0}
  if [ "$queued" -gt 0 ] && [ "$workers" -lt "$WORKERS" ]; then
    for ((i = workers; i < WORKERS && i < workers + queued; i++)); do
      nohup ./pool.sh "$todo" > /dev/null 2>&1 &
      /bin/sleep 2
    done
    say "ALERT only $workers workers with $queued runs queued: started $((WORKERS - workers))"
  fi
  # stalled runs: logs of running runs unchanged for > 90 min
  for f in $(find results/logs -name "QR_GAMMA_value*.log" -mmin +90); do
    j=$(basename "$f" .log | sed -E 's/QR_GAMMA_valueeps([^_]+)_N([0-9]+)/\1 \2/')
    pgrep -f "^/[^ ]*python run_qr.py $j\$" > /dev/null && say "ALERT STALL: no output for 90 min in $f"
  done
  pgrep -f redraw_gamma.sh > /dev/null || { nohup ./redraw_gamma.sh > /dev/null 2>&1 & say "redraw script restarted"; }
  done_n=$(grep -c . results/results_qr_p10_cg4_ck8_tail12_gammavalue_rho0.05_T0.4.jsonl)
  say "ok: $done_n results, $running running, $queued queued, $workers workers; now: $(pgrep -fl "^/[^ ]*python run_qr.py" | sed -E 's/.*run_qr.py //' | tr '\n' ';')"
  if [ "$queued" -eq 0 ] && [ "$running" -eq 0 ]; then
    say "all runs finished: watchdog ends"
    break
  fi
  /bin/sleep 300
done
