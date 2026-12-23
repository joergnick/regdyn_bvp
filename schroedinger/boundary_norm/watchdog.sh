#!/bin/bash
# every 5 minutes until 07:00: status line to results/logs/watchdog.log; restarts a worker for a job list that still
# has lines but no worker
cd "$(dirname "$0")"
while [ "$(date +%H%M)" -lt 0700 ] || [ "$(date +%H)" -gt 12 ]; do
  for pair in "pool.sh todo_slit run_slit" "hp_pool.sh todo_hp halfplane"; do
    set -- $pair
    queued=$(grep -c . "$2" 2>/dev/null); queued=${queued:-0}
    workers=$(pgrep -f "$1 $2" | wc -l | tr -d ' ')
    running=$(pgrep -f "python $3" | wc -l | tr -d ' ')
    echo "$(date +%H:%M:%S) $2: $queued queued, $workers workers, $running python" >> results/logs/watchdog.log
    if [ "$queued" -gt 0 ] && [ "$workers" -eq 0 ]; then
      nohup ./$1 $2 > /dev/null 2>&1 &
      echo "$(date +%H:%M:%S) restarted a worker for $2" >> results/logs/watchdog.log
    fi
  done
  /bin/sleep 300
done
