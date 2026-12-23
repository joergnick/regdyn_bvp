#!/bin/sh
# 10-minute check of the overnight queue: log, running runs (with their progress), power, load
cd "$(dirname "$0")"
date; tail -n 3 night.log
echo "night.sh running: $(pgrep -f night.sh | wc -l | tr -d ' '); runs:"
for p in $(pgrep -f "run_one.py"); do c=$(ps -o command= -p $p); case "$c" in caffeinate*) ;; *) echo "  $(ps -o etime= -p $p) ${c#*run_one.py}";; esac; done
pmset -g batt | sed -n 2p; uptime | sed 's/.*load/load/'
for p in $(pgrep -f "run_one.py"); do renice 15 -p $p > /dev/null 2>&1; done
