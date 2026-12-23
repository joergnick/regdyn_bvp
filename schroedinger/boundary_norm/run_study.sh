#!/bin/bash
# usage: run_study.sh <todo file> [workers]: works through the todo file with pool.sh, redraws the plots of
# plot_study.py whenever a run has finished and once at the end. Start it detached, see results/logs/study.log
cd "$(dirname "$0")"
todo="$1"; res=results/results_slit_galpha0_rho0.05_T0.4.jsonl
draw() { MPLBACKEND=Agg ~/.venvs/regdyn_bvp/bin/python plot_study.py $1; }
pids=()
for i in $(seq ${2:-3}); do ./pool.sh "$todo" & pids+=($!); /bin/sleep 2; done
n=$(wc -l < $res)
while kill -0 "${pids[@]}" 2>/dev/null || pgrep -f "python run_slit.py" > /dev/null; do
  m=$(wc -l < $res); [ "$m" != "$n" ] && { n=$m; draw; }
  /bin/sleep 20
done
draw final; echo "$(date +%H:%M:%S) study finished"
