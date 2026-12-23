#!/bin/bash
# redraws the QR_GAMMA=value study plots (plot_qr.py gamma) whenever a run has finished; ends after the last run
cd "$(dirname "$0")"
res=results/results_qr_p10_cg4_ck8_tail12_gammavalue_rho0.05_T0.4.jsonl
png=results/convergence_grid92_T0.4_rho0.05_qr_gammavalue_tau_paper.png
while true; do
  if [ "$res" -nt "$png" ]; then nice -n 10 ~/.venvs/regdyn_bvp/bin/python plot_qr.py gamma > /dev/null 2>&1; fi
  if [ ! -s results/todo_gammavalue.txt ] && ! pgrep -f "run_qr.py" > /dev/null; then
    nice -n 10 ~/.venvs/regdyn_bvp/bin/python plot_qr.py gamma > /dev/null 2>&1; break
  fi
  /bin/sleep 300
done
