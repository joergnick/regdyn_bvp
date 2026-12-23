#!/bin/bash
#SBATCH --job-name=corner_test
#SBATCH --account=nickja-regdyn-optim
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0:30:0
#SBATCH --output=slurm_%x_%j.log

# First: comparison with the original solver, then one short run (N = 30, L2 and H1), with an interruption after 5 steps. Usage, in the folder gpu: sbatch job_test.sh
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source setup.sh
python check.py
OUT="${OUT:-../results/gpu_test}"
python corner_gn10.py --out "$OUT" --N 30 --eps 1e-4 --steps 5
python corner_gn10.py --out "$OUT" --N 30 --eps 1e-4
