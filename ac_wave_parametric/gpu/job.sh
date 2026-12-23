#!/bin/bash
#SBATCH --job-name=corner_gn10
#SBATCH --account=nickja-regdyn-optim
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:0:0
#SBATCH --output=slurm_%x_%j.log

# The whole study. An interrupted job (time limit) is continued by submitting it again. Usage, in the folder gpu: sbatch job.sh [options of corner_gn10.py]
# Results: ../results/gpu_gn10, or the folder in the variable OUT (sbatch --export=ALL,OUT=/rds/... job.sh)
set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source setup.sh
python corner_gn10.py --out "${OUT:-../results/gpu_gn10}" "$@"
