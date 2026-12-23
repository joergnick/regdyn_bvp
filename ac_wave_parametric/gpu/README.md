# corner_convergence with at most 10 Gauss-Newton iterations on a BlueBEAR A100

Study of `plots/corner_convergence_gn5.pdf` (pulse into a 270 degree corner, sine network with 3363 parameters, L2(Gamma) and H1(Gamma)) with at most 10
iterations per step: tau = 0.04, 0.02, 0.01, 0.005, 0.0025 and eps = 1e-4, 1e-5, 20 runs, 3720 time steps. Same initial parameters as before (`data/fit_...npz`).

## Steps

1. Copy the code, from `regdyn_bvp` on the laptop (only the Python files, this folder and the old results for the dotted lines are needed):

   ```bash
   rsync -avR --exclude __pycache__ ac_wave_parametric/*.py ac_wave_parametric/gpu ac_wave_parametric/results/corner_convergence_gn5.jsonl USER@bluebear.bham.ac.uk:/rds/projects/.../regdyn_bvp/
   ```
2. In `ac_wave_parametric/gpu` on the cluster: `sbatch job_test.sh`. The log has to contain `GPU used: True`, `acceptance test passed` and two lines `RESULT`.
   It also shows the seconds per step: times 3720 this is about the time for the study (with more rejected updates for small eps).
3. `sbatch job.sh`. If the job reaches its time limit, submit it again: every run continues at its last checkpoint (at most one minute is lost).
   Only a part: `sbatch job.sh --alpha 1 --eps 1e-4 --N 240 480`; other seeds: `--seed 1 2` (their initial fit runs first and takes long). State: `python corner_gn10.py --list`.
4. Copy `results/gpu_gn10` back. Figure (also drawn after every run if matplotlib is available): `python gpu/plot.py results/gpu_gn10/summary.jsonl`

## Results in `results/gpu_gn10`

| file | content |
| --- | --- |
| `environment_*.json` | for every start: GPU used or not, devices, memory, `nvidia-smi`, driver, versions, modules, SLURM variables, speed of a matrix product |
| `gpu_usage.csv` | utilization, memory, power of the GPU every 10 s |
| `summary.jsonl`, `corner_convergence_gn10.pdf` | all finished runs, figure (dotted: at most 5 iterations; crosses: blown up) |
| `runs/<name>/state.npz` | parameters after every step; for every step defect, defect on other nodes, iterations, rejections, damping, seconds; for every attempted update F, predicted decrease, quality, mu, event |
| `runs/<name>/fields.npz` | (p, v) at 30 times on the nodes of the reference, and the error caused by the wrong boundary values alone |
| `runs/<name>/result.json` | total error, without the time step part, parts in p, v and v within 0.1 of the corner, trace norms, at 30 times |

## Code

`integrator_gpu.py`: the step of `../integrator.py` as one compiled function, same decisions. `check.py`: comparison with the original solver. `environment.py`,
`corner_gn10.py` (driver, `--help`), `plot.py`. The reference solutions and the evaluation use SciPy on the CPU (once per run, not in the time steps).
Tested on a laptop (CPU) with the versions of the module: JAX 0.6.1, and NumPy 1.26.4, SciPy 1.13.1 (assumed). Not yet run on a GPU.
