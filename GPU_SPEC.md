# Specification: JAX code that runs on a BlueBEAR A100

"Must" is required for the code to use the GPU correctly. "Should" affects speed or robustness.

## 1. Environment

- Jobs **must** request a GPU: `--qos=bbgpu` and `--gres=gpu:a100:1` (or `gpu:a100_80:1`).
- The environment **must** contain a CUDA build of JAX. The BlueBEAR module is:
  ```bash
  module purge; module load bluebear
  module load bear-apps/2024a
  module load jax/0.6.1-foss-2024a-CUDA-12.6.0
  ```
- Code **must** run on JAX 0.6.1. Local development currently uses JAX 0.12, so newer APIs may fail on the cluster.
- Extra packages **should** go in a virtual environment created with `--system-site-packages` after loading the modules. They **must not** replace the module's `jax` or `jaxlib`.
- All modules **must** come from the same `bear-apps` version.

## 2. Job script

```bash
#!/bin/bash
#SBATCH --account=nickja-regdyn-optim
#SBATCH --qos=bbgpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:0:0

set -e
module purge; module load bluebear
module load bear-apps/2024a
module load jax/0.6.1-foss-2024a-CUDA-12.6.0

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

nvidia-smi
python -c "import jax; assert jax.default_backend() == 'gpu', jax.devices()"
python your_script.py
```

`--cpus-per-task` should not exceed 18 per GPU.

## 3. Code requirements

### Start-up
- **Must** set `jax.config.update("jax_enable_x64", True)` before creating any array, if double precision is needed.
- **Must not** force the CPU (`JAX_PLATFORMS=cpu`, `jax_platform_name`, explicit CPU devices).
- **Should** print `jax.devices()` and stop if a GPU was expected but not found. JAX can otherwise fall back to the CPU and only warn.

### Computation
- Heavy work (network evaluation, Jacobians, residuals, matrix products, factorisations, solves) **must** use `jax.numpy` / `jax.scipy`. NumPy and SciPy run on the CPU.

| CPU call | GPU replacement |
|---|---|
| `scipy.linalg.blas.dsyrk(1.0, J.T)` | `J.T @ J` (full matrix, not one triangle) |
| `scipy.linalg.cho_factor`, `cho_solve` | `jax.scipy.linalg.cho_factor`, `cho_solve` |
| `scipy.linalg.solve_triangular` | `jax.scipy.linalg.solve_triangular` |
| `np.linalg.svd`, `norm` | `jnp.linalg.svd`, `norm` |

- A failed Cholesky factorisation in JAX returns NaNs and raises **no** `LinAlgError`. Code that adds damping after a failure **must** test `jnp.isfinite` on the factor instead.
- Hot functions **must** be wrapped in `jax.jit`, defined once and reused.
- Array shapes in jitted functions **should** stay fixed. Each new shape triggers a recompilation.
- Loops inside jitted code **should** use `jax.lax.scan`, `while_loop` or `vmap`.

### Data transfers
- Arrays **must** stay on the GPU within a time step. `np.asarray`, `float()`, `.item()`, printing an array and `if` on an array value each copy to the CPU and wait.
- Results **should** be converted to NumPy only when saving or plotting.

### Memory
- JAX reserves 75% of GPU memory by default. Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` if processes share a GPU.
- Large Jacobians (rows x parameters x 8 bytes) **should** be built in chunks, accumulating `J.T @ J` and `J.T @ r`.

### Files and portability
- **Must** use relative or configurable paths, and no macOS-only tools (`caffeinate`, Accelerate).
- Long runs **should** save checkpoints, so a job that hits its time limit can resume.

## 4. Acceptance test

1. The assertion in the job script passes.
2. `jnp.ones(3).devices()` shows a CUDA device, and its dtype is `float64` when x64 is on.
3. `nvidia-smi` during the run shows the Python process and non-zero utilisation.
4. Results agree with a CPU run to the expected tolerance (not bit for bit).
5. Time per step, measured after the first (compiling) step and ending with `.block_until_ready()`, is compared with the CPU. Use the GPU only if it is faster.

## 5. Current state of `ac_wave_parametric/integrator.py`

JAX computes the Jacobian and residuals, but the dense linear algebra runs in SciPy. On a GPU node only the JAX part would use the GPU, and each Jacobian would be copied back to the CPU. Porting it means applying the table and the `LinAlgError` rule in section 3.

## Sources

- [JAX module on BlueBEAR](https://apps.bear.bham.ac.uk/applications/2024a/jax/0.6.1-foss-2024a-CUDA-12.6.0/)
- [BlueBEAR GPU service](https://docs.bear.bham.ac.uk/bluebear/bbgpu/)
- [JAX GPU memory allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html)
