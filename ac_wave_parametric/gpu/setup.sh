# modules and checks for both jobs (GPU_SPEC.md)
module purge; module load bluebear
module load bear-apps/2024a
module load jax/0.6.1-foss-2024a-CUDA-12.6.0
# no other modules: they could replace packages of the JAX module. Without matplotlib only the figure is missing (draw it later with plot.py)
unset JAX_PLATFORMS
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
nvidia-smi
python -c "import jax; assert jax.default_backend() == 'gpu', jax.devices(); print(jax.__version__, jax.devices())"
