import datetime
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time

# What the program runs on (environment.json), and the use of the GPU during the run (gpu_usage.csv)
VARIABLES = ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_QOS", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "SLURM_GPUS_ON_NODE",
             "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES", "XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION", "JAX_PLATFORMS", "OMP_NUM_THREADS",
             "LOADEDMODULES", "REGDYN_CACHE")
QUERY = "timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm"


def command(*args):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else f"failed: {r.stderr.strip()[:500]}"
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"not available: {e}"


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def describe():
    import jax
    from jax import numpy as jnp
    here = os.path.dirname(os.path.abspath(__file__))
    x = jnp.ones(3)
    devices = [{"id": d.id, "platform": d.platform, "kind": d.device_kind, "memory": {k: v for k, v in (d.memory_stats() or {}).items() if "bytes" in k}} for d in jax.devices()]
    a = jnp.ones((2000, 2000))
    f = jax.jit(lambda a: a @ a)
    f(a).block_until_ready()
    start = time.time()
    for _ in range(5):
        f(a).block_until_ready()
    speed = 5 * 2 * 2000 ** 3 / (time.time() - start) / 1e9
    return {"time": datetime.datetime.now().isoformat(timespec="seconds"), "host": platform.node(), "platform": platform.platform(), "python": sys.version, "executable": sys.executable,
            "command": sys.argv, "cpus": os.cpu_count(), "cpus_of_this_process": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "gpu_used": jax.default_backend() == "gpu", "backend": jax.default_backend(), "devices": devices, "array_on": str(x.devices()), "dtype": str(x.dtype),
            "x64": bool(jax.config.jax_enable_x64), "matrix_product_double_gflops": round(speed, 1),
            "versions": {n: version(n) for n in ("jax", "jaxlib", "numpy", "scipy", "matplotlib")}, "variables": {k: os.environ[k] for k in VARIABLES if k in os.environ},
            "nvidia_smi": command("nvidia-smi"), "gpus": command("nvidia-smi", "-L"), "driver": command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
            "git_commit": command("git", "-C", here, "rev-parse", "HEAD"), "git_status": command("git", "-C", here, "status", "--short", "--", ".."),
            "cpu": command("lscpu") if shutil.which("lscpu") else platform.processor()}


def report(folder):
    e = describe()
    os.makedirs(folder, exist_ok=True)
    name = f"environment_{e['time'].replace(':', '')}_{os.environ.get('SLURM_JOB_ID', os.getpid())}.json"  # one file per start
    with open(os.path.join(folder, name), "w") as f:
        json.dump(e, f, indent=1)
    print(f"host {e['host']}, job {e['variables'].get('SLURM_JOB_ID', '-')}\nGPU used: {e['gpu_used']} (backend {e['backend']}), devices: "
          + ", ".join(f"{d['kind']} ({d['platform']})" for d in e["devices"]) + f"\narray on {e['array_on']}, {e['dtype']}, matrix product {e['matrix_product_double_gflops']} GFlop/s"
          + f"\nGPUs of the node visible to the job: {e['gpus']}\nversions {e['versions']}", flush=True)
    return e


def watch(folder, interval=10):
    # writes a line of nvidia-smi every `interval` seconds
    if not shutil.which("nvidia-smi"):
        return
    file = os.path.join(folder, "gpu_usage.csv")

    def loop():
        while True:
            line = command("nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits")
            new = not os.path.exists(file)
            with open(file, "a") as f:
                f.write((QUERY + "\n" if new else "") + line + "\n")
            time.sleep(interval)
    threading.Thread(target=loop, daemon=True).start()
