import json
import os
import re
import subprocess
import sys
import time

# Overnight queue for variants of schroedinger_2d_slit_gauss_grid (integrator fixed: theta 1/2, GN 2 iterations with
# the Jacobian every iteration, SVD, discarded non-finite updates). Jobs are lines of QUEUE (appendable while the
# queue runs): {"family": name, "env": {GRID_*: ...}, "eps": eps, "N": N, "cost": estimate}; the cheapest first. A job
# starts only if fewer than MAX_TOTAL grid runs are on the machine (also those of other launchers) and at least
# MIN_FREE_GB of memory are free or inactive. After every finished job the family's convergence plot is redrawn
# (2d_plots/grid/families/<family>.png and _table.txt); a status line every 10 min in families/status.log.
# The queue stops when the file STOP exists.
# usage: python night_queue.py

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "2d_plots", "grid", "families")
QUEUE, STOP, STATUS = (os.path.join(OUT, n) for n in ("queue.jsonl", "STOP", "status.log"))
MAX_TOTAL = int(os.environ.get("MAX_TOTAL", 6))  # overridden by the file families/MAX_TOTAL (read every loop)
MIN_FREE_GB = float(os.environ.get("MIN_FREE_GB", 2.5))
PAGEOUT_MAX = float(os.environ.get("PAGEOUT_MAX", 3000))  # admission only below this many page-outs per minute
BASE = dict(GRID_CHECKER="1", GRID_GN="2", GRID_SOLVER="svd", GRID_VOLUME="exterior", GRID_T="0.4")
# single-threaded jobs: with many parallel jobs this uses the cores better than multithreaded ones
THREADS = dict(XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, HERE)
from convergence_slit_grid import plot_results  # noqa: E402


def results_file(family):
    return os.path.join(HERE, "2d_plots", "grid", f"results_{family}.jsonl")


def done(family):
    f = results_file(family)
    return {(r["eps"], r["N"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set()


def grid_jobs_on_machine():
    out = subprocess.run(["ps", "-Ao", "command"], capture_output=True, text=True).stdout
    return sum(1 for l in out.splitlines() if "schroedinger_2d_slit_gauss_grid.py run" in l and "python" in l
               and not l.startswith("caffeinate"))


def max_total():
    try:
        return int(open(os.path.join(OUT, "MAX_TOTAL")).read().strip())
    except (OSError, ValueError):
        return MAX_TOTAL


def running_elsewhere():
    # (family, eps, N) of all grid runs on the machine, from their environment (ps -E)
    out = subprocess.run(["ps", "-AEww", "-o", "command"], capture_output=True, text=True).stdout
    found = set()
    for line in out.splitlines():
        if "schroedinger_2d_slit_gauss_grid.py run" in line and not line.startswith("caffeinate"):
            m = re.search(r"grid\.py run (\S+) (\S+)", line)
            fam = re.search(r"GRID_FAMILY=(\S+)", line)
            if m:
                found.add((fam.group(1) if fam else "slit_gauss_grid_T0.4", float(m.group(1)), int(m.group(2))))
    return found


def pageouts():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(re.search(r"Pageouts:\s+(\d+)", out).group(1))


def free_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    pages = {k: int(v) for k, v in re.findall(r"Pages (free|inactive|speculative):\s+(\d+)", out)}
    return sum(pages.values()) * page / 1e9


def main():
    os.makedirs(OUT, exist_ok=True)
    running, last_status = {}, 0.0
    po_time, po_count, po_rate = time.time(), pageouts(), 0.0
    while not os.path.exists(STOP):
        if time.time() - po_time >= 60:  # page-out rate (pages per minute) over the last minute
            n = pageouts()
            po_rate, po_time, po_count = (n - po_count) / (time.time() - po_time) * 60, time.time(), n
        for key, (p, fam) in list(running.items()):
            if p.poll() is not None:
                del running[key]
                print(f"{time.strftime('%H:%M:%S')} finished {key} (exit {p.returncode})", flush=True)
                try:
                    plot_results(results_file(fam), float(json.loads(key[1])["GRID_T"]),
                                 os.path.join(OUT, fam), f"{fam}: {key[1]}", quiet=True)
                except Exception as exc:
                    print(f"plot failed: {exc}", flush=True)
        jobs = [json.loads(l) for l in open(QUEUE)] if os.path.exists(QUEUE) else []
        pending = []
        elsewhere = running_elsewhere()
        for j in jobs:
            env = dict(BASE, **j.get("env", {}))
            key = (j["family"], json.dumps(env, sort_keys=True), j["eps"], j["N"])
            if (key not in running and (j["eps"], j["N"]) not in done(j["family"])
                    and (j["family"], j["eps"], j["N"]) not in elsewhere):
                pending.append((j.get("cost", j["N"]), key, env, j))
        pending.sort(key=lambda p: p[0])
        if (pending and grid_jobs_on_machine() < max_total() and free_gb() >= MIN_FREE_GB
                and po_rate <= PAGEOUT_MAX):
            _, key, env, j = pending[0]
            fam = j["family"]
            os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
            log = open(os.path.join(OUT, "logs", f"{fam}_eps{j['eps']:g}_N{j['N']}.log"), "w")
            env_full = dict(os.environ, **env, GRID_FAMILY=fam, **THREADS)
            running[key] = (subprocess.Popen(["caffeinate", "-i", "nice", "-n", "10", sys.executable,
                                              os.path.join(HERE, "schroedinger_2d_slit_gauss_grid.py"), "run",
                                              str(j["eps"]), str(j["N"])], env=env_full, stdout=log,
                                             stderr=subprocess.STDOUT, cwd=HERE), fam)
            print(f"{time.strftime('%H:%M:%S')} started {fam} eps {j['eps']:g} N {j['N']}", flush=True)
            time.sleep(60)  # let the new job allocate its memory before the next admission check
        if time.time() - last_status >= 600:
            last_status = time.time()
            for fam, T_ in {(j["family"], dict(BASE, **j.get("env", {}))["GRID_T"]) for j in jobs}:
                if os.path.exists(results_file(fam)):  # all families (also runs started by an earlier runner)
                    try:
                        plot_results(results_file(fam), float(T_), os.path.join(OUT, fam), fam, quiet=True)
                    except Exception as exc:
                        print(f"plot {fam} failed: {exc}", flush=True)
            with open(STATUS, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} queue running {len(running)}, grid jobs on machine "
                        f"{grid_jobs_on_machine()}, pending {len(pending)}, load {os.getloadavg()[0]:.1f}, "
                        f"free+inactive {free_gb():.1f} GB, page-outs/min {po_rate:.0f}, max jobs {max_total()}\n")
        time.sleep(10)


if __name__ == "__main__":
    main()
